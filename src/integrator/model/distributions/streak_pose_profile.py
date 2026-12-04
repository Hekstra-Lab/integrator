"""`streak_pose_profile`: radial-streak mixture with shape from geometry and a per-reflection pose from the pixels.

The model of `streak_kmix_pose_profile`, written without its bookkeeping:

    shape:  (a_k, c_k, w_k, shift) = g(f(m)),  f an MLP of the nine geometry features m
    pose:   q(z | x) = N(mu(x), diag s(x)^2),  p(z) = N(0, I),  z = (z_u, z_v, z_psi)
    centre: predicted centroid + R(phi) (shift + sd_uv * z_uv)
    axis:   phi + sd_psi * z_psi
    p = softmax over valid pixels of log(sum_k w_k G_k + floor / n_pix)

with G_k the Gaussian of along/across widths a_k, c_k in the frame of the axis,
normalised over the valid pixels, and R(phi) the rotation by the analytic
azimuth. It differs from `streak_kmix_pose_profile` in four places:

- the shared starting vector theta0 is the bias of f's last layer, so
  theta = theta0 + W h + b loses its second copy of the bias (same functions,
  same starting point; that direction no longer trains at twice the rate);
- one profile is rendered per Monte Carlo sample (no `pose_samples` tiling);
- mu(x) is unbounded (no `max_delta` tanh); the KL alone holds it near 0;
- q is a `torch.distributions.Normal`, sampled by `rsample` and charged by
  `kl_divergence`.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.distributions import Normal, kl_divergence

from integrator.model.distributions.profile_geometry import (
    N_GEOM_FEATURES,
    detector_polar,
    geometry_features,
)
from integrator.model.distributions.profile_surrogates import (
    ProfileSurrogateOutput,
    masked_softmax,
)


def _rotate(x: Tensor, y: Tensor, angle: Tensor) -> tuple[Tensor, Tensor]:
    """(x, y) rotated by `angle`, counter-clockwise."""
    cs, sn = torch.cos(angle), torch.sin(angle)
    return cs * x - sn * y, sn * x + cs * y


class StreakPoseProfileSurrogate(nn.Module):
    """Radial-streak Gaussian mixture; shape from geometry, centre and axis perturbed per reflection.

    Args:
        input_dim: Width of the profile encoder output x.
        beam_center: Detector beam centre in px; sets the azimuth phi.
        output_dim: Pixels in the window; the window is square from it when
            `profile_shape` is unset.
        profile_shape: Window as `(1, H, W)`.
        lambda_min, lambda_max: Spectrum ends, to map wavelength to [-1, 1].
        n_components: K.
        init_grid_scale: Multiplies the starting widths.
        max_shift: Bound on the geometry shift of the centre, px.
        base_floor: Total mass spread uniformly, so log p stays finite.
        geom_hidden: Width of the two hidden layers of f.
        pose_sd_u: Prior sd of the along-streak centre perturbation, px.
        pose_sd_v: Prior sd of the across-streak centre perturbation, px.
        pose_sd_psi_deg: Prior sd of the axis perturbation, degrees.
    """

    def __init__(
        self,
        input_dim: int = 32,
        beam_center=None,
        output_dim: int = 625,
        profile_shape=None,
        lambda_min: float | None = None,
        lambda_max: float | None = None,
        n_components: int = 3,
        init_grid_scale: float = 1.0,
        max_shift: float = 2.0,
        base_floor: float = 1e-3,
        geom_hidden: int = 32,
        pose_sd_u: float = 1.0,
        pose_sd_v: float = 1.0,
        pose_sd_psi_deg: float = 3.0,
    ) -> None:
        super().__init__()
        if beam_center is None:
            raise ValueError("streak_pose_profile needs beam_center")
        if min(pose_sd_u, pose_sd_v, pose_sd_psi_deg) <= 0:
            raise ValueError("every pose_sd must be positive")
        if profile_shape is None:
            side = int(round(math.sqrt(output_dim)))
            profile_shape = (1, side, side)
        d, h, w = (int(v) for v in profile_shape)
        if d != 1:
            raise ValueError("streak_pose_profile is 2-D")

        self.profile_shape = (d, h, w)
        self.beam_center = tuple(float(v) for v in beam_center)
        self.lambda_min, self.lambda_max = lambda_min, lambda_max
        self.K = K = int(n_components)
        self.cap = min(h, w) / 2
        self.max_shift = float(max_shift)
        self.floor = float(base_floor) / (h * w)

        # f(m) -> [along (K), across (K), weight logits (K), shift (2)];
        # the last bias starts on the window grid, the last weight near 0
        self.shape_head = nn.Sequential(
            nn.Linear(N_GEOM_FEATURES, geom_hidden),
            nn.SiLU(),
            nn.Linear(geom_hidden, geom_hidden),
            nn.SiLU(),
            nn.Linear(geom_hidden, 3 * K + 2),
        )
        nn.init.normal_(self.shape_head[-1].weight, std=1e-3)
        with torch.no_grad():
            self.shape_head[-1].bias.copy_(
                self._initial_theta(min(h, w), init_grid_scale)
            )

        # x -> (mu, raw sd) of q(z | x); starts at mu = 0, s = 1, so KL = 0
        self.pose_head = nn.Linear(int(input_dim), 6)
        nn.init.normal_(self.pose_head.weight, std=1e-3)
        with torch.no_grad():
            self.pose_head.bias.copy_(
                torch.tensor([0.0] * 3 + [math.log(math.expm1(1.0))] * 3)
            )

        self.register_buffer(
            "pose_sd",
            torch.tensor(
                [pose_sd_u, pose_sd_v, math.radians(pose_sd_psi_deg)]
            ),
        )

        # pixel centres relative to the window centre
        yy, xx = torch.meshgrid(
            torch.arange(h, dtype=torch.float32) - (h - 1) / 2,
            torch.arange(w, dtype=torch.float32) - (w - 1) / 2,
            indexing="ij",
        )
        self.register_buffer(
            "_px", xx.reshape(-1).contiguous(), persistent=False
        )
        self.register_buffer(
            "_py", yy.reshape(-1).contiguous(), persistent=False
        )

    def _width(self, raw: Tensor) -> Tensor:
        """Width in px, in (0, cap): cap tanh(softplus(raw) / cap)."""
        return self.cap * torch.tanh(F.softplus(raw) / self.cap)

    def _initial_theta(self, side: int, scale: float) -> Tensor:
        """Raw starting widths on a geometric grid set by the window, equal weights, zero shift."""
        K, cap = self.K, self.cap
        along = np.minimum(np.geomspace(1.0, side / 4, K) * scale, 0.9 * cap)
        across = np.minimum(np.geomspace(0.3, side / 8, K) * scale, 0.9 * cap)

        def inv(y):  # inverse of _width
            return np.log(np.expm1(cap * np.arctanh(y / cap)))

        th = np.concatenate(
            [inv(along), inv(across), np.zeros(K), np.zeros(2)]
        )
        return torch.tensor(th, dtype=torch.float32)

    def shape(self, feats: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Along widths a, across widths c, weights w (each (B, K)) and the shift (B, 2)."""
        K = self.K
        a, c, logits, shift = self.shape_head(feats).split([K, K, K, 2], -1)
        shift = self.max_shift * torch.tanh(shift / self.max_shift)
        return self._width(a), self._width(c), logits.softmax(-1), shift

    def centroid(self, metadata: dict, like: Tensor) -> tuple[Tensor, Tensor]:
        """Predicted centroid relative to the window centre, x and y (each (B,)), px."""
        _, h, w = self.profile_shape
        fx = metadata["xyzcal.px.0"].reshape(-1) - metadata["bbox.0"].reshape(
            -1
        )
        fy = metadata["xyzcal.px.1"].reshape(-1) - metadata["bbox.2"].reshape(
            -1
        )
        # DIALS puts pixel i's centre at i + 0.5; ours is at i - (side - 1) / 2
        return fx.to(like) - 0.5 - (w - 1) / 2, fy.to(like) - 0.5 - (h - 1) / 2

    def profile(
        self,
        metadata: dict,
        mask: Tensor | None,
        z: Tensor,
        like: Tensor,
    ) -> Tensor:
        """The profile at pose z, (S, B, 3) -> (S, B, n_pix), summing to 1 on the valid pixels."""
        feats, phi = geometry_features(
            metadata, self.beam_center, self.lambda_min, self.lambda_max
        )
        feats, phi = feats.to(like), phi.to(like)
        a, c, wk, shift = self.shape(feats)
        fx, fy = self.centroid(metadata, like)

        # pose in physical units; centre offset is in the streak frame at phi
        dz = z * self.pose_sd
        ox, oy = _rotate(
            shift[:, 0] + dz[..., 0], shift[:, 1] + dz[..., 1], phi
        )
        cx, cy = fx + ox, fy + oy  # (S, B)
        axis = phi + dz[..., 2]  # (S, B)

        # pixels in the frame of the axis about the centre: u along, v across
        u, v = _rotate(
            self._px - cx[..., None],
            self._py - cy[..., None],
            -axis[..., None],
        )  # (S, B, n_pix)

        g = torch.exp(
            -0.5
            * (
                u[..., None] ** 2 / (a[:, None] ** 2 + 1 / 12)
                + v[..., None] ** 2 / (c[:, None] ** 2 + 1 / 12)
            )
        )  # (S, B, n_pix, K)
        if mask is not None:
            g = g * mask.reshape(mask.shape[0], -1).to(g)[..., None]
        g = g / g.sum(-2, keepdim=True).clamp_min(1e-30)
        g = (g * wk[:, None]).sum(-1)
        return masked_softmax(torch.log(g + self.floor), mask)

    def posterior(self, x: Tensor) -> Normal:
        """q(z | x), batch shape (B, 3), in prior sds."""
        mu, raw = self.pose_head(x).chunk(2, -1)
        return Normal(mu, F.softplus(raw) + 1e-4)

    def forward(
        self,
        x: Tensor,
        mc_samples: int = 1,
        metadata: dict | None = None,
        **kwargs,
    ) -> ProfileSurrogateOutput:
        if metadata is None:
            raise ValueError("streak_pose_profile needs metadata")
        mask = kwargs.get("mask")
        q = self.posterior(x)
        z = q.rsample((mc_samples,))  # (S, B, 3)
        kl = kl_divergence(
            q, Normal(torch.zeros_like(q.loc), torch.ones_like(q.loc))
        ).sum(-1)
        zeros = x.new_zeros(x.shape[0], 1)
        return ProfileSurrogateOutput(
            zp=self.profile(metadata, mask, z, x),
            mean_profile=self.profile(metadata, mask, q.loc[None], x)[0],
            loc=zeros,
            scale=torch.ones_like(zeros),
            kl=kl,
        )


class StreakPoseProfile3D(StreakPoseProfileSurrogate):
    """`streak_pose_profile` for rotation data: the in-plane mixture times a rocking curve binned on the frames.

    Each component is separable,

        G_k(x, y, j) = G_k(x, y) * F_k(j),
        F_k(j) = Phi((j + 1 - t) / s_k) - Phi((j - t) / s_k),

    with G_k(x, y) the in-plane Gaussian of `streak_pose_profile`, j = 0..D-1
    the frames of the box, t = xyzcal.px.2 - bbox.4 + sd_w z_w the centroid in
    frames from the box's first frame edge, and s_k the rocking-curve sd in
    frames. F_k is the Gaussian integrated over each frame, which on coarse
    slicing is the whole frame-axis profile: a spot whose rocking width is
    below one frame splits between frames by where t sits against the edges.
    The width scales with the Lorentz factor,

        s_k = cap_t tanh(softplus(raw_k) / (max(|zeta|, zeta_min) cap_t)),

    so raw_k is the width at |zeta| = 1 and cap_t = D bounds it near the
    rotation axis. The shape head reads nine features with no wavelength:
    r, r^2, cos/sin phi, cos/sin 2 phi, zeta, |zeta|, r |zeta|. The pose
    gains z_w, a centroid shift along the frame axis with prior sd `pose_sd_w`
    frames.

    Args:
        profile_shape: Box as `(D, H, W)`.
        pose_sd_w: Prior sd of the frame-axis centroid perturbation, frames.
        frame_width_init: Starting rocking sd at |zeta| = 1, frames.
        zeta_min: Floor on |zeta| in the Lorentz scaling.
        **kwargs: As `StreakPoseProfileSurrogate`; `lambda_min`/`lambda_max`
            are accepted and unused.
    """

    def __init__(
        self,
        input_dim: int = 32,
        beam_center=None,
        output_dim: int = 1323,
        profile_shape=(3, 21, 21),
        n_components: int = 3,
        init_grid_scale: float = 1.0,
        geom_hidden: int = 32,
        pose_sd_u: float = 1.0,
        pose_sd_v: float = 1.0,
        pose_sd_psi_deg: float = 3.0,
        pose_sd_w: float = 0.25,
        frame_width_init: float = 0.3,
        zeta_min: float = 0.05,
        **kwargs,
    ) -> None:
        d, h, w = (int(v) for v in profile_shape)
        if d * h * w != int(output_dim):
            raise ValueError(f"profile_shape {(d, h, w)} has {d * h * w} pixels, output_dim is {output_dim}")
        if pose_sd_w <= 0 or frame_width_init <= 0 or zeta_min <= 0:
            raise ValueError("pose_sd_w, frame_width_init and zeta_min must be positive")
        # the in-plane part is the 2-D model's: its grid, cap, floor and helpers
        super().__init__(
            input_dim=input_dim,
            beam_center=beam_center,
            output_dim=h * w,
            profile_shape=(1, h, w),
            n_components=n_components,
            init_grid_scale=init_grid_scale,
            geom_hidden=geom_hidden,
            pose_sd_u=pose_sd_u,
            pose_sd_v=pose_sd_v,
            pose_sd_psi_deg=pose_sd_psi_deg,
            **kwargs,
        )
        self.profile_shape = (d, h, w)
        self.floor = self.floor / d  # base_floor spread over D H W voxels
        self.cap_t = float(d)
        self.zeta_min = float(zeta_min)
        K = self.K

        # f(m) -> [along (K), across (K), rocking (K), weight logits (K), shift (2)]
        self.shape_head = nn.Sequential(
            nn.Linear(9, geom_hidden),
            nn.SiLU(),
            nn.Linear(geom_hidden, geom_hidden),
            nn.SiLU(),
            nn.Linear(geom_hidden, 4 * K + 2),
        )
        nn.init.normal_(self.shape_head[-1].weight, std=1e-3)
        th2 = self._initial_theta(min(h, w), init_grid_scale)
        cap_t = self.cap_t
        raw_t = math.log(math.expm1(cap_t * math.atanh(frame_width_init / cap_t)))
        with torch.no_grad():
            self.shape_head[-1].bias.copy_(
                torch.cat([th2[: 2 * K], torch.full((K,), raw_t), th2[2 * K :]])
            )

        # x -> (mu, raw sd) of q(z | x), z = (z_u, z_v, z_psi, z_w)
        self.pose_head = nn.Linear(int(input_dim), 8)
        nn.init.normal_(self.pose_head.weight, std=1e-3)
        with torch.no_grad():
            self.pose_head.bias.copy_(torch.tensor([0.0] * 4 + [math.log(math.expm1(1.0))] * 4))
        self.pose_sd = torch.tensor([pose_sd_u, pose_sd_v, math.radians(pose_sd_psi_deg), pose_sd_w])

    def features(self, metadata: dict, like: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Nine geometry features (B, 9), the azimuth phi (B,) and |zeta| (B,)."""
        _, r, phi = detector_polar(metadata, self.beam_center)
        r, phi = r.to(like), phi.to(like)
        zeta = metadata["zeta"].reshape(-1).to(like)
        az = zeta.abs()
        feats = torch.stack(
            [r, r**2, torch.cos(phi), torch.sin(phi), torch.cos(2 * phi), torch.sin(2 * phi), zeta, az, r * az],
            dim=-1,
        )
        return feats, phi, az

    def profile(self, metadata: dict, mask: Tensor | None, z: Tensor, like: Tensor) -> Tensor:
        """The profile at pose z, (S, B, 4) -> (S, B, D H W), summing to 1 on the valid voxels."""
        K = self.K
        d, h, w = self.profile_shape
        feats, phi, az = self.features(metadata, like)
        a, c, raw_t, logits, shift = self.shape_head(feats).split([K, K, K, K, 2], -1)
        shift = self.max_shift * torch.tanh(shift / self.max_shift)
        a, c, wk = self._width(a), self._width(c), logits.softmax(-1)
        lor = az.clamp_min(self.zeta_min)[:, None] * self.cap_t
        s_t = self.cap_t * torch.tanh(F.softplus(raw_t) / lor)  # (B, K), frames
        fx, fy = self.centroid(metadata, like)

        dz = z * self.pose_sd
        ox, oy = _rotate(shift[:, 0] + dz[..., 0], shift[:, 1] + dz[..., 1], phi)
        cx, cy = fx + ox, fy + oy  # (S, B)
        axis = phi + dz[..., 2]
        u, v = _rotate(self._px - cx[..., None], self._py - cy[..., None], -axis[..., None])
        gxy = torch.exp(
            -0.5 * (u[..., None] ** 2 / (a[:, None] ** 2 + 1 / 12) + v[..., None] ** 2 / (c[:, None] ** 2 + 1 / 12))
        )  # (S, B, H W, K)

        # centroid in frames from the box's first frame edge; frame j spans [j, j + 1)
        t0 = metadata["xyzcal.px.2"].reshape(-1).to(like) - metadata["bbox.4"].reshape(-1).to(like)
        t = t0 + dz[..., 3]  # (S, B)
        edges = torch.arange(d + 1, dtype=like.dtype, device=like.device)
        cdf = torch.special.ndtr((edges[:, None] - t[..., None, None]) / s_t[:, None, :])  # (S, B, D+1, K)
        ft = cdf[..., 1:, :] - cdf[..., :-1, :]  # (S, B, D, K)

        g = (ft[..., :, None, :] * gxy[..., None, :, :]).reshape(*gxy.shape[:2], d * h * w, K)
        if mask is not None:
            g = g * mask.reshape(mask.shape[0], -1).to(g)[..., None]
        g = g / g.sum(-2, keepdim=True).clamp_min(1e-30)
        g = (g * wk[:, None]).sum(-1)
        return masked_softmax(torch.log(g + self.floor), mask)
