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


def _hermite_orders(order: int) -> list[tuple[int, int]]:
    """(m, n) with m + n <= order, by total order then m."""
    return [(m, t - m) for t in range(order + 1) for m in range(t, -1, -1)]


def _hermite_e(n: int, x: Tensor) -> Tensor:
    """Probabilists' Hermite polynomial He_n(x) by the three-term recurrence."""
    h0, h1 = torch.ones_like(x), x
    if n == 0:
        return h0
    for k in range(1, n):
        h0, h1 = h1, x * h1 - k * h0
    return h1


class StreakPoseResidualProfile(StreakPoseProfileSurrogate):
    """`streak_pose_profile` with a Hermite-function redistribution of mass in the frame of the posed axis.

        log p = log(sum_k w_k G_k + floor) + sum_j b_j phi_j(u / s_u, v / s_v),   softmax over valid pixels
        phi_j(u', v') = He_m(u') He_n(v') exp(-(u'^2 + v'^2) / 4) / sqrt(m! n!),   m + n <= `residual_order`
        b = beta(m) + residual_sd * z_b,   q(z_b | x) = N(mu(x), s(x)^2),   p(z_b) = N(0, I)

    u, v are the pixel offsets along and across the posed axis about the posed centre, exactly as
    in the parent, and s_u, s_v the mixture's weight-averaged widths, sqrt(sum_k w_k (a_k^2 + 1/12))
    and the same in c, so the correction follows the axis and scales with the spot. Odd orders move
    mass to one side of the centre (a comet tail, or none), even orders flatten or sharpen it.

    beta(m) is an MLP of the nine geometry features: the systematic redistribution at a detector
    position and wavelength, and what a reflection too faint to move z_b falls back on. z_b is the
    reflection's own deviation, from the same encoder output x as the pose; its KL joins the pose's.
    The latent is z = (z_u, z_v, z_psi, z_b), so the parent's `forward` (sampling, KL against
    N(0, I), the mean profile at q's mean) applies unchanged.

    beta's last layer and the z_b head start at weights of sd 1e-3 and zero bias, so at
    initialisation b = residual_sd * z_b with z_b ~ q = N(0, 1) and the KL is 0, as for the pose.

    Args (beyond the parent's):
        residual_order: Highest total Hermite order m + n; (order + 1)(order + 2) / 2 functions.
        residual_sd: Prior sd of each coefficient's per-reflection deviation, in log-profile units.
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
        residual_order: int = 3,
        residual_sd: float = 0.5,
    ) -> None:
        super().__init__(
            input_dim=input_dim, beam_center=beam_center, output_dim=output_dim, profile_shape=profile_shape,
            lambda_min=lambda_min, lambda_max=lambda_max, n_components=n_components,
            init_grid_scale=init_grid_scale, max_shift=max_shift, base_floor=base_floor, geom_hidden=geom_hidden,
            pose_sd_u=pose_sd_u, pose_sd_v=pose_sd_v, pose_sd_psi_deg=pose_sd_psi_deg,
        )
        if residual_order < 0 or residual_sd <= 0:
            raise ValueError("residual_order must be >= 0 and residual_sd > 0")
        self.orders = _hermite_orders(int(residual_order))
        self.J = J = len(self.orders)
        self.residual_sd = float(residual_sd)
        self.register_buffer("_herm_norm", torch.tensor(
            [1.0 / math.sqrt(math.factorial(m) * math.factorial(n)) for m, n in self.orders]),
            persistent=False)

        self.residual_mean_head = nn.Sequential(
            nn.Linear(N_GEOM_FEATURES, geom_hidden),
            nn.SiLU(),
            nn.Linear(geom_hidden, J),
        )
        nn.init.normal_(self.residual_mean_head[-1].weight, std=1e-3)
        nn.init.zeros_(self.residual_mean_head[-1].bias)

        self.residual_head = nn.Linear(int(input_dim), 2 * J)
        nn.init.normal_(self.residual_head.weight, std=1e-3)
        with torch.no_grad():
            self.residual_head.bias.copy_(torch.tensor([0.0] * J + [math.log(math.expm1(1.0))] * J))

    def posterior(self, x: Tensor) -> Normal:
        """q(z | x), batch shape (B, 3 + J): the pose's three coordinates, then z_b."""
        mu_p, raw_p = self.pose_head(x).chunk(2, -1)
        mu_b, raw_b = self.residual_head(x).chunk(2, -1)
        return Normal(torch.cat([mu_p, mu_b], -1), F.softplus(torch.cat([raw_p, raw_b], -1)) + 1e-4)

    def residual_basis(self, u: Tensor, v: Tensor) -> Tensor:
        """phi_j at scaled coordinates u', v' (each (S, B, n_pix)) -> (S, B, n_pix, J)."""
        env = torch.exp(-0.25 * (u * u + v * v))
        hu = {m: _hermite_e(m, u) for m in {m for m, _ in self.orders}}
        hv = {n: _hermite_e(n, v) for n in {n for _, n in self.orders}}
        return torch.stack([hu[m] * hv[n] for m, n in self.orders], -1) * env[..., None] * self._herm_norm

    def profile(self, metadata: dict, mask: Tensor | None, z: Tensor, like: Tensor) -> Tensor:
        """The profile at latent z, (S, B, 3 + J) -> (S, B, n_pix), summing to 1 on the valid pixels."""
        feats, phi = geometry_features(metadata, self.beam_center, self.lambda_min, self.lambda_max)
        feats, phi = feats.to(like), phi.to(like)
        a, c, wk, shift = self.shape(feats)
        fx, fy = self.centroid(metadata, like)

        # the parent's rendering, on the pose coordinates of z
        dz = z[..., :3] * self.pose_sd
        ox, oy = _rotate(shift[:, 0] + dz[..., 0], shift[:, 1] + dz[..., 1], phi)
        cx, cy = fx + ox, fy + oy
        axis = phi + dz[..., 2]
        u, v = _rotate(self._px - cx[..., None], self._py - cy[..., None], -axis[..., None])
        g = torch.exp(-0.5 * (u[..., None] ** 2 / (a[:, None] ** 2 + 1 / 12)
                              + v[..., None] ** 2 / (c[:, None] ** 2 + 1 / 12)))
        if mask is not None:
            g = g * mask.reshape(mask.shape[0], -1).to(g)[..., None]
        g = g / g.sum(-2, keepdim=True).clamp_min(1e-30)
        g = (g * wk[:, None]).sum(-1)

        # the redistribution, in the same frame, scaled by the mixture's widths
        s_u = torch.sqrt((wk * (a ** 2 + 1 / 12)).sum(-1))  # (B,)
        s_v = torch.sqrt((wk * (c ** 2 + 1 / 12)).sum(-1))
        b = self.residual_mean_head(feats) + self.residual_sd * z[..., 3:]  # (S, B, J)
        phi_j = self.residual_basis(u / s_u[:, None], v / s_v[:, None])
        r = (phi_j * b[..., None, :]).sum(-1)
        return masked_softmax(torch.log(g + self.floor) + r, mask)


class StreakPoseImageProfile(StreakPoseProfileSurrogate):
    """`streak_pose_profile` whose shape and shift are a function of geometry and of the image.

        (a_k, c_k, w_k, shift) = g(f([m, e_i])),   e_i in R^E a learned vector for image i = `image_num`

    Every other part of the parent is unchanged. The per-image vector lets the mixture widths, weights
    and the centre shift differ from image to image and, through f, across the detector within an
    image; it is fitted by all reflections on the image, which the bright ones dominate, so a faint
    reflection inherits the shape its image's bright reflections show. laue.integrate pools the same
    information by averaging the profiles of the k nearest strong spots on the image.

    e_i starts at 0 and the columns of f's first layer that read it at PyTorch's default
    initialisation, so the profile at initialisation is a function of geometry alone, the gradient
    reaches e through those columns, and the columns through e from the first step. Rows of the
    embedding for image numbers absent from the data receive no gradient and stay at 0.

    Args (beyond the parent's):
        n_images: Rows of the embedding; every `image_num` must be below it.
        image_embed_dim: E.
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
        n_images: int = 256,
        image_embed_dim: int = 8,
    ) -> None:
        super().__init__(
            input_dim=input_dim, beam_center=beam_center, output_dim=output_dim, profile_shape=profile_shape,
            lambda_min=lambda_min, lambda_max=lambda_max, n_components=n_components,
            init_grid_scale=init_grid_scale, max_shift=max_shift, base_floor=base_floor, geom_hidden=geom_hidden,
            pose_sd_u=pose_sd_u, pose_sd_v=pose_sd_v, pose_sd_psi_deg=pose_sd_psi_deg,
        )
        if n_images < 1 or image_embed_dim < 1:
            raise ValueError("n_images and image_embed_dim must be positive")
        self.n_images = int(n_images)
        self.image_embed = nn.Embedding(self.n_images, int(image_embed_dim))
        nn.init.zeros_(self.image_embed.weight)

        # f's first layer widened by E input columns; the geometry columns keep the parent's values
        first = self.shape_head[0]
        wide = nn.Linear(N_GEOM_FEATURES + int(image_embed_dim), first.out_features)
        with torch.no_grad():
            wide.weight[:, :N_GEOM_FEATURES].copy_(first.weight)
            wide.bias.copy_(first.bias)
        self.shape_head[0] = wide
        self._embed: Tensor | None = None

    def image_vectors(self, metadata: dict, like: Tensor) -> Tensor:
        """e_i for each reflection, (B, E)."""
        idx = metadata["image_num"].reshape(-1).long().to(self.image_embed.weight.device)
        if idx.numel() and (int(idx.min()) < 0 or int(idx.max()) >= self.n_images):
            raise ValueError(f"image_num outside [0, {self.n_images}); raise n_images")
        return self.image_embed(idx).to(like)

    def shape(self, feats: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        if self._embed is None:
            raise RuntimeError("streak_pose_image_profile.shape is called through profile")
        return super().shape(torch.cat([feats, self._embed], -1))

    def profile(self, metadata: dict, mask: Tensor | None, z: Tensor, like: Tensor) -> Tensor:
        """The parent's profile, with e_i appended to the geometry features."""
        if "image_num" not in metadata:
            raise ValueError("streak_pose_image_profile needs image_num in the metadata")
        self._embed = self.image_vectors(metadata, like)
        try:
            return super().profile(metadata, mask, z, like)
        finally:
            self._embed = None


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


def _log1mexp(x: Tensor) -> Tensor:
    """log(1 - exp(x)) for x < 0, accurate at both ends; x is clamped just below 0."""
    x = x.clamp(max=-1e-20)
    return torch.where(x > -math.log(2.0), torch.log(-torch.expm1(x)), torch.log1p(-torch.exp(x)))


def _log_ndtr_diff(a: Tensor, b: Tensor) -> Tensor:
    """log(Phi(b) - Phi(a)) for b > a, from the tail the interval is nearer, so neither term rounds to 1."""
    flip = a > 0
    lo, hi = torch.where(flip, -b, a), torch.where(flip, -a, b)
    lhi = torch.special.log_ndtr(hi)
    return lhi + _log1mexp(torch.special.log_ndtr(lo) - lhi)


class StreakPoseProfile3DStable(StreakPoseProfile3D):
    """`streak_pose_profile_3d` evaluated in log space, with the pose posterior's scale bounded.

    The profile is the same function of the same parameters. What changes is
    the arithmetic: each component's frame masses are `log(Phi(b) - Phi(a))`
    taken from the nearer tail, its normaliser over the valid voxels is a
    logsumexp, and the mixture is a logsumexp over k. In
    `streak_pose_profile_3d` a component whose mass inside the valid voxels is
    near zero -- a narrow rocking curve centred on a masked frame, or a pose
    sample that moves the centroid out of the box -- is divided by that mass,
    and the gradient grows as its inverse: 1e26 on 9b7c at epoch 4, whose
    float32 sum of squares overflows, so norm clipping multiplied every
    gradient by 0 for the remaining 45 epochs. In log space the derivative of
    the normaliser is a softmax weight, bounded by 1.

    The pose posterior's scale is `pose_scale_max * sigmoid(raw)`, so q(z | x)
    cannot be wider than `pose_scale_max` prior sds (9b7c went to 17).

    Args:
        pose_scale_max: Upper bound on the pose posterior sd, in prior sds.
        pose_scale_init: Starting pose posterior sd, in prior sds; below
            `pose_scale_max`.
        **kwargs: As `StreakPoseProfile3D`.
    """

    def __init__(self, pose_scale_max: float = 1.0, pose_scale_init: float = 0.9, **kwargs) -> None:
        super().__init__(**kwargs)
        if not 0 < pose_scale_init < pose_scale_max:
            raise ValueError("need 0 < pose_scale_init < pose_scale_max")
        self.pose_scale_max = float(pose_scale_max)
        r = pose_scale_init / pose_scale_max
        with torch.no_grad():
            self.pose_head.bias[4:] = math.log(r / (1 - r))

    def posterior(self, x: Tensor) -> Normal:
        """q(z | x), batch shape (B, 4), in prior sds; sd in (0, pose_scale_max)."""
        mu, raw = self.pose_head(x).chunk(2, -1)
        return Normal(mu, self.pose_scale_max * torch.sigmoid(raw) + 1e-4)

    def shape3(self, metadata: dict, like: Tensor):
        """Along and across widths (px), rocking sds (frames), log weights (each (B, K)), shift (B, 2), phi, |zeta|."""
        K = self.K
        feats, phi, az = self.features(metadata, like)
        a, c, raw_t, logits, shift = self.shape_head(feats).split([K, K, K, K, 2], -1)
        shift = self.max_shift * torch.tanh(shift / self.max_shift)
        s_t = self.cap_t * torch.tanh(F.softplus(raw_t) / (az.clamp_min(self.zeta_min)[:, None] * self.cap_t))
        return self._width(a), self._width(c), s_t, logits.log_softmax(-1), shift, phi

    def profile(self, metadata: dict, mask: Tensor | None, z: Tensor, like: Tensor) -> Tensor:
        """The profile at pose z, (S, B, 4) -> (S, B, D H W), summing to 1 on the valid voxels."""
        d, h, w = self.profile_shape
        a, c, s_t, log_w, shift, phi = self.shape3(metadata, like)
        fx, fy = self.centroid(metadata, like)

        dz = z * self.pose_sd.to(like)
        ox, oy = _rotate(shift[:, 0] + dz[..., 0], shift[:, 1] + dz[..., 1], phi)
        cx, cy = fx + ox, fy + oy  # (S, B)
        axis = phi + dz[..., 2]
        u, v = _rotate(self._px - cx[..., None], self._py - cy[..., None], -axis[..., None])
        log_xy = -0.5 * (
            u[..., None] ** 2 / (a[:, None] ** 2 + 1 / 12) + v[..., None] ** 2 / (c[:, None] ** 2 + 1 / 12)
        )  # (S, B, H W, K)

        t0 = metadata["xyzcal.px.2"].reshape(-1).to(like) - metadata["bbox.4"].reshape(-1).to(like)
        t = t0 + dz[..., 3]  # (S, B)
        edges = torch.arange(d + 1, dtype=like.dtype, device=like.device)
        e = (edges[:, None] - t[..., None, None]) / s_t[:, None, :]  # (S, B, D+1, K)
        log_ft = _log_ndtr_diff(e[..., :-1, :], e[..., 1:, :])  # (S, B, D, K)

        logg = (log_ft[..., :, None, :] + log_xy[..., None, :, :]).reshape(*log_xy.shape[:2], d * h * w, -1)
        # the mask enters the normaliser only; logg stays finite everywhere, so no
        # logsumexp below sees an all -inf row (whose backward is 0 / 0), and
        # masked_softmax removes the masked voxels at the end as before
        lse_in = logg
        if mask is not None:
            valid = mask.reshape(mask.shape[0], -1).to(torch.bool)
            valid = valid | ~valid.any(-1, keepdim=True)  # a box with no valid voxel normalises over all
            lse_in = logg.masked_fill(~valid[..., None], float("-inf"))
        lse = torch.logsumexp(lse_in, dim=-2, keepdim=True)
        log_g = torch.logsumexp(logg - lse + log_w[:, None], dim=-1)  # (S, B, D H W)
        log_floor = torch.full_like(log_g, math.log(self.floor))
        return masked_softmax(torch.logaddexp(log_g, log_floor), mask)


class StreakPoseProfile3DStrong(StreakPoseProfile3DStable):
    """`streak_pose_profile_3d_stable` whose shape is learned from the strong reflections.

    Every reflection uses the profile; how much its likelihood gradient moves
    the profile's parameters is scaled per reflection by

        w = sigmoid((snr - snr_mid) / snr_width),   held fixed in the backward pass,

    through `p_used = w p + (1 - w) stopgrad(p)`, which has the value p. A weak
    box fits a flat profile and a floor background as well as a compact
    profile and a flat background, so its gradient on the shared width
    function is not information about the width; this removes it rather than
    letting the many weak reflections at high resolution set the width there.
    snr is read from the reflection's own counts,

        snr = sum_valid (c - b) / sqrt(sum_valid c + 1),   b = median of the valid counts,

    the summation estimate on the box with the median as background.

    Args:
        snr_mid: snr at which w = 1/2.
        snr_width: Width of the sigmoid in snr.
        **kwargs: As `StreakPoseProfile3DStable`.
    """

    def __init__(self, snr_mid: float = 5.0, snr_width: float = 1.0, **kwargs) -> None:
        super().__init__(**kwargs)
        if snr_width <= 0:
            raise ValueError("snr_width must be positive")
        self.snr_mid, self.snr_width = float(snr_mid), float(snr_width)

    @staticmethod
    def box_snr(counts: Tensor, mask: Tensor | None) -> Tensor:
        """Summation snr per reflection, (B,), from the raw counts with the box median as background."""
        c = counts.reshape(counts.shape[0], -1).float()
        m = torch.ones_like(c, dtype=torch.bool) if mask is None else mask.reshape(c.shape[0], -1).bool()
        b = torch.nanmedian(torch.where(m, c, torch.full_like(c, float("nan"))), dim=-1).values.nan_to_num(0.0)
        excess = ((c - b[:, None]) * m).sum(-1)
        return excess / torch.sqrt((c * m).sum(-1) + 1.0)

    def strong_weight(self, counts: Tensor | None, mask: Tensor | None) -> Tensor | None:
        if counts is None:
            return None
        with torch.no_grad():
            return torch.sigmoid((self.box_snr(counts, mask) - self.snr_mid) / self.snr_width)

    def forward(self, x: Tensor, mc_samples: int = 1, metadata: dict | None = None, **kwargs) -> ProfileSurrogateOutput:
        out = super().forward(x, mc_samples=mc_samples, metadata=metadata, **kwargs)
        wr = self.strong_weight(kwargs.get("counts"), kwargs.get("mask"))
        if wr is None:
            return out
        wr = wr.to(out.zp)
        zp = wr[None, :, None] * out.zp + (1 - wr[None, :, None]) * out.zp.detach()
        mp = wr[:, None] * out.mean_profile + (1 - wr[:, None]) * out.mean_profile.detach()
        return ProfileSurrogateOutput(zp=zp, mean_profile=mp, loc=out.loc, scale=out.scale, kl=out.kl)


class StreakPoseProfile3DParametric(StreakPoseProfile3DStrong):
    """`streak_pose_profile_3d_strong` with the shape network replaced by a closed form in r and zeta.

    Per component k, with r the radius over the beam-centre radius,

        a_k = cap tanh( sqrt(a0_k^2 + (a1_k r)^2) / cap ),   c_k likewise from c0_k, c1_k,
        s_k = cap_t tanh( t_k / (max(|zeta|, zeta_min) cap_t) ),
        w = softmax(logits),   shift a global 2-vector, bounded by max_shift,

    with a0, a1, c0, c1, t positive through softplus: 6 K + 2 numbers in all.
    The width at large r then follows from the width at mid r, where the
    strong reflections are, instead of from whatever reflections dominate
    there. The axis stays the analytic azimuth, as in every streak model.
    Starts at the widths `streak_pose_profile_3d` starts at, with a1 = c1 = 0.1 px.

    Args:
        **kwargs: As `StreakPoseProfile3DStrong`; `geom_hidden` is accepted and unused.
    """

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        K = self.K
        # the starting widths of the network form: its last bias, unpacked as there
        b0 = self.shape_head[-1].bias.detach()
        # uncapped, since shape3 applies the cap after the closed form
        a_init = self.cap * torch.atanh((self._width(b0[:K]) / self.cap).clamp(max=0.999))
        c_init = self.cap * torch.atanh((self._width(b0[K : 2 * K]) / self.cap).clamp(max=0.999))
        t_init = F.softplus(b0[2 * K : 3 * K])  # t_k: the rocking width at |zeta| = 1 before the cap

        def inv_softplus(y):
            return torch.log(torch.expm1(torch.as_tensor(y, dtype=torch.float32)))

        del self.shape_head
        self.raw_a0 = nn.Parameter(inv_softplus(a_init.clamp_min(1e-3)))
        self.raw_c0 = nn.Parameter(inv_softplus(c_init.clamp_min(1e-3)))
        self.raw_a1 = nn.Parameter(torch.full((K,), float(inv_softplus(0.1))))
        self.raw_c1 = nn.Parameter(torch.full((K,), float(inv_softplus(0.1))))
        self.raw_t = nn.Parameter(inv_softplus(t_init.clamp_min(1e-3)))
        self.logits = nn.Parameter(torch.zeros(K))
        self.raw_shift = nn.Parameter(torch.zeros(2))

    def shape3(self, metadata: dict, like: Tensor):
        _, r, phi = detector_polar(metadata, self.beam_center)
        r, phi = r.to(like), phi.to(like)
        az = metadata["zeta"].reshape(-1).to(like).abs()
        B = r.shape[0]
        a = torch.sqrt(F.softplus(self.raw_a0) ** 2 + (F.softplus(self.raw_a1) * r[:, None]) ** 2)
        c = torch.sqrt(F.softplus(self.raw_c0) ** 2 + (F.softplus(self.raw_c1) * r[:, None]) ** 2)
        a = self.cap * torch.tanh(a / self.cap)
        c = self.cap * torch.tanh(c / self.cap)
        s_t = self.cap_t * torch.tanh(F.softplus(self.raw_t) / (az.clamp_min(self.zeta_min)[:, None] * self.cap_t))
        log_w = self.logits.log_softmax(-1).expand(B, -1)
        shift = (self.max_shift * torch.tanh(self.raw_shift / self.max_shift)).expand(B, -1)
        return a, c, s_t, log_w, shift, phi


def _chain_arg_names(cls) -> tuple[str, ...]:
    """Explicit constructor arguments of `cls` and of each streak_pose class it forwards **kwargs to."""
    import inspect

    names: set[str] = set()
    for c in cls.__mro__:
        if not (isinstance(c, type) and issubclass(c, StreakPoseProfileSurrogate)):
            continue
        params = inspect.signature(c.__init__).parameters
        names |= {n for n, p in params.items() if n != "self" and p.kind not in (p.VAR_KEYWORD, p.VAR_POSITIONAL)}
    return tuple(sorted(names))


# the factory validates config args against `arg_names` when a class forwards **kwargs
for _cls in (StreakPoseProfile3DStable, StreakPoseProfile3DStrong, StreakPoseProfile3DParametric):
    _cls.arg_names = _chain_arg_names(_cls)
del _cls
