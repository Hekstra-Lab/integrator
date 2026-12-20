"""`streak_pose_profile` whose shape and shift also read what the reflection's strong neighbours show.

laue.integrate gives every reflection the profile averaged over its k nearest strong spots on the
same image. `streak_pose_profile` instead gives a faint reflection the profile its geometry
predicts, one function of (x, y, lambda) shared by all images, so whatever differs between images
or locally on the detector is error that no amount of data removes. The classes here keep the
parent's model and add one input to its geometry MLP f:

    (a_k, c_k, w_k, shift) = g(f([m, e])),   e = h(context of the reflection) in R^E

with the context read from `scripts/poly/make_profile_context.py`'s file: per strong spot
(non-zero `xyzobs.px`), its measured centroid offset from the prediction (du, dv, radial frame),
second moments (suu, svv, suv), log signal and log SNR, and a normalised 9 x 9 patch; per
reflection, its k nearest strong spots on the same image, itself excluded. The four classes differ
only in h:

    streak_pose_setpool_profile     Set Transformer pooling (seed queries attending to all the
                                    image's strong spots): one vector per image, computed from the
                                    spots instead of stored, so it also serves an unseen image
    streak_pose_attention_profile   cross-attention of the reflection's geometry over its k
                                    nearest strong spots, keys and values from each spot's
                                    measurement and its position relative to the reflection
                                    (an attentive neural process; laue's average with learned
                                    weights)
    streak_pose_graph_profile       two EdgeConv layers: each neighbour first aggregates its own
                                    strong neighbours, then the reflection aggregates the
                                    neighbours (mean and max)
    streak_pose_gp_profile          Gaussian-process regression of the five neighbour moments to
                                    the reflection's position (squared-exponential kernel in
                                    detector position and wavelength, noise sd_n^2 + tau^2 / snr),
                                    posterior means and log variances as the context; kernel
                                    hyperparameters trained by the ELBO

e enters through E extra input columns of f's first layer, initialised to zero, so at
initialisation every class renders the parent's profile; the gradient reaches those columns
through e at once and h through the columns from the first update. A reflection with no strong
neighbour attends to a learned null token (attention) or gets the GP prior (GP) and zero
aggregates (graph).

The context arrays are buffers that are not saved in checkpoints; the file is read again whenever
the model is built, so it must exist wherever the config is used.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
from torch import Tensor

from integrator.model.distributions.profile_geometry import (
    N_GEOM_FEATURES,
    geometry_features,
)
from integrator.model.distributions.streak_pose_profile import (
    StreakPoseProfileSurrogate,
    _rotate,
)

N_MEAS = 7  # du, dv, log suu, log svv, rho_uv, log1p S, log1p snr
N_MOMENTS = 5  # the first five: what the GP regresses
N_PATCH = 81
N_REL = 4  # du, dv (target frame, / 100 px), d lambda (half-band units), distance / 100 px
POS_SCALE = 100.0


def _mlp(i: int, h: int, o: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(i, h), nn.SiLU(), nn.Linear(h, o))


class StreakPoseContextProfile(StreakPoseProfileSurrogate):
    """Base: loads the context file, builds relative positions, widens f. Subclasses define `context`.

    Args (beyond the parent's):
        context_file: Path of `make_profile_context.py`'s npz for this dataset.
        context_dim: E.
        n_neighbours: Neighbours used per reflection, at most the file's k.
        token_dim: Width of the learned tokens.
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
        context_file: str | None = None,
        context_dim: int = 16,
        n_neighbours: int = 16,
        token_dim: int = 32,
    ) -> None:
        super().__init__(
            input_dim=input_dim, beam_center=beam_center, output_dim=output_dim, profile_shape=profile_shape,
            lambda_min=lambda_min, lambda_max=lambda_max, n_components=n_components,
            init_grid_scale=init_grid_scale, max_shift=max_shift, base_floor=base_floor, geom_hidden=geom_hidden,
            pose_sd_u=pose_sd_u, pose_sd_v=pose_sd_v, pose_sd_psi_deg=pose_sd_psi_deg,
        )
        if context_file is None:
            raise ValueError(f"{type(self).__name__} needs context_file (scripts/poly/make_profile_context.py)")
        self.context_dim, self.token_dim = int(context_dim), int(token_dim)
        z = np.load(context_file)
        k_file = z["nbr"].shape[1]
        if not 1 <= n_neighbours <= k_file:
            raise ValueError(f"n_neighbours must be in [1, {k_file}] for {context_file}")
        self.n_nbr = int(n_neighbours)

        suu = z["suu"].astype(np.float64) + 1 / 12
        svv = z["svv"].astype(np.float64) + 1 / 12
        meas = np.stack([
            z["du"], z["dv"], np.log(suu), np.log(svv), z["suv"] / np.sqrt(suu * svv),
            np.log1p(np.maximum(z["S"], 0)), np.log1p(np.maximum(z["snr"], 0)),
        ], 1).astype(np.float64)
        mean, sd = meas.mean(0), meas.std(0) + 1e-6
        self._buf("meas", (meas - mean) / sd)  # (M, 7), standardised over the strong spots
        self._buf("snr", np.maximum(z["snr"], 1e-3))
        self._buf("patch", z["patch"])
        self._buf("s_xy", z["strong_xy"])
        self._buf("s_lam", z["strong_wavelength"])
        self._buf("s_image", z["strong_image"], torch.long)
        self._buf("s_rows", z["strong_rows"], torch.long)
        self._buf("nbr", z["nbr"][:, : self.n_nbr], torch.long)
        n_rows = int(z["nbr"].shape[0])
        # row of the strong arrays for a reflection row, -1 if not strong
        strong_of = np.full(n_rows, -1, dtype=np.int64)
        strong_of[z["strong_rows"]] = np.arange(len(z["strong_rows"]))
        self._buf("strong_of", strong_of, torch.long)
        sg, sphi = geometry_features(
            {"xyzcal.px.0": self.s_xy[:, 0], "xyzcal.px.1": self.s_xy[:, 1], "wavelength": self.s_lam},
            self.beam_center, self.lambda_min, self.lambda_max)
        self.register_buffer("s_geom", sg.float(), persistent=False)
        self.register_buffer("s_phi", sphi.float(), persistent=False)
        lo, hi = (lambda_min or 1.0), (lambda_max or 1.0)
        self.lam_half = max(0.5 * (hi - lo), 1e-3)

        # f's first layer widened by E input columns, starting at 0
        first = self.shape_head[0]
        wide = nn.Linear(N_GEOM_FEATURES + self.context_dim, first.out_features)
        with torch.no_grad():
            wide.weight.zero_()
            wide.weight[:, :N_GEOM_FEATURES].copy_(first.weight)
            wide.bias.copy_(first.bias)
        self.shape_head[0] = wide
        self._ctx: Tensor | None = None

    def _buf(self, name: str, arr, dtype=torch.float32) -> None:
        self.register_buffer(name, torch.as_tensor(np.asarray(arr), dtype=dtype), persistent=False)

    # ---- pieces the subclasses share ----

    def rows(self, metadata: dict) -> Tensor:
        r = metadata["refl_ids"].reshape(-1).long().to(self.nbr.device)
        if r.numel() and (int(r.min()) < 0 or int(r.max()) >= self.nbr.shape[0]):
            raise ValueError("refl_ids outside the context file's rows; was it made from this dataset?")
        return r

    def tokens_in(self, j: Tensor) -> Tensor:
        """A strong spot's own inputs: measurement, patch, absolute geometry; j (...,) -> (..., 97)."""
        j = j.clamp_min(0)
        return torch.cat([self.meas[j], self.patch[j], self.s_geom[j]], -1)

    def relpos(self, xy: Tensor, lam: Tensor, phi: Tensor, j: Tensor) -> Tensor:
        """Strong spot j relative to a point (xy (..., 2), lam (...), phi (...)), in the point's radial frame."""
        j = j.clamp_min(0)
        d = self.s_xy[j] - xy[..., None, :]
        du, dv = _rotate(d[..., 0], d[..., 1], -phi[..., None])
        dl = (self.s_lam[j] - lam[..., None]) / self.lam_half
        return torch.stack([du / POS_SCALE, dv / POS_SCALE, dl, torch.hypot(du, dv) / POS_SCALE], -1)

    def target(self, metadata: dict, like: Tensor) -> tuple[Tensor, Tensor]:
        xy = torch.stack([metadata["xyzcal.px.0"].reshape(-1), metadata["xyzcal.px.1"].reshape(-1)], -1).to(like)
        lam = metadata.get("wavelength")
        lam = (lam.reshape(-1) if lam is not None else torch.ones(xy.shape[0])).to(like)
        return xy, lam

    def context(self, metadata: dict, feats: Tensor, phi: Tensor, like: Tensor) -> Tensor:  # noqa: ARG002
        raise NotImplementedError

    # ---- the parent's profile with e appended ----

    def shape(self, feats: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        if self._ctx is None:
            raise RuntimeError(f"{type(self).__name__}.shape is called through profile")
        return super().shape(torch.cat([feats, self._ctx], -1))

    def profile(self, metadata: dict, mask: Tensor | None, z: Tensor, like: Tensor) -> Tensor:
        if "refl_ids" not in metadata:
            raise ValueError(f"{type(self).__name__} needs refl_ids in the metadata")
        feats, phi = geometry_features(metadata, self.beam_center, self.lambda_min, self.lambda_max)
        self._ctx = self.context(metadata, feats.to(like), phi.to(like), like).to(like)
        try:
            return super().profile(metadata, mask, z, like)
        finally:
            self._ctx = None


def _attend(attn: nn.MultiheadAttention, q: Tensor, kv: Tensor, null: Tensor, valid: Tensor) -> Tensor:
    """q (B, Q, D) over [null; kv] (B, 1 + K, D), padding where not valid -> (B, Q, D)."""
    B = kv.shape[0]
    kv = torch.cat([null.expand(B, 1, -1), kv], 1)
    pad = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=valid.device), ~valid], 1)
    out, _ = attn(q, kv, kv, key_padding_mask=pad, need_weights=False)
    return out


def _base_kwargs(loc: dict) -> dict:
    names = ("input_dim", "beam_center", "output_dim", "profile_shape", "lambda_min", "lambda_max",
             "n_components", "init_grid_scale", "max_shift", "base_floor", "geom_hidden", "pose_sd_u",
             "pose_sd_v", "pose_sd_psi_deg", "context_file", "context_dim", "n_neighbours", "token_dim")
    return {k: loc[k] for k in names}


class StreakPoseSetPoolProfile(StreakPoseContextProfile):
    """h = Set Transformer pooling by multihead attention (PMA) of `n_seeds` learned queries over
    the tokens of every strong spot on the reflection's image, plus a learned null token. A strong
    reflection's own token is among them (one of a few hundred); an image_num beyond the file's
    images gets e = 0."""

    def __init__(self, input_dim: int = 32, beam_center=None, output_dim: int = 625, profile_shape=None,
                 lambda_min: float | None = None, lambda_max: float | None = None, n_components: int = 3,
                 init_grid_scale: float = 1.0, max_shift: float = 2.0, base_floor: float = 1e-3,
                 geom_hidden: int = 32, pose_sd_u: float = 1.0, pose_sd_v: float = 1.0,
                 pose_sd_psi_deg: float = 3.0, context_file: str | None = None, context_dim: int = 16,
                 n_neighbours: int = 16, token_dim: int = 32, n_seeds: int = 2, n_heads: int = 4) -> None:
        super().__init__(**_base_kwargs(locals()))
        D = self.token_dim
        self.token = _mlp(N_MEAS + N_PATCH + N_GEOM_FEATURES, D, D)
        self.seeds = nn.Parameter(torch.randn(1, int(n_seeds), D) / math.sqrt(D))
        self.null = nn.Parameter(torch.zeros(1, 1, D))
        self.attn = nn.MultiheadAttention(D, int(n_heads), batch_first=True)
        self.out = nn.Linear(int(n_seeds) * D, self.context_dim)
        # strong spots of each image, padded: (n_images, P_max)
        img = self.s_image.cpu().numpy()
        n_img = int(img.max()) + 1 if img.size else 1
        per = [np.flatnonzero(img == i) for i in range(n_img)]
        P = max(1, max(len(p) for p in per))
        idx = np.full((n_img, P), -1, dtype=np.int64)
        for i, p in enumerate(per):
            idx[i, : len(p)] = p
        self._buf("img_idx", idx, torch.long)

    def context(self, metadata, feats, phi, like):  # noqa: ARG002 -- the image alone selects the context
        im = metadata["image_num"].reshape(-1).long().to(self.img_idx.device)
        if im.numel() and int(im.max()) >= self.img_idx.shape[0]:
            out_of_range = im >= self.img_idx.shape[0]
            im = torch.where(out_of_range, torch.zeros_like(im), im)
        else:
            out_of_range = torch.zeros_like(im, dtype=torch.bool)
        uniq, inv = torch.unique(im, return_inverse=True)
        j = self.img_idx[uniq]  # (U, P)
        tok = self.token(self.tokens_in(j))  # (U, P, D)
        pooled = _attend(self.attn, self.seeds.expand(len(uniq), -1, -1), tok, self.null, j >= 0)
        e = self.out(pooled.flatten(1))[inv]
        return torch.where(out_of_range[:, None], torch.zeros_like(e), e)


class StreakPoseAttentionProfile(StreakPoseContextProfile):
    """h = cross-attention: query from the reflection's geometry, keys and values from each of its
    k nearest strong spots (own inputs and relative position), plus a learned null token."""

    def __init__(self, input_dim: int = 32, beam_center=None, output_dim: int = 625, profile_shape=None,
                 lambda_min: float | None = None, lambda_max: float | None = None, n_components: int = 3,
                 init_grid_scale: float = 1.0, max_shift: float = 2.0, base_floor: float = 1e-3,
                 geom_hidden: int = 32, pose_sd_u: float = 1.0, pose_sd_v: float = 1.0,
                 pose_sd_psi_deg: float = 3.0, context_file: str | None = None, context_dim: int = 16,
                 n_neighbours: int = 16, token_dim: int = 32, n_heads: int = 4) -> None:
        super().__init__(**_base_kwargs(locals()))
        D = self.token_dim
        self.query = _mlp(N_GEOM_FEATURES, D, D)
        self.token = _mlp(N_MEAS + N_PATCH + N_GEOM_FEATURES + N_REL, D, D)
        self.null = nn.Parameter(torch.zeros(1, 1, D))
        self.attn = nn.MultiheadAttention(D, int(n_heads), batch_first=True)
        self.out = nn.Linear(D, self.context_dim)

    def context(self, metadata, feats, phi, like):
        r = self.rows(metadata)
        j = self.nbr[r]  # (B, K)
        xy, lam = self.target(metadata, like)
        kv = self.token(torch.cat([self.tokens_in(j), self.relpos(xy, lam, phi, j)], -1))
        out = _attend(self.attn, self.query(feats)[:, None], kv, self.null, j >= 0)
        return self.out(out[:, 0])


class StreakPoseGraphProfile(StreakPoseContextProfile):
    """h = two EdgeConv layers on the k-nearest-strong-spot graph of the image.

        h_j   = phi(inputs_j)
        h_j'  = h_j + max_l psi1([h_j, h_l - h_j, rel(l | j)])     over j's own `graph_k2` nearest strong spots
        m_ij  = psi2([g_i, h_j', rel(j | i)]),   g_i = gamma(geometry of i)
        e_i   = W [mean_j m_ij, max_j m_ij]                         over i's k nearest strong spots
    """

    def __init__(self, input_dim: int = 32, beam_center=None, output_dim: int = 625, profile_shape=None,
                 lambda_min: float | None = None, lambda_max: float | None = None, n_components: int = 3,
                 init_grid_scale: float = 1.0, max_shift: float = 2.0, base_floor: float = 1e-3,
                 geom_hidden: int = 32, pose_sd_u: float = 1.0, pose_sd_v: float = 1.0,
                 pose_sd_psi_deg: float = 3.0, context_file: str | None = None, context_dim: int = 16,
                 n_neighbours: int = 16, token_dim: int = 32, graph_k2: int = 8) -> None:
        super().__init__(**_base_kwargs(locals()))
        D = self.token_dim
        self.k2 = min(int(graph_k2), self.n_nbr)
        self.token = _mlp(N_MEAS + N_PATCH + N_GEOM_FEATURES, D, D)
        self.edge1 = _mlp(2 * D + N_REL, D, D)
        self.gamma = _mlp(N_GEOM_FEATURES, D, D)
        self.edge2 = _mlp(2 * D + N_REL, D, D)
        self.out = nn.Linear(2 * D, self.context_dim)

    @staticmethod
    def _masked_max(x: Tensor, valid: Tensor) -> Tensor:
        x = x.masked_fill(~valid[..., None], float("-inf")).amax(-2)
        return torch.where(torch.isfinite(x), x, torch.zeros_like(x))

    def context(self, metadata, feats, phi, like):
        r = self.rows(metadata)
        j = self.nbr[r]  # (B, K)
        vj = j >= 0
        jc = j.clamp_min(0)
        h = self.token(self.tokens_in(j))  # (B, K, D)
        # layer 1: each neighbour j over its own strong neighbours l
        nl = self.nbr[self.s_rows[jc]][..., : self.k2]  # (B, K, k2)
        vl = (nl >= 0) & vj[..., None]
        hl = self.token(self.tokens_in(nl))
        rel_l = self.relpos(self.s_xy[jc], self.s_lam[jc], self.s_phi[jc], nl)
        e1 = self.edge1(torch.cat([h[..., None, :].expand_as(hl), hl - h[..., None, :], rel_l], -1))
        h = h + self._masked_max(e1, vl)
        # layer 2: the reflection over its neighbours
        xy, lam = self.target(metadata, like)
        g = self.gamma(feats)[:, None].expand_as(h)
        m = self.edge2(torch.cat([g, h, self.relpos(xy, lam, phi, j)], -1))
        w = vj[..., None].to(m)
        mean = (m * w).sum(1) / w.sum(1).clamp_min(1.0)
        return self.out(torch.cat([mean, self._masked_max(m, vj)], -1))


class StreakPoseGPProfile(StreakPoseContextProfile):
    """h = Gaussian-process regression of the neighbours' five standardised moments to the reflection.

        k(x, x') = sf_q^2 exp(-|dxy|^2 / (2 l_q^2) - dlambda^2 / (2 lam_q^2))
        y_j = moment q of neighbour j,   noise variance sn_q^2 + tau_q^2 / snr_j
        mu_q  = m_q + k_*^T (K + N)^-1 (y - m_q),   var_q = sf_q^2 - k_*^T (K + N)^-1 k_*
        e = W [mu, log var]

    Missing neighbours get noise variance 1e6, which removes them from the regression. Initial
    length scales: 100 px and half the band in wavelength.
    """

    def __init__(self, input_dim: int = 32, beam_center=None, output_dim: int = 625, profile_shape=None,
                 lambda_min: float | None = None, lambda_max: float | None = None, n_components: int = 3,
                 init_grid_scale: float = 1.0, max_shift: float = 2.0, base_floor: float = 1e-3,
                 geom_hidden: int = 32, pose_sd_u: float = 1.0, pose_sd_v: float = 1.0,
                 pose_sd_psi_deg: float = 3.0, context_file: str | None = None, context_dim: int = 16,
                 n_neighbours: int = 16, token_dim: int = 32) -> None:
        super().__init__(**_base_kwargs(locals()))
        Q = N_MOMENTS
        self.log_l = nn.Parameter(torch.zeros(Q))  # in units of POS_SCALE px
        self.log_lam = nn.Parameter(torch.zeros(Q))  # in half-band units
        self.log_sf = nn.Parameter(torch.zeros(Q))
        self.log_sn = nn.Parameter(torch.full((Q,), math.log(0.5)))
        self.log_tau = nn.Parameter(torch.full((Q,), math.log(1.0)))
        self.m = nn.Parameter(torch.zeros(Q))
        self.out = nn.Linear(2 * Q, self.context_dim)

    def _k(self, rel: Tensor) -> Tensor:
        """Kernel from relative coordinates (..., 4) -> (..., Q)."""
        d2 = rel[..., 0:1] ** 2 + rel[..., 1:2] ** 2
        return torch.exp(2 * self.log_sf - 0.5 * d2 / torch.exp(2 * self.log_l)
                         - 0.5 * rel[..., 2:3] ** 2 / torch.exp(2 * self.log_lam))

    def context(self, metadata, feats, phi, like):  # noqa: ARG002 -- position, not the geometry features
        r = self.rows(metadata)
        j = self.nbr[r]  # (B, K)
        vj = j >= 0
        jc = j.clamp_min(0)
        xy, lam = self.target(metadata, like)
        ks = self._k(self.relpos(xy, lam, phi, j)).permute(0, 2, 1)  # (B, Q, K)
        # neighbour-neighbour kernel in the frame of neighbour a (only distances enter)
        rel = self.relpos(self.s_xy[jc], self.s_lam[jc], self.s_phi[jc], j[:, None, :].expand(-1, self.n_nbr, -1))
        Kmat = self._k(rel).permute(0, 3, 1, 2)  # (B, Q, K, K)
        noise = torch.exp(2 * self.log_sn)[None, :, None] + torch.exp(2 * self.log_tau)[None, :, None] / self.snr[jc][:, None]
        noise = torch.where(vj[:, None], noise, torch.full_like(noise, 1e6))
        sf2 = torch.exp(2 * self.log_sf)
        A = Kmat + torch.diag_embed(noise + 1e-4 * sf2[None, :, None])
        L = torch.linalg.cholesky(A)
        y = self.meas[jc][..., :N_MOMENTS].permute(0, 2, 1) - self.m[None, :, None]  # (B, Q, K)
        y = torch.where(vj[:, None], y, torch.zeros_like(y))
        alpha = torch.cholesky_solve(y[..., None], L)[..., 0]
        mu = self.m + (ks * alpha).sum(-1)
        v = torch.linalg.solve_triangular(L, ks[..., None], upper=False)[..., 0]
        var = (sf2 - (v * v).sum(-1)).clamp_min(1e-6)
        return self.out(torch.cat([mu, torch.log(var)], -1))
