"""A linear, calibrated merge for the models that merge internally: the merged rb export.

`svae_merging` writes its conjugate posterior of I_h. That posterior is built from the
counts the responsibility gate assigns to signal, Sum r c, which is not linear in the
true intensity (on the mos005 sim the merged I runs from 0.14 of a least-squares fit to
I_true for the weakest half to 0.73 for the brightest 1%), and its variance counts
only those photons, not the background under them or the scale's own error (the
spread of z = (I - k I_true) / sigma is 54 to 140). This keeps the model's profile,
background and scale and replaces the readout:

Per observation i of reflection h, with the model's rate s_i I_h p + b_i on the valid
pixels and pixel weights w = m / (s_i x_h p + b_i) taken from the MERGED value x_h and
the model's background, (J_i, b_i) are fitted jointly by weighted least squares,

    [F_II F_Ib; F_Ib F_bb] [J; b] = [Sum w p c; Sum w c],
    F_II = Sum w p^2, F_Ib = Sum w p, F_bb = Sum w,

so J_i estimates s_i I_h and its variance is exactly V_i = [F^-1]_II = 1 / (F_II -
F_Ib^2 / F_bb). Fitting J with b held at the model's background and charging the
Schur variance would pair an estimator with another estimator's variance, and the
model's b comes from the gate, which for a weak spot leaves signal photons in it. With weights from x_h the fit is linear in the counts and its weights do not depend on
the observation's own noise. Weights from each observation's own fit, as the
per-observation rb export uses, would in principle let a downward fluctuation lower
its variance and gain weight; on simulated shoeboxes that bias was not measurable
(+0.09 photons on reflections with sigma 8), because that fit floors its own estimate
at zero in the weights and the variance there is dominated by the background, so the
choice rests on the principle rather than on a measured necessity.

Each observation then gives y_i = J_i / s_i with variance

    v_i = V_i / s_i^2 + Vp_i / s_i^2 + eta^2 x_h^2

where Vp_i is the spread of J_i over profile-posterior samples and eta is the relative
per-observation scale error, estimated per resolution shell by the method of moments
so that the scatter of symmetry mates has chi^2 / (n - 1) = 1 (AIMLESS's SDadd). The
merge is the generalised least squares estimate

    x_h = Sum y_i / v_i / Sum 1 / v_i,     sigma_h^2 = 1 / Sum 1 / v_i,

which for a known background and fixed weights is the weighted least squares fit of I_h
to all of h's pixels at once, since each J_i is that observation's sufficient
statistic. x_h, eta and the weights are iterated from the model's own E[I_h].
Negative x_h are kept; amplitudes come from French-Wilson.

With `student_t_dof` = nu (default off), each y_i is instead Student-t about x_h with
scale v_i, fitted by iteratively reweighted least squares as careless's
`--studentt-likelihood-dof` is: u_i = (nu + 1) / (nu + r_i^2) multiplies observation
i's precision, x_h = Sum u y / v / Sum u / v and sigma_h^2 = 1 / Sum u / v. The
residual is leave-one-out, r_i^2 = (y_i - x_{h,-i})^2 / (v_i + 1 / Sum_{j != i} u_j / v_j),
so an observation does not vouch for itself and a reflection seen once keeps u = 1.
eta is then estimated from Sum u (y - x_h)^2 / v = Sum (n_h - 1), the Student-t scale
equation, with the previous pass's u, so the outliers that are down-weighted do not
also inflate every mate's variance.

With `min_scale_frac` = f (default off), observations whose scale s_i is below f times the
median scale are left out of the merge altogether, before the first pass. A scale model
that can resolve a shadowed strip of the detector (on hewl_1118, the beamstop arm) sets
s_i near 0 there; y_i = J_i / s_i is then J_i's noise divided by almost nothing, and one
such observation alone in its reflection exports as that reflection's value.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

logger = logging.getLogger(__name__)
EPS = 1e-6
# metadata columns collect_observations keeps, when present, to identify each observation
ID_KEYS = ("refl_ids", "image_num", "H", "K", "L", "wavelength", "scale_group", "true_group_scale")


def fit_observations(
    counts: Tensor,
    mask: Tensor,
    profile: Tensor,
    background: Tensor,
    scale: Tensor,
    x_obs: Tensor,
    profile_samples: Tensor | None = None,
) -> dict[str, Tensor]:
    """Profile fit of each observation at weights from the merged intensity.

    Args:
        counts, mask, profile: (B, P); `profile` is the model's mean profile.
        background: (B,) per-pixel background.
        scale: (B,) the model's scale s_i.
        x_obs: (B,) the current merged intensity of each observation's reflection.
        profile_samples: optional (S, B, P) profile-posterior samples; their fits at
            the same weights give the profile term Vp.

    Returns:
        `y` (B,) = J / s, `v_stat` (B,) = (V + Vp) / s^2, and `J`, `V`, `Vp`.
    """
    m = mask.to(counts.dtype)
    c = counts.clamp_min(0.0) * m
    p = profile * m
    b = background.reshape(-1, 1)
    J_rate = (scale * x_obs.clamp_min(0.0)).reshape(-1, 1)
    w = m / (J_rate * p + b).clamp_min(EPS)

    def joint(pp):
        f_ii = (w * pp * pp).sum(-1)
        f_ib = (w * pp).sum(-1)
        f_bb = w.sum(-1)
        det = (f_ii * f_bb - f_ib * f_ib).clamp_min(EPS)
        r_p = (w * pp * c).sum(-1)
        r_1 = (w * c).sum(-1)
        return (f_bb * r_p - f_ib * r_1) / det, f_bb / det

    J, V = joint(p)
    Vp = torch.zeros_like(V)
    if profile_samples is not None and profile_samples.shape[0] > 1:
        Js, _ = joint(profile_samples * m.unsqueeze(0))
        Vp = Js.var(0, unbiased=True)
    s = scale.clamp_min(EPS)
    return {"y": J / s, "v_stat": (V + Vp) / s.pow(2), "J": J, "V": V, "Vp": Vp}


def _gls(y: np.ndarray, v: np.ndarray, g: np.ndarray, n_groups: int) -> tuple[np.ndarray, np.ndarray]:
    wsum = np.bincount(g, 1.0 / v, minlength=n_groups)
    x = np.bincount(g, y / v, minlength=n_groups) / np.maximum(wsum, 1e-300)
    return x, wsum


def estimate_eta(y, v_stat, g, n_groups, shell, n_shells, iters: int = 50,
                 u: np.ndarray | None = None) -> np.ndarray:
    """eta per shell such that the mates' chi^2 equals its degrees of freedom.

    For each shell, over reflections with more than one observation, find eta^2 >= 0
    with Sum_h Sum_i (y_i - x_h)^2 / v_i = Sum_h (n_h - 1), v_i = v_stat_i + eta^2 x_h^2
    and x_h the GLS mean under those v. The sum falls as eta^2 rises, so bisection
    finds the root; where the statistical variance alone already gives chi^2 below
    its degrees of freedom, eta is 0. With `u` (Student-t weights), v_i is divided by
    u_i throughout, which makes the condition the Student-t scale equation.
    """
    n_h = np.bincount(g, minlength=n_groups)
    u = np.ones_like(y) if u is None else u
    eta = np.zeros(n_shells)
    for k in range(n_shells):
        sel = (shell == k) & (n_h[g] > 1)
        if sel.sum() < 10:
            continue
        ys, vs, gs, us = y[sel], v_stat[sel], g[sel], u[sel]
        _, gi = np.unique(gs, return_inverse=True)
        ng = gi.max() + 1
        dof = np.bincount(gi, minlength=ng).sum() - ng

        def chi2(e2, ys=ys, vs=vs, us=us, gi=gi, ng=ng):
            x, _ = _gls(ys, vs / us, gi, ng)
            for _ in range(3):  # x and v depend on each other
                v = (vs + e2 * np.maximum(x[gi], 0.0) ** 2) / us
                x, _ = _gls(ys, v, gi, ng)
            return float(np.sum((ys - x[gi]) ** 2 / v))

        if chi2(0.0) <= dof:
            continue
        lo, hi = 0.0, 1.0
        while chi2(hi) > dof and hi < 1e4:
            hi *= 4.0
        for _ in range(iters):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if chi2(mid) > dof else (lo, mid)
        eta[k] = np.sqrt(0.5 * (lo + hi))
    return eta


def student_t_weights(y: np.ndarray, v: np.ndarray, g: np.ndarray, n_groups: int, dof: float,
                      iters: int = 20, tol: float = 1e-6) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """IRLS for a Student-t merge: weights u, merged x and Sum u / v per group.

    u_i = (dof + 1) / (dof + r_i^2) with the leave-one-out residual
    r_i^2 = (y_i - x_{h,-i})^2 / (v_i + 1 / W_{h,-i}), W_{h,-i} = Sum_{j != i} u_j / v_j;
    an observation alone in its group keeps u = 1.
    """
    u = np.ones_like(y)
    for _ in range(iters):
        w = u / v
        W = np.bincount(g, w, minlength=n_groups)
        S = np.bincount(g, w * y, minlength=n_groups)
        W_loo = W[g] - w
        alone = W_loo <= 1e-300 * np.maximum(W[g], 1e-300)
        x_loo = (S[g] - w * y) / np.where(alone, 1.0, W_loo)
        r2 = (y - x_loo) ** 2 / (v + 1.0 / np.where(alone, 1.0, W_loo))
        u_new = np.where(alone, 1.0, (dof + 1.0) / (dof + r2))
        done = np.max(np.abs(u_new - u)) < tol
        u = u_new
        if done:
            break
    x, wsum = _gls(y, v / u, g, n_groups)
    return u, x, wsum


@dataclass
class MergedRB:
    I: np.ndarray        # (n_hkl,) merged intensity
    sigI: np.ndarray     # (n_hkl,)
    n_obs: np.ndarray    # (n_hkl,) observations merged
    eta: np.ndarray      # (n_shells,) relative scale error per shell
    shell_edges: np.ndarray  # (n_shells + 1,) in 1/d^2
    obs_table: dict[str, np.ndarray] | None = None  # per observation, with return_obs
    student_t_dof: float | None = None
    min_scale_frac: float | None = None
    lorentz_d2: bool = False


def merge(
    obs: dict[str, Tensor],
    n_hkl: int,
    x_init: np.ndarray,
    n_iter: int = 3,
    n_shells: int = 10,
    estimate_scale_error: bool = True,
    device: str = "cpu",
    chunk: int = 65536,
    return_obs: bool = False,
    student_t_dof: float | None = None,
    min_scale_frac: float | None = None,
    lorentz_d2: bool = False,
    harmonic_split: str = "backfit",
) -> MergedRB:
    """Iterate weights, eta and the GLS merge from the model's own E[I_h].

    `obs` holds per-observation tensors: counts, mask, profile (N, P) and background,
    scale, d, asu_id (N,), and optionally `Vp` (N,), the profile term in J units,
    taken once by `collect_observations`.

    With `return_obs`, `obs_table` holds the last pass's per-observation y = J / s,
    J, v_stat, v, the scale and the merged value x_h, beside any identifier columns
    `collect_observations` kept (refl_ids, image_num, H, K, L, wavelength), and with
    `student_t_dof` the Student-t weight u of each observation.

    `student_t_dof` (default None: the Gaussian GLS merge) merges each reflection's
    observations as Student-t with that many degrees of freedom (module docstring).

    `min_scale_frac` (default None: every observation) leaves out observations with
    scale below that fraction of the median scale; `n_obs` and `obs_table` then count
    and list only the observations kept.

    With `order_asu`, `order_scale` and `order_d` in `obs` ((N, 1+K), column 0 the indexed
    order, -1 where there is none; `svae_merging_lorentz_d2_harmonic` supplies them), a spot is
    the sum of the orders of its ray: J_i estimates sum_k s_ik x_{h_k}. The fit's pixel weights
    use that summed rate, and each order k gives its own measurement

        y_ik = (J_i - sum_{j != k} s_ij x_{h_j}) / s_ik,    v_ik = V_i / s_ik^2 + eta^2 x_{h_k}^2,

    the other orders taken at the current merged values, which the passes iterate (back-fitting
    to the joint least-squares solution). Without those keys nothing changes.

    `harmonic_split` (default "backfit", the measurement above) chooses how a spot's J_i is
    shared among its orders. "em" splits it as the model's Multinomial does, at the current
    merged values: w_ik = s_ik x_{h_k} / sum_j s_ij x_{h_j},

        y_ik = w_ik J_i / s_ik,    v_ik = w_ik^2 V_i / s_ik^2 + eta^2 x_{h_k}^2,

    and the passes iterate that EM step. The back-fit is a Jacobi iteration, which grows without
    bound when orders are only ever seen together (on hewl_1118, I(14,14,0) = -615,397 +- 916,806
    after 3 passes); the split never subtracts, so y_ik keeps J_i's sign, and an order never seen
    alone keeps the split at the start values (the model's E[I_h]).

    `lorentz_d2` (default False) merges J / (s d^2) in place of J / s: the scale times the
    d^2 of the Laue Lorentz factor lambda^4 / (2 sin^2 theta) = 2 lambda^2 d^2, divided by its
    mean over the observations kept. That factor is constant within a reflection, so the
    likelihood cannot tell it from I_h, and on hewl_1118 (`_enc`, poly_66452301) the merged I
    carried it: over 1.8-3.4 A, I / |F_calc|^2 went as d^1.99. Merging J / (s d^2) from that
    run's observation table gave R-free 0.1649 against 0.1776 and a mean anomalous peak of 9.62
    against 7.35. `x_init` is divided by the same factor at each reflection's mean d. Applied
    after `min_scale_frac`, which still compares the model's own scale.
    """
    if student_t_dof is not None and not student_t_dof > 0:
        raise ValueError("student_t_dof must be positive")
    if min_scale_frac is not None:
        if not min_scale_frac > 0:
            raise ValueError("min_scale_frac must be positive")
        s_all = obs["scale"]
        keep = s_all >= min_scale_frac * s_all.double().median().to(s_all.dtype)
        n_all = s_all.shape[0]
        obs = {k: (v[keep] if isinstance(v, Tensor) and v.shape[:1] == (n_all,) else v) for k, v in obs.items()}
        logger.info("merged rb: scale below %g x median, %d of %d observations left out",
                    min_scale_frac, int((~keep).sum()), n_all)
    if n_iter < 1:
        raise ValueError("n_iter must be at least 1")
    g = obs["asu_id"].cpu().numpy().astype(np.int64)
    harmonic = "order_asu" in obs
    if harmonic_split not in ("backfit", "em"):
        raise ValueError(f"harmonic_split must be backfit or em, not {harmonic_split!r}")
    if harmonic:
        if lorentz_d2 or return_obs:
            raise ValueError("the harmonic merge does not implement lorentz_d2 or return_obs")
        o_asu = obs["order_asu"].cpu().numpy().astype(np.int64)
        o_s = obs["order_scale"].cpu().double().numpy()
        pr, pc = np.nonzero(o_asu >= 0)
        pair_g, pair_s = o_asu[pr, pc], o_s[pr, pc]
        pair_d = obs["order_d"].cpu().double().numpy()[pr, pc]
        logger.info("merged rb: harmonic orders, %d observations give %d (observation, order) pairs",
                    len(g), len(pr))
    if lorentz_d2:
        d2 = obs["d"].double().pow(2)
        f = d2 / d2.mean()
        obs = dict(obs, scale=(obs["scale"].double() * f).to(obs["scale"].dtype))
        n_g = np.bincount(g, minlength=n_hkl)
        f_h = np.bincount(g, weights=f.cpu().numpy(), minlength=n_hkl) / np.maximum(n_g, 1)
        x_init = np.where(n_g > 0, np.asarray(x_init, dtype=np.float64) / np.where(n_g > 0, f_h, 1.0),
                          np.asarray(x_init, dtype=np.float64))
    inv_d2 = 1.0 / np.square(obs["d"].cpu().numpy().astype(np.float64))
    edges = np.quantile(inv_d2, np.linspace(0, 1, n_shells + 1))
    shell = np.clip(np.searchsorted(edges, inv_d2, side="right") - 1, 0, n_shells - 1)
    if harmonic:
        shell = np.clip(np.searchsorted(edges, 1.0 / np.square(pair_d), side="right") - 1, 0, n_shells - 1)
        g_obs, g = g, pair_g
    x = np.asarray(x_init, dtype=np.float64).copy()
    Vp = obs.get("Vp")
    eta = np.zeros(n_shells)
    u = np.ones(len(g))
    n_rows = len(g_obs) if harmonic else len(g)
    if harmonic:
        u = np.ones(len(g))
    for it in range(n_iter):
        if harmonic:
            # each observation's predicted total over its orders, in units of its own scale
            pred_pair = pair_s * np.maximum(x[pair_g], 0.0)
            pred = np.bincount(pr, weights=pred_pair, minlength=n_rows)
            s0 = obs["scale"].cpu().double().numpy()
            x_eff = pred / np.maximum(s0, EPS)
        ys, vs = [], []
        for a in range(0, n_rows, chunk):
            sl = slice(a, a + chunk)
            x_fit = x[g[sl]] if not harmonic else x_eff[sl]
            r = fit_observations(
                obs["counts"][sl].to(device), obs["mask"][sl].to(device), obs["profile"][sl].to(device),
                obs["background"][sl].to(device), obs["scale"][sl].to(device),
                torch.as_tensor(x_fit, dtype=torch.float32, device=device),
            )
            vstat = r["v_stat"]
            if Vp is not None:
                vstat = vstat + Vp[sl].to(device) / obs["scale"][sl].to(device).clamp_min(EPS).pow(2)
            ys.append(r["y"].double().cpu().numpy())
            vs.append(vstat.double().cpu().numpy())
        y, v_stat = np.concatenate(ys), np.concatenate(vs)
        if harmonic:
            # J and its variance in counts, then one measurement per (observation, order)
            j_obs, vj_obs = y * s0, v_stat * s0 ** 2
            ps = np.maximum(pair_s, EPS)
            if harmonic_split == "em":
                tot = pred[pr]
                # a spot whose orders are all at x <= 0 gives its counts to the indexed order
                w = np.where(tot > EPS, pred_pair / np.maximum(tot, EPS), (pc == 0).astype(np.float64))
                y = w * j_obs[pr] / ps
                v_stat = w ** 2 * vj_obs[pr] / ps ** 2
            else:
                y = (j_obs[pr] - (pred[pr] - pred_pair)) / ps
                v_stat = vj_obs[pr] / ps ** 2
        if estimate_scale_error:
            eta = estimate_eta(y, v_stat, g, n_hkl, shell, n_shells,
                               u=u if student_t_dof is not None else None)
        v = v_stat + (eta[shell] ** 2) * np.maximum(x[g], 0.0) ** 2
        if student_t_dof is None:
            x_new, wsum = _gls(y, v, g, n_hkl)
        else:
            u, x_new, wsum = student_t_weights(y, v, g, n_hkl, student_t_dof)
        seen = wsum > 0
        x[seen] = x_new[seen]
        logger.info("merged rb pass %d: eta per shell %s", it + 1, np.round(eta, 3).tolist())
        if student_t_dof is not None:
            logger.info("merged rb pass %d: Student-t (dof %g) u < 0.5 for %d of %d observations", it + 1,
                        student_t_dof, int((u < 0.5).sum()), len(u))
    n_obs = np.bincount(g, minlength=n_hkl)
    sig = np.where(wsum > 0, 1.0 / np.sqrt(np.maximum(wsum, 1e-300)), 0.0)
    table = None
    if return_obs:
        s_obs = obs["scale"].double().cpu().numpy()
        table = {k: obs[k].cpu().numpy() for k in ID_KEYS if k in obs}
        table.update(asu_id=g, d=obs["d"].cpu().numpy(), scale=s_obs, y=y, J=y * s_obs,
                     v_stat=v_stat, v=v, x_h=x[g], shell=shell)
        if student_t_dof is not None:
            table["u"] = u
    return MergedRB(I=x, sigI=sig, n_obs=n_obs, eta=eta, shell_edges=edges, obs_table=table,
                    student_t_dof=student_t_dof, min_scale_frac=min_scale_frac, lorentz_d2=lorentz_d2)


@torch.no_grad()
def collect_observations(integrator, loader, device) -> tuple[dict[str, Tensor], np.ndarray]:
    """Per-observation counts, mask, mean profile, background, scale, d, asu_id and Vp.

    Runs the trained model over `loader` in eval mode. Vp, the profile term, is taken
    at the model's own E[I_h] weights (`integrator.get_merged_qi()` after
    `finalize_merge`), once, because the profile samples are not kept.
    """
    integrator.eval()
    qi = integrator.get_merged_qi()
    x_model = (qi.concentration / qi.rate.clamp_min(1e-12)).detach().cpu().double().numpy()
    keep = {k: [] for k in ("counts", "mask", "profile", "background", "scale", "d", "asu_id", "Vp")}
    for batch in loader:
        counts, shoebox, mask, metadata = batch
        counts, shoebox, mask = counts.to(device), shoebox.to(device), mask.to(device)
        metadata = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in metadata.items()}
        out = integrator(counts, shoebox, mask, metadata)
        b = counts.shape[0]
        profile_mean, _, zp = integrator._profile_terms(out["qp"], b, device)
        bg = out["qbg"].mean.reshape(-1)
        scale = out["scale"].reshape(-1)
        asu = metadata["asu_id"].long().reshape(-1)
        m = mask.reshape(b, -1)
        c = counts.reshape(b, -1)
        p = profile_mean.reshape(b, -1)
        samples = zp.permute(1, 0, 2) if zp is not None and zp.dim() == 3 else None
        x_obs = torch.as_tensor(x_model[asu.cpu().numpy()], dtype=torch.float32, device=device)
        if "order_asu" in out:
            # a harmonic sum: weight the fit by the summed rate over the spot's orders
            oa = out["order_asu"]
            xo = torch.as_tensor(x_model, dtype=torch.float32, device=device)[oa.clamp(min=0)]
            x_obs = (out["order_scale"] * xo.clamp(min=0) * (oa >= 0)).sum(1) / scale.clamp_min(EPS)
            for k in ("order_asu", "order_scale", "order_d"):
                keep.setdefault(k, []).append(out[k].detach().cpu() if k == "order_asu" else out[k].detach().float().cpu())
        r = fit_observations(c, m, p, bg, scale, x_obs, profile_samples=samples)
        for k, v in (("counts", c), ("mask", m), ("profile", p), ("background", bg), ("scale", scale),
                     ("d", metadata["d"].reshape(-1)), ("asu_id", asu), ("Vp", r["Vp"])):
            keep[k].append(v.detach().float().cpu() if k != "asu_id" else v.detach().cpu())
        for k in ID_KEYS:
            if k in metadata and torch.is_tensor(metadata[k]):
                keep.setdefault(k, []).append(metadata[k].reshape(-1).detach().float().cpu())
    obs = {k: torch.cat(v) for k, v in keep.items()}
    return obs, x_model


def french_wilson(hkl: np.ndarray, I: np.ndarray, sigI: np.ndarray, cell, spacegroup):
    """F, SigF (and FW-I, FW-SigI) by French-Wilson, each row its own reflection."""
    import reciprocalspaceship as rs

    ds = rs.DataSet({"H": hkl[:, 0], "K": hkl[:, 1], "L": hkl[:, 2],
                     "I": I.astype(np.float64), "SIGI": sigI.astype(np.float64)},
                    cell=cell, spacegroup=spacegroup).set_index(["H", "K", "L"])
    ds["I"] = ds["I"].astype("Intensity")
    ds["SIGI"] = ds["SIGI"].astype("Stddev")
    out = rs.algorithms.scale_merged_intensities(
        ds, "I", "SIGI", output_columns=("FW-I", "FW-SIGI", "FW-F", "FW-SIGF"), dropna=False)
    return out["FW-F"].to_numpy(np.float64), out["FW-SIGF"].to_numpy(np.float64)
