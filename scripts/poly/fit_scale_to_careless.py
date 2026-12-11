"""Fit the Laue MLP scale to careless's per-observation Scale by least squares, to test whether it can represent it.

careless config4's Scale_i, merged with our J and our rb merge, gives R-free 0.1709 and a 13-site mean peak of
9.38 on hewl_1118, against 0.1773 and 7.06 for our own trained scale. This script asks whether the scale network
(the run's own `scale_fn` class, rebuilt from its `config_log.yaml`, optionally with another width or depth) can
represent careless's scale at all, separately from whether our training finds it.

The target is t_i = log Scale_i on the observations `anomalous_eda.py obs --write-matched` matched one-to-one.
Any factor common to all observations of a reflection is absorbed by its merged intensity, so the loss is the
within-reflection residual

    r_i = (f(x_i) - t_i) - mean_{j in h(i)} (f(x_j) - t_j),     h = asu_id (Friedel-separate),

minimised over the scale network's parameters by full-batch Adam. A random 10% of reflections is held out; the
per-image offsets those reflections share with training reflections are fitted on the training ones. Reported
for each variant, on training and held-out reflections:

    rms_within     sqrt(mean r_i^2)
    frac_explained 1 - mean r_i^2 / mean (t_i - mean_h t)^2

and, with --ckpt, the same two for the run's own trained scale, unfitted (variant `trained`).

A factor common to BOTH Friedel mates is absorbed harmlessly, but one that differs between I(+h) and I(-h) is
read by the merge as anomalous signal, and the asu_id loss above leaves it free. `--group nonanom` takes the
nuisance per Friedel pair instead (nonanom_id), so the Friedel-mate difference of the error is fitted, and the
hold-out unit becomes the pair. `--weight merge` weights each observation as the rb merge does,
w_i = 1 / (v_stat_i + (0.1 max(y_i, 0))^2), in the group means and in the loss. Both need the matched table's
nonanom_id, sign, centric, v_stat and y columns; the defaults (asu, none) are the fit described above.

When those columns are present, every row also carries

    rms_friedel        sqrt(mean_pairs (ebar_+ - ebar_-)^2),   ebar = w-weighted mean of e_i = f_i - t_i per asu_id,

over acentric pairs with both mates in the split, and the same in four equal-count resolution shells
(rms_friedel_s0 lowest resolution ... s3), i.e. the spurious dI/I a scale puts into a merge relative to careless's.
The table's own scale (our trained run's, as exported) is scored as variant `rb_scale`, and --score-scale
label=csv scores any other per-observation scale (refl_ids, scale_fit) without fitting.

`--decompose CSV` fits nothing. It takes a fitted scale (refl_ids, scale_fit) and the residual of careless's
scale about it, rho_i = log Scale_i - log scale_fit_i, centred on each Friedel pair (nonanom_id), and writes
(quantity, value) rows to --out:

  - rms rho;
  - for groupings of the metadata (image; image x detector 4 x 4 and 8 x 8; image x wavelength 4 and 8 bins;
    detector 32 x 32; wavelength 200 bins; image x d 4 bins), the cross-validated fraction of rho they explain:
    group means from one half of the Friedel pairs, 1 - sum (rho - mean_g)^2 / sum rho^2 on the other half, with
    the number of groups beside it;
  - with --fine, the same at finer resolution (detector 128 x 128 and 256 x 256, image x detector 16 x 16,
    wavelength and d 2000 bins, image x wavelength 32, image x wavelength 4 x detector 4 x 4); the Friedel-separate
    reflection (asu_id), with the halves split by observation rather than by pair, which is the only grouping that
    can see a factor differing between I(+h) and I(-h) and constant over each mate's observations; and a
    32-nearest-neighbour regression of rho on standardized (image, x, y, wavelength, d), cross-validated by pair,
    with each input dropped in turn. Group means are shrunk towards 0 by the empirical-Bayes factor
    n_g / (n_g + var_within / var_between), so sparse groupings are not penalised for their noise;
  - with --crowding, how rho and the intensity residuals depend on how crowded the spot is: for every matched
    observation the distance to the nearest other spot on the same image and the number of spots within 10 and
    20 px, both counted over ALL rows of the reference file (matched or not); per bin of the nearest-spot distance
    (10 equal-count bins) the mean and rms of rho and the rms of u and u_c on bright observations, and the
    cross-validated fraction of rho explained by those bins and by the 20 px count; and, to locate the spots
    with the largest rho, per decile of detector radius (from the beam centre in the run's config), of
    wavelength and of spots per image, the rms of rho, the fraction of the decile in the most isolated tenth,
    and rms u - rms u_c on bright observations (the scatter careless's scale removes);
  - with --long-lambda, whether rho behaves as a per-image wavelength error, which moves the scale by
    g'(lambda) delta_lambda where g = log G is steep. g is the median of log Scale in 200 wavelength bins,
    smoothed over 5 bins, and g' its gradient. Two per-group models are fitted on one half of the Friedel pairs and
    scored (cross-validated fraction of rho explained) on the other: an offset rho_i = c_g, and a wavelength
    shift rho_i = g'(lambda_i) delta_g, delta_g = sum g' rho / sum g'^2, both shrunk by the empirical-Bayes
    factor as the groupings above. Groups are the image and image x
    detector 4 x 4, each on all observations and on the longest-wavelength tenth; the median |g'| per wavelength
    decile is listed beside them;
  - CC and slope of rho against the observation's intensity residual about the fitted scale,
    u_i = log(J_i / (scale_fit_i Ihat_{h,-i})), Ihat_{h,-i} the leave-one-out weighted mean of J / scale_fit over
    the other observations of its asu_id, on observations with y / sqrt(v_stat) > 5. This CC is positive both
    when careless's scale is closer to the true scale than the fit is and when it absorbs per-observation
    intensity noise, since u contains the fit's scale error either way;
  - so also CC and slope of rho against u_c, the same residual about careless's own scale,
    u_c,i = log(J_i / (Scale_i Ihat^c_{h,-i})). If log Scale_i = log s_i (careless right), u_c is the
    observation's noise alone and CC(rho, u_c) = 0; if log Scale_i = log s_i + a n_i (careless absorbs a
    fraction a of the noise n_i), u_c = (1 - a) n_i and the CC is positive. If careless's scale carries error of
    its own that the data do not, that error enters rho and u_c with opposite signs and the CC is negative.

For the FIRST fitted variant, --write-scale writes its scale on every matched observation (refl_ids, scale_fit),
which `anomalous_eda.py obs --extra-scale` merges our J with, and --save-state writes its state as a checkpoint
whose keys are `scale_fn.*`, which `init_from_checkpoint` loads into a run of the same config before training.

`--target J` fits the scale to our J instead of to careless's Scale, with careless's objective and none of the
pixel likelihood: per step, with sigma_i^2 = v_stat_i scale_i^2 (the variance of J_i; plus (0.1 J_i)^2 with
--weight merge) and the Friedel-separate merged intensity profiled out by weighted least squares,

    I_h = sum_{i in h} s_i J_i / sigma_i^2 / sum_{i in h} s_i^2 / sigma_i^2      (held fixed in the gradient),
    loss = mean_i (nu + 1) / 2 log(1 + z_i^2 / nu) + gamma mean_b (mean_{i in b} log s_i)^2,   b = d bin,
    z_i = (J_i - s_i I_h) / sigma_i,   nu = --studentt-dof (64),   gamma = --gauge-weight (0.01),

with s_i divided by its geometric mean inside the likelihood. Any factor constant over a reflection -- the overall
level, any function of d -- cancels against I_h and leaves the likelihood unchanged; careless pins it with its
Wilson prior. Without the second term the network drifts along it to the log-scale clamp of +-15 (hewl_1118,
2026-12-10: R-free 0.20-0.46). The network can only reach that null space through d, so `--gauge d` (default)
holds the mean log s in each of 100 equal-count d bins near 0. `--gauge reflection` holds each reflection's mean
log s near 0 instead; that also removes the part of s common to a reflection's observations through their
wavelengths, which is not a gauge, and gave R-free 0.2200 with --weight merge.

`--ih wilson` replaces the least-squares I_h with careless's prior: each Friedel mate gets the acentric Wilson
prior p(I) = exp(-I / Sigma_b) / Sigma_b, Sigma_b fixed at the mean least-squares I_h over the reflections of d bin b
under the initial (flat) scale, which is careless's Sigma = 1 in the gauge where s carries no d falloff. With the
Gaussian approximation to the likelihood the posterior is a normal truncated at 0,

    mu_h = (sum_i s_i J_i / sigma_i^2 - 1 / Sigma_b) v_h,   v_h = 1 / sum_i s_i^2 / sigma_i^2,

and the scale is fitted to E[z_i^2] = ((J_i - s_i E[I_h])^2 + s_i^2 Var[I_h]) / sigma_i^2 inside the Student-t,
so the uncertainty of a weak reflection reaches the scale the way careless's variational q(F) carries it.
Centric reflections get the same exponential prior here, not careless's centric Wilson. `--wilson-sigma
learned_bins` / `learned_gb` learn Sigma alongside the scale, per d bin or as G exp(-2 B s^2) (the pixel model's
form), by the Wilson cross entropy with E[I_h] detached; `fixed_gb` holds Sigma at the least-squares
G exp(-2 B s^2) through the initial per-bin values. `--ih wilson_novar` keeps
the posterior mean and drops the s_i^2 Var[I_h] term, which separates the prior's shift of I_h from the variance.

The fitted scale is still scored against careless's log Scale in the output table.

Usage (cluster, integrator-cuda-dev, one GPU):

    python scripts/poly/fit_scale_to_careless.py --run <run_dir> --matched matched.csv \\
        [--ckpt <run_dir>/files/checkpoints/epoch=0059.ckpt] [--variants run 64x5 32x10] --out fit.csv \\
        [--write-scale scale_fit.csv] [--save-state scale_fit.ckpt] [--group nonanom] [--weight merge] \\
        [--pe-frequencies 8] [--score-scale asu_fit=scale_fit.csv]
"""

import argparse
import copy
import math
from pathlib import Path

import numpy as np
import polars as pl
import torch
import yaml

from integrator.utils.factory_utils import construct_integrator


def build_scale(cfg: dict, hidden: int | None, layers: int | None, pe_frequencies: int | None = None):
    cfg = copy.deepcopy(cfg)
    a = cfg["integrator"]["args"]
    if pe_frequencies is not None:
        a["scale_laue_pe_frequencies"] = pe_frequencies
    if hidden is not None:
        a["scale_mlp_hidden"] = hidden
    if layers is not None:
        a["scale_mlp_layers"] = layers
    return construct_integrator(cfg).scale_fn


def group_mean(v: torch.Tensor, g: torch.Tensor, n_g: int, w: torch.Tensor | None = None) -> torch.Tensor:
    """Per-group (w-weighted) mean of v, shape (n_g,); nan for an empty group."""
    w = torch.ones_like(v) if w is None else w
    s = torch.zeros(n_g, device=v.device, dtype=v.dtype).index_add_(0, g, w * v)
    c = torch.zeros(n_g, device=v.device, dtype=v.dtype).index_add_(0, g, w)
    return s / c


def within(v: torch.Tensor, g: torch.Tensor, n_g: int, w: torch.Tensor | None = None) -> torch.Tensor:
    """v minus its (w-weighted) mean over each group g."""
    return v - group_mean(v, g, n_g, w)[g]


class Friedel:
    """Acentric Friedel pairs of the matched table, for rms_friedel."""

    def __init__(self, m: pl.DataFrame, w: torch.Tensor, dev):
        acen = ~m["centric"].to_numpy().astype(bool)
        _, a_np = np.unique(m["asu_id"].to_numpy(), return_inverse=True)
        self.a = torch.as_tensor(a_np, dtype=torch.long, device=dev)
        self.n_a = int(self.a.max()) + 1
        self.w = w
        self.acen = torch.as_tensor(acen, device=dev)
        # per asu_id: its pair, its sign, its d
        first = np.unique(a_np, return_index=True)[1]
        self.pair = m["nonanom_id"].to_numpy()[first]
        self.sign = m["sign"].to_numpy()[first]
        self.d = m["d"].to_numpy()[first]
        self.a_acen = acen[first]

    def rms(self, e: torch.Tensor, mask: torch.Tensor) -> dict:
        mk = mask & self.acen
        ebar = group_mean(e[mk], self.a[mk], self.n_a, self.w[mk]).cpu().numpy()
        df = pl.DataFrame({"pair": self.pair, "sign": self.sign, "d": self.d, "e": ebar}).filter(
            pl.Series(self.a_acen) & pl.col("e").is_not_nan())
        pm = df.group_by("pair", "sign").agg(pl.col("e").first(), pl.col("d").first()).pivot(
            on="sign", index="pair", values=["e", "d"]).drop_nulls()
        de = (pm["e_1"] - pm["e_0"]).to_numpy()
        d = pm["d_0"].to_numpy()
        out = {"n_pairs": len(de), "rms_friedel": float(np.sqrt(np.mean(de**2)))}
        edges = np.quantile(d, [0.25, 0.5, 0.75])
        sh = 3 - np.searchsorted(edges, d)  # s0 = largest d
        sh = np.clip(sh, 0, 3)
        for k in range(4):
            out[f"rms_friedel_s{k}"] = float(np.sqrt(np.mean(de[sh == k] ** 2)))
        return out


def log_scale(sf, cols, chunk: int = 400_000) -> torch.Tensor:
    out = []
    for i in range(0, cols[0].numel(), chunk):
        s = sf(*(c[i:i + chunk] for c in cols))
        out.append(torch.log(s.clamp_min(1e-30)))
    return torch.cat(out)


def score(f, t, g, n_g, m, w=None, fr: "Friedel | None" = None) -> dict:
    wm = None if w is None else w[m]
    r = within(f[m] - t[m], g[m], n_g, wm)
    tw = within(t[m], g[m], n_g, wm)
    wn = torch.ones_like(r) if wm is None else wm / wm.mean()
    out = {"rms_within": float((wn * r.pow(2)).mean().sqrt()),
           "frac_explained": float(1 - (wn * r.pow(2)).mean() / (wn * tw.pow(2)).mean())}
    if fr is not None:
        out.update(fr.rms(f - t, m))
    return out


def eb_group_fit(xv, rho, g, tr, ng):
    """Least-squares rho ~ xv * beta_g on the rows tr, each beta_g shrunk by n_g / (n_g + var_w / var_b), n_g = sum xv^2."""
    n = np.bincount(g[tr], xv[tr] ** 2, minlength=ng)
    raw = np.bincount(g[tr], xv[tr] * rho[tr], minlength=ng) / np.maximum(n, 1e-30)
    seen = n > 0
    var_w = np.sum((rho[tr] - xv[tr] * raw[g[tr]]) ** 2) / max(int(tr.sum()) - int(seen.sum()), 1)
    var_b = max(float(np.var(raw[seen]) - var_w * np.mean(1 / n[seen])), 1e-30)
    return raw * n / (n + var_w / var_b)


def b_matrix(cell) -> np.ndarray:
    """Reciprocal basis B (columns a*, b*, c*, 1/A) in a Cartesian frame, so q_c = B h."""
    a, b, c = cell[:3]
    al, be, ga = np.radians(cell[3:6])
    v = np.sqrt(1 - np.cos(al) ** 2 - np.cos(be) ** 2 - np.cos(ga) ** 2 + 2 * np.cos(al) * np.cos(be) * np.cos(ga))
    orth = np.array([[a, b * np.cos(ga), c * np.cos(be)],
                     [0, b * np.sin(ga), c * (np.cos(al) - np.cos(be) * np.cos(ga)) / np.sin(ga)],
                     [0, 0, c * v / np.sin(ga)]])
    return np.linalg.inv(orth).T


def per_image_rotation(qc: np.ndarray, ql: np.ndarray, g: np.ndarray, ng: int) -> np.ndarray:
    """Kabsch per group: the rotation R_g minimising sum |R_g qc_i - ql_i|^2 over the group's rows."""
    M = np.stack([np.stack([np.bincount(g, ql[:, i] * qc[:, j], minlength=ng) for j in range(3)], -1)
                  for i in range(3)], -2)
    W, _, Vt = np.linalg.svd(M)
    D = np.ones((ng, 3))
    D[:, 2] = np.sign(np.linalg.det(W @ Vt))
    return W @ (D[:, :, None] * Vt)


def sphere_monomials(r: np.ndarray, degrees) -> np.ndarray:
    """Monomials x^a y^b z^c with a + b + c in `degrees`, on unit vectors r: degrees 1..4 span l = 1..4 (plus l = 0, 2 from x^2 + y^2 + z^2 = 1)."""
    cols = [r[:, 0] ** a * r[:, 1] ** b * r[:, 2] ** (n - a - b)
            for n in degrees for a in range(n + 1) for b in range(n - a + 1)]
    return np.stack(cols, 1)


def ridge_per_group(X, t, g, tr, ng, kappa):
    """Per-group ridge t ~ X beta_g on the rows tr, penalty kappa * mean diag(X'X) per group."""
    k = X.shape[1]
    XtX = np.zeros((ng, k, k))
    for i in range(k):
        for j in range(i, k):
            XtX[:, i, j] = XtX[:, j, i] = np.bincount(g[tr], X[tr, i] * X[tr, j], minlength=ng)
    Xty = np.stack([np.bincount(g[tr], X[tr, i] * t[tr], minlength=ng) for i in range(k)], 1)
    lam = kappa * np.maximum(np.trace(XtX, axis1=1, axis2=2) / k, 1e-12)
    return np.linalg.solve(XtX + lam[:, None, None] * np.eye(k), Xty[..., None])[..., 0]


def decompose(args) -> None:
    cfg = yaml.safe_load(open(args.run / "config_log.yaml"))
    m = pl.read_csv(args.matched)
    ex = m.select("refl_ids").join(pl.read_csv(args.decompose), on="refl_ids", how="left")
    if ex["scale_fit"].null_count():
        raise ValueError(f"--decompose: {ex['scale_fit'].null_count()} observations have no scale_fit")
    ref = torch.load(Path(cfg["data_loader"]["args"]["data_dir"]) / "metadata_merge.pt", weights_only=False)
    idx = m["refl_ids"].to_numpy()
    lam, x, y_px, d = (ref[k].numpy()[idx] for k in ("wavelength", "xyzcal.px.0", "xyzcal.px.1", "d"))
    img = m["img"].to_numpy().astype(np.int64)
    sfit = ex["scale_fit"].to_numpy().astype(np.float64)
    _, pair = np.unique(m["nonanom_id"].to_numpy(), return_inverse=True)
    _, asu = np.unique(m["asu_id"].to_numpy(), return_inverse=True)

    def gmean(v, g, w=None):
        w = np.ones_like(v) if w is None else w
        return np.bincount(g, w * v) / np.maximum(np.bincount(g, w), 1e-300)

    rho = np.log(m["Scale"].to_numpy()) - np.log(sfit)
    rho = rho - gmean(rho, pair)[pair]
    rows = [("n observations", float(len(rho))), ("rms rho", float(np.sqrt(np.mean(rho**2))))]

    def q(v, n):
        return np.digitize(v, np.quantile(v, np.linspace(0, 1, n + 1)[1:-1]))

    rng = np.random.default_rng(0)
    half = (rng.random(pair.max() + 1) < 0.5)[pair]
    groupings = {
        "image": img,
        "image x detector 4x4": img * 16 + q(x, 4) * 4 + q(y_px, 4),
        "image x detector 8x8": img * 64 + q(x, 8) * 8 + q(y_px, 8),
        "image x wavelength 4": img * 4 + q(lam, 4),
        "image x wavelength 8": img * 8 + q(lam, 8),
        "image x d 4": img * 4 + q(d, 4),
        "detector 32x32": q(x, 32) * 32 + q(y_px, 32),
        "wavelength 200": q(lam, 200),
    }
    obs_half = rng.random(len(rho)) < 0.5
    if args.fine:
        groupings.update({
            "detector 128x128": q(x, 128) * 128 + q(y_px, 128),
            "detector 256x256": q(x, 256) * 256 + q(y_px, 256),
            "image x detector 16x16": img * 256 + q(x, 16) * 16 + q(y_px, 16),
            "wavelength 2000": q(lam, 2000),
            "d 2000": q(d, 2000),
            "image x wavelength 32": img * 32 + q(lam, 32),
            "image x wavelength 4 x detector 4x4": (img * 4 + q(lam, 4)) * 16 + q(x, 4) * 4 + q(y_px, 4),
            "Friedel-separate reflection (asu_id), split by observation": asu,
        })
    for name, g in groupings.items():
        _, g = np.unique(g, return_inverse=True)
        tr = obs_half if "split by observation" in name else half
        n_g = np.bincount(g[tr], minlength=g.max() + 1).astype(np.float64)
        raw = np.bincount(g[tr], rho[tr], minlength=g.max() + 1) / np.maximum(n_g, 1)
        seen_g = n_g > 0
        # pooled unbiased within-group variance: singletons carry no information about it
        var_w = float(np.sum((rho[tr] - raw[g[tr]]) ** 2) / max(np.sum(n_g[seen_g] - 1), 1))
        var_b = max(float(np.var(raw[seen_g]) - var_w * np.mean(1 / n_g[seen_g])), 1e-12)
        mu = raw * n_g / (n_g + var_w / var_b)
        te = ~tr & seen_g[g]
        r2 = 1 - np.sum((rho[te] - mu[g[te]]) ** 2) / np.sum(rho[te] ** 2)
        rows.append((f"cv fraction of rho explained by {name}", float(r2)))
        rows.append((f"  groups in {name}", float(g.max() + 1)))

    if args.fine:
        from scipy.spatial import cKDTree

        feats = {"image": img.astype(np.float64), "x": x, "y": y_px, "wavelength": lam, "d": d}
        Z = np.stack([(v - v.mean()) / v.std() for v in feats.values()], 1)
        tr_i = rng.choice(np.flatnonzero(half), size=min(1_000_000, int(half.sum())), replace=False)
        te_i = rng.choice(np.flatnonzero(~half), size=min(200_000, int((~half).sum())), replace=False)
        for drop in [None, *feats]:
            cols = [k for k, name in enumerate(feats) if name != drop]
            _, nb = cKDTree(Z[tr_i][:, cols]).query(Z[te_i][:, cols], k=32, workers=-1)
            pr = rho[tr_i][nb].mean(1)
            r2 = 1 - np.sum((rho[te_i] - pr) ** 2) / np.sum(rho[te_i] ** 2)
            tag = "all five inputs" if drop is None else f"without {drop}"
            rows.append((f"cv fraction of rho explained by 32-NN, {tag}", float(r2)))
            print(rows[-1], flush=True)

    J = m["J"].to_numpy().astype(np.float64)
    v_stat = m["v_stat"].to_numpy().astype(np.float64)
    s_rb = m["scale"].to_numpy().astype(np.float64)
    def loo_resid(sc):
        yf = J / sc
        var_f = v_stat * (s_rb / sc) ** 2
        w = 1.0 / (var_f + (0.1 * np.maximum(yf, 0.0)) ** 2)
        loo_w = np.bincount(asu, w)[asu] - w
        ok = loo_w > 0
        ihat = np.where(ok, (np.bincount(asu, w * yf)[asu] - w * yf) / np.where(ok, loo_w, 1.0), np.nan)
        return ok & (ihat > 0), ihat

    ok_f, ihat_f = loo_resid(sfit)
    S = m["Scale"].to_numpy().astype(np.float64)
    ok_c, ihat_c = loo_resid(S)
    bright = ok_f & ok_c & (m["y"].to_numpy() / np.sqrt(v_stat) > 5) & (J > 0)
    rb = rho[bright] - rho[bright].mean()
    rows.append(("bright observations (y / sqrt(v_stat) > 5)", float(bright.sum())))
    us = {}
    for tag, sc, ihat in (("u", sfit, ihat_f), ("u_c", S, ihat_c)):
        u = np.log(J[bright] / (sc[bright] * ihat[bright]))
        u = u - u.mean()
        us[tag] = u
        rows += [(f"CC(rho, {tag})", float(np.corrcoef(rb, u)[0, 1])),
                 (f"slope of rho on {tag}", float(np.sum(rb * u) / np.sum(u**2))),
                 (f"rms {tag}", float(np.sqrt(np.mean(u**2))))]
    if args.long_lambda:
        lb = q(lam, 200)
        logS = np.log(m["Scale"].to_numpy())
        centers = np.array([np.median(lam[lb == k]) for k in range(200)])
        gk = np.array([np.median(logS[lb == k]) for k in range(200)])
        gk = np.convolve(np.pad(gk, 2, mode="edge"), np.ones(5) / 5, mode="valid")
        gp = np.gradient(gk, centers)[lb]
        dec = q(lam, 10)
        for k in range(10):
            rows.append((f"wavelength decile {k}: median |g'| (per A)", float(np.median(np.abs(gp[dec == k])))))
        longest = dec == 9
        for sub_name, sub in (("all", np.ones_like(longest)), ("longest tenth", longest)):
            for gname, g in (("image", img), ("image x detector 4x4", img * 16 + q(x, 4) * 4 + q(y_px, 4))):
                _, g = np.unique(g, return_inverse=True)
                tr, te = half & sub, ~half & sub
                ng = g.max() + 1
                c = eb_group_fit(np.ones_like(rho), rho, g, tr, ng)
                dl = eb_group_fit(gp, rho, g, tr, ng)
                den = np.sum(rho[te] ** 2)
                rows.append((f"{sub_name}: cv fraction explained, offset per {gname}",
                             float(1 - np.sum((rho[te] - c[g[te]]) ** 2) / den)))
                rows.append((f"{sub_name}: cv fraction explained, wavelength shift per {gname}",
                             float(1 - np.sum((rho[te] - gp[te] * dl[g[te]]) ** 2) / den)))
                if gname == "image":
                    rows.append((f"{sub_name}: rms fitted wavelength shift per image (A)", float(np.sqrt(np.mean(dl**2)))))
    if args.absorption:
        dd = Path(cfg["data_loader"]["args"]["data_dir"])
        cell = np.array(yaml.safe_load(open(dd / "crystal.yaml"))["cell"], dtype=np.float64)
        hkl = np.stack([ref[k].numpy()[idx] for k in ("H", "K", "L")], 1).astype(np.float64)
        s1 = np.stack([ref[f"s1.{k}"].numpy()[idx] for k in range(3)], 1).astype(np.float64)
        u1 = s1 / np.linalg.norm(s1, axis=1, keepdims=True)
        best = None
        for sgn in (-1.0, 1.0):
            u0 = np.array([0.0, 0.0, sgn])
            ql = (u1 - u0) / lam[:, None]
            err = float(np.median(np.abs(np.linalg.norm(ql, axis=1) * d - 1)))
            if best is None or err < best[0]:
                best = (err, u0, ql)
        err, u0, ql = best
        rows.append(("beam direction z sign", float(u0[2])))
        rows.append(("median | |s1 - s0| d - 1 |", err))
        qc = hkl @ b_matrix(cell).T
        _, gi = np.unique(img, return_inverse=True)
        R = per_image_rotation(qc, ql, gi, gi.max() + 1)
        fit = np.einsum("nij,nj->ni", R[gi], qc)
        rel = np.linalg.norm(fit - ql, axis=1) / np.linalg.norm(ql, axis=1)
        rows.append(("per-image orientation from Kabsch: median |U B h - q| / |q|", float(np.median(rel))))
        rows.append(("  95th percentile", float(np.quantile(rel, 0.95))))
        Rt = np.transpose(R, (0, 2, 1))[gi]
        s0c = np.einsum("nij,j->ni", Rt, u0)
        s1c = np.einsum("nij,nj->ni", Rt, u1)
        lam3 = (lam / np.median(lam)) ** 3
        dec = q(lam, 10)
        bases = {
            "crystal-frame l<=4 (both legs)": sphere_monomials(s0c, (1, 2, 3, 4)) + sphere_monomials(s1c, (1, 2, 3, 4)),
            "crystal-frame even l<=4 (both legs)": sphere_monomials(s0c, (2, 4)) + sphere_monomials(s1c, (2, 4)),
            "lab-frame detector direction l<=4 (control)": sphere_monomials(u1, (1, 2, 3, 4)),
        }
        targets = {"rho": (rho, np.ones(len(rho), bool)),
                   "u (bright, about the fitted scale)": (np.zeros(len(rho)), bright)}
        targets["u (bright, about the fitted scale)"][0][bright] = us["u"]
        for tname, (t, sub) in targets.items():
            tr, te = half & sub, ~half & sub
            for bname, B0 in bases.items():
                for pname, w in (("lambda^0", np.ones_like(lam)), ("lambda^3", lam3)):
                    X = np.column_stack([np.ones(len(t)), B0 * w[:, None]])
                    beta, *_ = np.linalg.lstsq(X[tr], t[tr], rcond=1e-8)
                    pr = X @ beta
                    rows.append((f"{tname}: cv fraction explained, shared {bname} x {pname}",
                                 float(1 - np.sum((t[te] - pr[te]) ** 2) / np.sum((t[te] - t[tr].mean()) ** 2))))
                    if pname == "lambda^3" and bname.startswith("crystal-frame l"):
                        for k in (0, 5, 9):
                            mk = te & (dec == k)
                            rows.append((f"  {tname}: wavelength decile {k}",
                                         float(1 - np.sum((t[mk] - pr[mk]) ** 2) / np.sum((t[mk] - t[tr].mean()) ** 2))))
            ux = (x - np.median(x)) / 1500.0
            uy = (y_px - np.median(y_px)) / 1500.0
            P = np.column_stack([np.ones_like(ux), ux, uy, ux * ux, ux * uy, uy * uy])
            inner = tr & (rng.random(len(t)) < 0.5)
            for pname, w in (("lambda^0", np.ones_like(lam)), ("lambda^3", lam3)):
                X = P * w[:, None]
                scores = {}
                for kappa in (0.01, 0.1, 1.0, 10.0):
                    bk = ridge_per_group(X, t, gi, inner, gi.max() + 1, kappa)
                    mk = tr & ~inner
                    scores[kappa] = np.sum((t[mk] - np.einsum("nk,nk->n", X[mk], bk[gi[mk]])) ** 2)
                kappa = min(scores, key=scores.get)
                bk = ridge_per_group(X, t, gi, tr, gi.max() + 1, kappa)
                pr = np.einsum("nk,nk->n", X, bk[gi])
                rows.append((f"{tname}: cv fraction explained, per-image detector quadratic x {pname} (ridge {kappa:g})",
                             float(1 - np.sum((t[te] - pr[te]) ** 2) / np.sum(t[te] ** 2))))
    if args.crowding:
        from scipy.spatial import cKDTree

        img_all = ref["image_num"].numpy().astype(np.int64)
        xy_all = np.stack([ref["xyzcal.px.0"].numpy(), ref["xyzcal.px.1"].numpy()], 1).astype(np.float64)
        nn = np.full(len(rho), np.nan)
        c10, c20 = np.zeros(len(rho)), np.zeros(len(rho))
        order = np.argsort(img_all, kind="stable")
        bounds = np.searchsorted(img_all[order], np.unique(img_all))
        bounds = np.append(bounds, len(order))
        pos = {int(i): k for k, i in enumerate(np.unique(img_all))}
        mine = np.argsort(img, kind="stable")
        mb = np.searchsorted(img[mine], np.unique(img))
        mb = np.append(mb, len(mine))
        for k, im in enumerate(np.unique(img)):
            a = order[bounds[pos[int(im)]]:bounds[pos[int(im)] + 1]]
            o = mine[mb[k]:mb[k + 1]]
            tree = cKDTree(xy_all[a])
            pts = np.stack([x[o], y_px[o]], 1)
            dist, _ = tree.query(pts, k=2)
            nn[o] = dist[:, 1]  # dist[:, 0] is the spot itself
            c10[o] = np.array([len(v) - 1 for v in tree.query_ball_point(pts, 10.0)])
            c20[o] = np.array([len(v) - 1 for v in tree.query_ball_point(pts, 20.0)])
        rows.append(("median nearest-spot distance (px)", float(np.median(nn))))
        rows.append(("fraction with another spot within 10 px", float(np.mean(c10 > 0))))
        rows.append(("fraction with another spot within 20 px", float(np.mean(c20 > 0))))
        bins = q(nn, 10)
        bb = bins[bright]
        for k in range(10):
            mk = bins == k
            rows.append((f"nn bin {k} ({nn[mk].min():.1f}-{nn[mk].max():.1f} px): mean rho", float(rho[mk].mean())))
            rows.append((f"nn bin {k}: rms rho", float(np.sqrt(np.mean(rho[mk] ** 2)))))
            for tag in ("u", "u_c"):
                rows.append((f"nn bin {k}: rms {tag} (bright)", float(np.sqrt(np.mean(us[tag][bb == k] ** 2)))))
        bc = cfg["integrator"]["args"].get("scale_beam_center") or [float(np.median(x)), float(np.median(y_px))]
        radius = np.hypot(x - bc[0], y_px - bc[1])
        per_img = np.bincount(img_all)[img]
        isolated = bins == 9
        for axis, v in (("radius", radius), ("wavelength", lam), ("spots per image", per_img.astype(np.float64))):
            ab = q(v, 10)
            for k in range(10):
                mk = ab == k
                if not mk.any():
                    continue
                mb_ = ab[bright] == k
                gain = (np.sqrt(np.mean(us["u"][mb_] ** 2)) - np.sqrt(np.mean(us["u_c"][mb_] ** 2))) if mb_.any() else np.nan
                rows.append((f"{axis} decile {k} ({v[mk].min():.3g}-{v[mk].max():.3g}): rms rho", float(np.sqrt(np.mean(rho[mk] ** 2)))))
                rows.append((f"{axis} decile {k}: fraction most isolated", float(isolated[mk].mean())))
                rows.append((f"{axis} decile {k}: rms u - rms u_c (bright)", float(gain)))
        for name, g in (("nearest-spot distance 10 bins", bins), ("spots within 20 px", np.minimum(c20, 10).astype(np.int64))):
            mu = np.bincount(g[half], rho[half], minlength=g.max() + 1) / np.maximum(
                np.bincount(g[half], minlength=g.max() + 1), 1)
            te = ~half
            rows.append((f"cv fraction of rho explained by {name}",
                         float(1 - np.sum((rho[te] - mu[g[te]]) ** 2) / np.sum(rho[te] ** 2))))
    for k, v in rows:
        print(f"{k:60s} {v: .4f}")
    pl.DataFrame({"quantity": [r[0] for r in rows], "value": [r[1] for r in rows]}).write_csv(args.out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", type=Path, required=True, help="run dir holding config_log.yaml")
    ap.add_argument("--matched", type=Path, required=True, help="anomalous_eda.py obs --write-matched csv")
    ap.add_argument("--ckpt", type=Path, default=None, help="also score the run's trained scale from this checkpoint")
    ap.add_argument("--variants", nargs="+", default=["run", "64x5", "32x10"],
                    help="'run' (the run's own width and depth) or <hidden>x<layers>")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--holdout", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--write-scale", type=Path, default=None,
                    help="csv of the first fitted variant's scale on every matched observation: refl_ids, scale_fit")
    ap.add_argument("--save-state", type=Path, default=None,
                    help="the first fitted variant's state, keys scale_fn.*, for init_from_checkpoint")
    ap.add_argument("--group", choices=["asu", "nonanom"], default="asu",
                    help="nuisance per reflection (asu_id, Friedel-separate) or per Friedel pair (nonanom_id)")
    ap.add_argument("--weight", choices=["none", "merge"], default="none",
                    help="merge: w_i = 1 / (v_stat_i + (0.1 max(y_i, 0))^2), as the rb merge weights")
    ap.add_argument("--pe-frequencies", type=int, default=None,
                    help="override the run's scale_laue_pe_frequencies for the fitted variants")
    ap.add_argument("--target", choices=["careless", "J"], default="careless",
                    help="J: fit the scale to our J itself, careless's way (Student-t on J_i - s_i I_h, I_h profiled)")
    ap.add_argument("--gauge-weight", type=float, default=1e-2,
                    help="with --target J, weight of mean_h (mean_{i in h} log s_i)^2, which pins the per-reflection gauge")
    ap.add_argument("--gauge", choices=["d", "reflection"], default="d",
                    help="with --target J, what --gauge-weight pins: the mean log s per d bin (100 equal-count bins), or per "
                         "reflection (asu_id); the second also removes the part of s shared across a reflection's wavelengths")
    ap.add_argument("--print-every", type=int, default=500)
    ap.add_argument("--ih", choices=["wls", "wilson", "wilson_novar"], default="wls",
                    help="with --target J, the merged intensity: weighted least squares, or the truncated-normal "
                    "posterior under a per-d-bin exponential Wilson prior with its variance carried into the scale; wilson_novar "
                    "uses the same posterior mean and leaves the variance out")
    ap.add_argument("--wilson-sigma", choices=["fixed", "fixed_gb", "learned_bins", "learned_gb"], default="fixed",
                    help="with --ih wilson*, Sigma held at its initial per-bin value, held at the least-squares G exp(-2 B s^2) through "
                    "those values, learned per d bin, or learned as "
                    "G exp(-2 B s^2) as the pixel model's Wilson loss does; learned Sigma minimises the Wilson cross "
                    "entropy mean_h [log Sigma_h + E[I_h] / Sigma_h] with E[I_h] detached")
    ap.add_argument("--studentt-dof", type=float, default=64.0, help="with --target J; careless config4 uses 64")
    ap.add_argument("--score-scale", nargs="+", default=[], metavar="LABEL=CSV",
                    help="also score these per-observation scales (refl_ids, scale_fit) without fitting")
    ap.add_argument("--long-lambda", action="store_true",
                    help="with --decompose, test rho as a per-image wavelength error through the spectrum's slope")
    ap.add_argument("--absorption", action="store_true",
                    help="with --decompose, rho and u against an absorption-shaped basis: crystal-frame beam directions "
                         "(per-image orientation by Kabsch on q = s1 - s0 against B h) times lambda^0 or lambda^3")
    ap.add_argument("--crowding", action="store_true",
                    help="with --decompose, rho and the intensity residuals against spot crowding on the image")
    ap.add_argument("--fine", action="store_true", help="with --decompose, the finer groupings and the kNN test")
    ap.add_argument("--decompose", type=Path, default=None,
                    help="decompose careless's scale about this fitted scale (refl_ids, scale_fit); no fitting")
    args = ap.parse_args()
    if args.decompose is not None:
        decompose(args)
        return

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = yaml.safe_load(open(args.run / "config_log.yaml"))
    m = pl.read_csv(args.matched)
    ref = torch.load(Path(cfg["data_loader"]["args"]["data_dir"]) / "metadata_merge.pt", weights_only=False)
    idx = torch.as_tensor(m["refl_ids"].to_numpy(), dtype=torch.long)
    cols = [ref[k][idx].float().to(dev) for k in ("wavelength", "xyzcal.px.0", "xyzcal.px.1", "d", "image_num")]
    t = torch.as_tensor(np.log(m["Scale"].to_numpy()), dtype=torch.float32, device=dev)
    key = "asu_id" if args.group == "asu" else "nonanom_id"
    _, g_np = np.unique(m[key].to_numpy(), return_inverse=True)
    g = torch.as_tensor(g_np, dtype=torch.long, device=dev)
    n_g = int(g.max()) + 1
    rng = np.random.default_rng(args.seed)
    held_g = torch.as_tensor(rng.random(n_g) < args.holdout, device=dev)
    test = held_g[g]
    train = ~test
    print(f"{m.height} observations, {n_g} groups ({key}), {int(test.sum())} observations held out; device {dev}")
    has_friedel = all(c in m.columns for c in ("nonanom_id", "sign", "centric", "v_stat", "y", "d"))
    if has_friedel:
        y = m["y"].to_numpy().astype(np.float64)
        w_merge = torch.as_tensor(1.0 / (m["v_stat"].to_numpy() + (0.1 * np.maximum(y, 0.0)) ** 2),
                                  dtype=torch.float32, device=dev)
        fr = Friedel(m, w_merge, dev)
    elif args.group != "asu" or args.weight != "none":
        raise ValueError("--group nonanom and --weight merge need the matched table's Friedel and weight columns")
    else:
        w_merge, fr = None, None
    w = w_merge if args.weight == "merge" else None
    if args.target == "J":
        if args.group != "asu" or not has_friedel:
            raise ValueError("--target J profiles I_h per asu_id (careless --anomalous) and needs J, v_stat, scale, y")
        J_np = m["J"].to_numpy().astype(np.float64)
        varJ = m["v_stat"].to_numpy() * m["scale"].to_numpy() ** 2
        if args.weight == "merge":
            varJ = varJ + (0.1 * np.maximum(J_np, 0.0)) ** 2
        J_t = torch.as_tensor(J_np, dtype=torch.float32, device=dev)
        varJ_t = torch.as_tensor(varJ, dtype=torch.float32, device=dev)
        w = None
    splits = (("train", train), ("test", test), ("all", torch.ones_like(train)))

    rows = []
    fixed = []
    if "scale" in m.columns:
        fixed.append(("rb_scale", torch.as_tensor(np.log(m["scale"].to_numpy()), dtype=torch.float32, device=dev)))
    for spec in args.score_scale:
        label, path = spec.split("=", 1)
        ex = pl.read_csv(path)
        ex = m.select("refl_ids").join(ex, on="refl_ids", how="left")
        if ex["scale_fit"].null_count():
            raise ValueError(f"--score-scale {label}: {ex['scale_fit'].null_count()} observations missing")
        fixed.append((label, torch.as_tensor(np.log(ex["scale_fit"].to_numpy()), dtype=torch.float32, device=dev)))
    for label, f in fixed:
        for split, mask in splits:
            rows.append({"variant": label, "split": split, "n_params": 0, **score(f, t, g, n_g, mask, w, fr)})
        print(rows[-3:], flush=True)
    if args.ckpt is not None:
        sf = build_scale(cfg, None, None)
        state = torch.load(args.ckpt, map_location="cpu", weights_only=False)["state_dict"]
        print(sf.load_state_dict({k[len("scale_fn."):]: v for k, v in state.items() if k.startswith("scale_fn.")}))
        sf = sf.to(dev).eval()
        with torch.no_grad():
            f = log_scale(sf, cols)
        for split, mask in splits[: 3 if fr is not None else 2]:
            rows.append({"variant": "trained", "split": split, "n_params": sum(p.numel() for p in sf.parameters()),
                         **score(f, t, g, n_g, mask, w, fr)})
        print(rows[-2:])

    for vi, v in enumerate(args.variants):
        hidden, layers = (None, None) if v == "run" else map(int, v.split("x"))
        torch.manual_seed(args.seed)
        sf = build_scale(cfg, hidden, layers, args.pe_frequencies).to(dev).train()
        n_params = sum(p.numel() for p in sf.parameters() if p.requires_grad)
        opt = torch.optim.Adam([p for p in sf.parameters() if p.requires_grad], lr=args.lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps)
        ct = [c[train] for c in cols]
        tt, gt = t[train], g[train]
        wt = None if w is None else w[train] / w[train].mean()
        if args.target == "J":
            Jt = J_t[train]
            ivar = 1.0 / varJ_t[train]
            sig = varJ_t[train].sqrt()
            nu = args.studentt_dof
            n_obs_g = torch.zeros(n_g, device=dev).index_add_(0, gt, torch.ones_like(Jt))
            # d bins for --gauge d: 100 equal-count bins of the training observations' resolution
            d_tr = ct[3]
            d_bin = torch.bucketize(d_tr, torch.quantile(d_tr, torch.linspace(0, 1, 101, device=dev)[1:-1]))
            n_obs_d = torch.zeros(100, device=dev).index_add_(0, d_bin, torch.ones_like(Jt))
            if args.ih.startswith("wilson"):
                # Sigma_b: mean least-squares I_h over the reflections of each d bin, under the initial scale
                with torch.no_grad():
                    s0 = sf(*ct)
                    s0 = s0 * torch.exp(-torch.log(s0.clamp_min(1e-30)).mean())
                    ih0 = (torch.zeros(n_g, device=dev).index_add_(0, gt, ivar * s0 * Jt)
                           / torch.zeros(n_g, device=dev).index_add_(0, gt, ivar * s0 * s0).clamp_min(1e-30))
                    bin_g = torch.zeros(n_g, dtype=torch.long, device=dev).scatter_reduce(
                        0, gt, d_bin, "amax", include_self=False)
                    seen = n_obs_g > 0
                    sum_b = torch.zeros(100, device=dev).index_add_(0, bin_g[seen], ih0[seen])
                    cnt_b = torch.zeros(100, device=dev).index_add_(0, bin_g[seen], torch.ones_like(ih0[seen]))
                    sigma_b = (sum_b / cnt_b.clamp_min(1)).clamp_min(1e-6)
                    tau_g = 1.0 / sigma_b[bin_g]
                print(f"Wilson Sigma_b over d bins (min, median, max): {float(sigma_b.min()):.4g} "
                      f"{float(sigma_b.median()):.4g} {float(sigma_b.max()):.4g}", flush=True)
                if args.wilson_sigma == "learned_bins":
                    sig_params = [torch.nn.Parameter(sigma_b.log().clone())]
                    def sigma_g(sp=sig_params, bg=bin_g):
                        return sp[0].exp()[bg]
                elif args.wilson_sigma in ("learned_gb", "fixed_gb"):
                    # start from the least-squares line log Sigma_b = log G - 2 B s_b^2 through the initial bins
                    s2_tr = 0.25 / d_tr.pow(2)
                    s2_b = torch.zeros(100, device=dev).index_add_(0, d_bin, s2_tr) / n_obs_d.clamp_min(1)
                    s2_g = torch.zeros(n_g, device=dev).index_add_(0, gt, s2_tr) / n_obs_g.clamp_min(1)
                    X = torch.stack([torch.ones_like(s2_b), -2.0 * s2_b], 1)
                    coef = torch.linalg.lstsq(X, sigma_b.log().unsqueeze(1)).solution.squeeze(1)
                    sig_params = [torch.nn.Parameter(coef[0].clone()), torch.nn.Parameter(coef[1].clone())]
                    def sigma_g(sp=sig_params, s2=s2_g):
                        return torch.exp(sp[0] - 2.0 * sp[1] * s2)
                    print(f"Wilson G, B initial: {float(coef[0].exp()):.4g} {float(coef[1]):.4g}", flush=True)
                    if args.wilson_sigma == "fixed_gb":
                        tau_g = 1.0 / sigma_g().detach()
                if args.wilson_sigma.startswith("learned"):
                    opt_sig = torch.optim.Adam(sig_params, lr=args.lr)
                    seen_g = n_obs_g > 0
        for step in range(args.steps):
            opt.zero_grad()
            if args.target == "J":
                s_raw = sf(*ct)
                log_level = torch.log(s_raw.clamp_min(1e-30)).mean()
                # the likelihood sees s / geometric mean, so it is exactly level-invariant (I_h absorbs the level)
                s_ = s_raw * torch.exp(-log_level)
                with torch.no_grad():
                    ih = (torch.zeros(n_g, device=dev, dtype=s_.dtype).index_add_(0, gt, ivar * s_ * Jt)
                          / torch.zeros(n_g, device=dev, dtype=s_.dtype).index_add_(0, gt, ivar * s_ * s_).clamp_min(1e-30))
                if args.ih.startswith("wilson"):
                    if args.wilson_sigma.startswith("learned"):
                        tau_g = 1.0 / sigma_g().detach()
                    with torch.no_grad():
                        prec = torch.zeros(n_g, device=dev, dtype=s_.dtype).index_add_(0, gt, ivar * s_ * s_)
                        v_h = 1.0 / prec.clamp_min(1e-30)
                        mu = (torch.zeros(n_g, device=dev, dtype=s_.dtype).index_add_(0, gt, ivar * s_ * Jt)
                              - tau_g) * v_h
                        sd = v_h.sqrt()
                        a = -mu / sd
                        # inverse Mills ratio phi(a) / (1 - Phi(a)), stable for large a through erfcx
                        lam = math.sqrt(2.0 / math.pi) / torch.special.erfcx(a / math.sqrt(2.0))
                        ih = mu + sd * lam
                        var_h = (v_h * (1.0 + a * lam - lam * lam)).clamp_min(0.0)
                    z = (Jt - s_ * ih[gt]) / sig
                    z2 = z * z
                    if args.ih == "wilson":
                        z2 = z2 + s_ * s_ * var_h[gt] / varJ_t[train]
                else:
                    z = (Jt - s_ * ih[gt]) / sig
                    z2 = z * z
                nll = (0.5 * (nu + 1) * torch.log1p(z2 / nu)).mean()
                # any factor constant over a reflection (the overall level, any function of d) cancels against
                # I_h, so the likelihood leaves it free; careless pins it with its Wilson prior. Hold each
                # reflection's mean log s near 0 so the network cannot drift along it to the clamp.
                ls_raw = torch.log(s_raw.clamp_min(1e-30))
                if args.gauge == "reflection":
                    gm = torch.zeros(n_g, device=dev, dtype=ls_raw.dtype).index_add_(0, gt, ls_raw) / n_obs_g.clamp_min(1)
                    pen = gm[n_obs_g > 0].pow(2).mean()
                else:
                    gm = torch.zeros(100, device=dev, dtype=ls_raw.dtype).index_add_(0, d_bin, ls_raw) / n_obs_d.clamp_min(1)
                    pen = gm[n_obs_d > 0].pow(2).mean()
                loss = nll + args.gauge_weight * pen
                if args.ih.startswith("wilson") and args.wilson_sigma.startswith("learned"):
                    # only Sigma reaches this term: E[I_h] is detached and Sigma does not enter the likelihood's graph
                    opt_sig.zero_grad()
                    sg = sigma_g()[seen_g]
                    loss = loss + (sg.log() + ih[seen_g].clamp_min(0.0) / sg).mean()
                loss.backward()
                opt.step()
                sched.step()
                if args.ih.startswith("wilson") and args.wilson_sigma.startswith("learned"):
                    opt_sig.step()
                if step % args.print_every == 0 or step == args.steps - 1:
                    qs = torch.quantile(ls_raw.detach()[:: max(1, ls_raw.numel() // 100_000)],
                                        torch.tensor([0.0, 0.01, 0.5, 0.99, 1.0], device=dev))
                    print(f"{v} step {step} student-t nll {float(nll):.5f} rms z {float(z.detach().pow(2).mean().sqrt()):.4f}"
                          f" log s quantiles (0, 1, 50, 99, 100%) {[round(float(a), 2) for a in qs]}", flush=True)
                continue
            f = torch.log(sf(*ct).clamp_min(1e-30))
            r2 = within(f - tt, gt, n_g, wt).pow(2)
            loss = r2.mean() if wt is None else (wt * r2).mean()
            loss.backward()
            opt.step()
            sched.step()
            if step % 500 == 0 or step == args.steps - 1:
                print(f"{v} step {step} rms_within {float(loss.sqrt()):.4f}", flush=True)
        if args.target == "J" and args.ih.startswith("wilson") and args.wilson_sigma.startswith("learned"):
            with torch.no_grad():
                sg_end = sigma_g()[seen_g]
            print(f"Wilson Sigma_h after training (min, median, max): {float(sg_end.min()):.4g} "
                  f"{float(sg_end.median()):.4g} {float(sg_end.max()):.4g}; params "
                  f"{[round(float(q_.flatten()[0]), 4) for q_ in sig_params]}", flush=True)
        sf.eval()
        with torch.no_grad():
            f = log_scale(sf, cols)
        for split, mask in splits[: 3 if fr is not None else 2]:
            rows.append({"variant": v, "split": split, "n_params": n_params, **score(f, t, g, n_g, mask, w, fr)})
        print(rows[-2:], flush=True)
        if vi == 0 and args.write_scale is not None:
            pl.DataFrame({"refl_ids": m["refl_ids"], "scale_fit": torch.exp(f).cpu().numpy().astype(np.float64)}
                         ).write_csv(args.write_scale)
            print(f"wrote {args.write_scale}")
        if vi == 0 and args.save_state is not None:
            torch.save({"state_dict": {f"scale_fn.{k}": t_.detach().cpu() for k, t_ in sf.state_dict().items()}},
                       args.save_state)
            print(f"wrote {args.save_state}")

    out = pl.DataFrame(rows, infer_schema_length=None)
    out.write_csv(args.out)
    with pl.Config(tbl_rows=50, float_precision=4):
        print(out)


if __name__ == "__main__":
    main()
