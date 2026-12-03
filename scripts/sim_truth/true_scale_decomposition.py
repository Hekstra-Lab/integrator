"""The true per-observation Laue scale of a datsimx row, decomposed into physical terms.

A simulated Laue observation's noiseless intensity is I_true,i = s_i |F_true(h_i)|^2 with
every factor the simulator applied folded into s_i. The truth table
(`truth_table.py`: i_true, lam_mean, x_cen, y_cen per shot and Miller index) and the
simulation's structure factors (`ground_truth.mtz`, F(+) and F(-)) give it exactly:

    log s_i = log I_true,i - 2 log |F_true(h_i)|

This regresses log s on terms computed from the geometry, with their exponents free,
stage by stage, and reports the RMS of log s each stage leaves (`rms_resid`) and the
fitted exponents:

    spectrum      log S(lambda), S the incident spectrum file (e080_2.lam), interpolated
    lambda        log lambda                       (Laue lambda^4-type factors)
    lorentz       log sin(theta)                   (1/sin^2 theta-type factors)
    polarisation  log P, the Kahn factor for a beam polarised along the axis normal to
                  `--polarisation-normal`; both axes are tried and the better kept
    solid_angle   log (D / R)^3, the solid angle of a pixel on the flat detector
    image         one offset per shot
    residual      a smooth function of detector x, y and d (degree-3 polynomial), the
                  part no term above explains

so the scale model can be built from the terms that carry the variance, with the
exponents the simulator used. With --within-reflection each reflection's mean is
removed first, leaving the part of log s that differs between observations of one
reflection -- what a merging scale must explain; a factor of h alone (the d^2 in a
Laue Lorentz factor) drops out there, because the merged I_h absorbs it. Observations with i_true below --min-itrue are left
out: they sit at the band edges, where log s is dominated by the edge cut-off.

With --flexible, log s - log P is also fitted as a free step function of quantile bins
of lambda, of (lambda, d), of (lambda, x, y) and of (lambda, x, y, d): the lowest rms a
scale of those variables can reach, which tests for terms joint in lambda and d (the
spectrum integrated over a spot's wavelength band, whose width depends on d) that the
additive stages above cannot represent. Each is also scored with its cells fitted on half
the reflections and the other half held out.

With --rb-obs, a merged rb export's per-observation table (`pred.py
--write-merged-rb-obs`) is joined to the truth, and within reflections the model
scale's error log s_model - log s_true is set beside the observation fit's error
log J - log I_true and their difference, the mates' scatter.

With --render-amplitude, each observation's un-normalised spot is rendered by nanoBragg
(`NanoBraggProfileSurrogate._render`, true spectrum, cells and mosaic spread) on its
shoebox's pixels, and log s is fitted on the log of its sum, alone and beside the terms
above: how much of log s the geometry and the spectrum across the spot's crossing explain
once the profile is not normalised.

With --checkpoint, a trained merging run's LaueSpectralScale G(lambda) is evaluated
at every observation and scored against log s with the overall level removed (a
gauge of the merge), as rms and CC.

    python scripts/sim_truth/true_scale_decomposition.py \\
        --truth-table $PF/mos005/truth/truth_reflections.csv \\
        --truth-mtz $PF/mos005/truth/ground_truth.mtz \\
        --spectrum /n/holylabs/hekstra_lab/Users/laldama/data/spectra/e080_2.lam \\
        --physics $PF/mos005/shoeboxes/pc_m0_default_25/physics.yaml \\
        --dataset mos005 --out $PF/mos005/figdata_svaeref/true_scale_decomposition.csv
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import polars as pl
import reciprocalspaceship as rs
import yaml


def load_observations(truth_table: Path, truth_mtz: Path, min_itrue: float) -> pl.DataFrame:
    t = pl.read_csv(truth_table, infer_schema_length=None).filter(pl.col("i_true") >= min_itrue)
    gt = rs.read_mtz(str(truth_mtz))
    sg = gt.spacegroup
    hkl = t.select("h", "k", "l").to_numpy().astype(np.int32)
    asu, isym = rs.utils.hkl_to_asu(hkl, sg)
    plus = isym % 2 == 1
    gtr = gt.reset_index()
    keys = [tuple(r) for r in gtr[["H", "K", "L"]].to_numpy()]
    fp = dict(zip(keys, gtr["F(+)"].to_numpy(dtype=float), strict=True))
    fm = dict(zip(keys, gtr["F(-)"].to_numpy(dtype=float), strict=True))

    def f_true(a, is_plus):
        # the observed mate's column, falling back to the other for centrics,
        # which carry only one
        first, second = (fp, fm) if is_plus else (fm, fp)
        v = first.get(a, np.nan)
        return second.get(a, np.nan) if np.isnan(v) else v

    F = np.array([f_true(tuple(a), p) for a, p in zip(asu.tolist(), plus, strict=True)])
    cell = gt.cell
    d = np.array([cell.calculate_d(list(map(int, r))) for r in hkl])
    t = t.with_columns(F=pl.Series(F), d=pl.Series(d), ah=pl.Series(asu[:, 0]), ak=pl.Series(asu[:, 1]),
                       al=pl.Series(asu[:, 2]), plus=pl.Series(plus))
    t = t.filter(pl.col("F").is_not_nan() & (pl.col("F") > 0))
    return t.with_columns(log_s=(pl.col("i_true").log() - 2.0 * pl.col("F").log()))


def geometry(t: pl.DataFrame, phys: dict, spectrum: Path, pol_axis: str) -> dict[str, np.ndarray]:
    det = phys["detector"]
    pix0 = np.array(det["pix0_mm"])
    fast, slow = np.array(det["fast"]), np.array(det["slow"])
    px = det["pixel_size_mm"]
    x, y = t["x_cen"].to_numpy(), t["y_cen"].to_numpy()
    lab = pix0[None, :] + (x[:, None] * px) * fast[None, :] + (y[:, None] * px) * slow[None, :]
    R = np.linalg.norm(lab, axis=1)
    u = lab / R[:, None]
    s0 = np.array(phys["beam"]["s0_hat"], dtype=float)
    cos2t = u @ s0
    two_theta = np.arccos(np.clip(cos2t, -1, 1))
    normal = np.cross(fast, slow)
    D = abs(pix0 @ normal)
    pn = np.array(phys["beam"]["polarization_normal"], dtype=float)
    frac = float(phys["beam"]["polarization_fraction"])
    e_main = np.cross(pn, s0)  # electric vector of the main polarisation
    e_main /= np.linalg.norm(e_main)
    if pol_axis == "swapped":
        e_main, pn = pn, e_main
    P = frac * (1 - (u @ e_main) ** 2) + (1 - frac) * (1 - (u @ pn) ** 2)
    lam = t["lam_mean"].to_numpy()
    spec = pl.read_csv(spectrum)
    S = np.interp(lam, spec["wavelength"].to_numpy(), spec["intensity"].to_numpy())
    return {
        "spectrum": np.log(np.clip(S, 1e-12, None)),
        "lambda": np.log(lam),
        "lorentz": np.log(np.sin(two_theta / 2)),
        "polarisation": np.log(np.clip(P, 1e-9, None)),
        "solid_angle": 3.0 * np.log(D / R),
        "x": (x - x.mean()) / x.std(),
        "y": (y - y.mean()) / y.std(),
        "dn": (t["d"].to_numpy() - t["d"].to_numpy().mean()) / t["d"].to_numpy().std(),
    }


def fit(y: np.ndarray, cols: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    X = np.column_stack([np.ones_like(y), *cols]) if cols else np.ones((len(y), 1))
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return beta, y - X @ beta


def poly3(g: dict) -> list[np.ndarray]:
    x, y, d = g["x"], g["y"], g["dn"]
    out = []
    for i in range(4):
        for j in range(4 - i):
            for k in range(4 - i - j):
                if i + j + k:
                    out.append(x**i * y**j * d**k)
    return out


def quantile_bins(v: np.ndarray, n: int) -> np.ndarray:
    edges = np.quantile(v, np.linspace(0, 1, n + 1)[1:-1])
    return np.searchsorted(edges, v)


def twoway(y: np.ndarray, refl: np.ndarray, cell: np.ndarray, n_iter: int = 200,
           tol: float = 1e-7) -> tuple[np.ndarray, np.ndarray]:
    """Least squares y = a[refl] + f[cell] by alternating projections (Gauss-Seidel)."""
    n_c, n_r = cell.max() + 1, refl.max() + 1
    cnt_c = np.maximum(np.bincount(cell, minlength=n_c), 1)
    cnt_r = np.maximum(np.bincount(refl, minlength=n_r), 1)
    a = np.bincount(refl, y, minlength=n_r) / cnt_r
    f = np.zeros(n_c)
    for _ in range(n_iter):
        f_new = np.bincount(cell, y - a[refl], minlength=n_c) / cnt_c
        a = np.bincount(refl, y - f_new[cell], minlength=n_r) / cnt_r
        done = np.abs(f_new - f).max() < tol
        f = f_new
        if done:
            break
    return a, f


def flexible_stages(t: pl.DataFrame, y: np.ndarray, g: dict, a, key: np.ndarray | None) -> list[dict]:
    """Free step functions of binned (lambda, x, y, d) on log s - log P.

    The rms each leaves is the lowest any scale of those variables reaches at that
    bin size; the held-out rms (cells fitted on half the reflections, offsets refitted
    on the other half) shows how much of the in-sample gain is the cells' own noise.
    """
    target = y - g["polarisation"]
    refl = key if key is not None else np.zeros(len(y), dtype=np.int64)
    rng = np.random.default_rng(a.flexible_seed)
    half = rng.random(refl.max() + 1) < 0.5
    train = half[refl]
    lam, xs, ys, d = (t[c].to_numpy() for c in ("lam_mean", "x_cen", "y_cen", "d"))
    specs = {
        "free G(lambda) 100 bins + P": [(lam, 100)],
        "free G(lambda) 400 bins + P": [(lam, 400)],
        "free G(lambda, d) 40x20 + P": [(lam, 40), (d, 20)],
        "free G(lambda, x, y) 40x6x6 + P": [(lam, 40), (xs, 6), (ys, 6)],
        "free G(lambda, x, y, d) 20x6x6x10 + P": [(lam, 20), (xs, 6), (ys, 6), (d, 10)],
        "free G(lambda, x, y, d) 40x8x8x20 + P": [(lam, 40), (xs, 8), (ys, 8), (d, 20)],
    }
    rows = []
    for name, axes in specs.items():
        cell = np.zeros(len(y), dtype=np.int64)
        for v, n in axes:
            cell = cell * n + quantile_bins(v, n)
        _, cell = np.unique(cell, return_inverse=True)
        _, f = twoway(target, refl, cell)
        r_in = target - f[cell] - (np.bincount(refl, target - f[cell]) / np.bincount(refl))[refl]
        # held out: cells from the training half only, offsets refitted on the test half
        tr_r = np.unique(refl[train], return_inverse=True)[1]
        _, f_tr = twoway(target[train], tr_r, cell[train])
        seen = np.bincount(cell[train], minlength=cell.max() + 1) > 0
        te = ~train & seen[cell]
        te_r = np.unique(refl[te], return_inverse=True)[1]
        z = target[te] - f_tr[cell[te]]
        r_out = z - (np.bincount(te_r, z) / np.bincount(te_r))[te_r]
        rows.append({"dataset": a.dataset, "stage": name, "rms_resid": r_in.std(),
                     "frac_var_explained": 1 - r_in.var() / y.var(), "rms_resid_heldout": r_out.std(),
                     "n_cells": int(cell.max() + 1), "frac_heldout_scored": float(te.sum() / (~train).sum())})
    return rows


def attach_render(t: pl.DataFrame, shoebox_dir: Path, spectrum: Path, n_cells: float, n_domains: int,
                  max_refl: int | None, seed: int, oversample: int = 3, chunk: int = 32) -> pl.DataFrame:
    """Join the shoeboxes to the truth and add log_render: the log of the un-normalised spot
    nanoBragg renders on each shoebox's pixels with the true physics.

    The render is `NanoBraggProfileSurrogate._render` (gauss shape, wavelength integrated
    exactly) with the spectrum file on 1 mA knots, `n_cells` cells per axis, the shot's
    mosaic spread, `n_domains` domains and `oversample`^2 subpixels. The gauss form's
    exponent carries the product of the cell counts, so `n_cells` sets the spot width
    rather than the crystal size: 7 gives an sd of about 1.3e-3 per Angstrom (three
    pixels), while datsimx's 100 would give 1e-6, which no pixel grid samples. It carries the spectrum integrated over the
    spot's crossing, polarisation, solid angle and the Lorentz factor of the geometry, so
    its log is the partiality-and-geometry amplitude that a normalised profile discards.
    `max_refl` keeps that many Friedel-separate reflections at random, with all their
    observations, so a within-reflection fit stays valid.
    """
    import torch

    from integrator.model.distributions.nanobragg_profile import NanoBraggProfileSurrogate

    m = np.load(shoebox_dir / "metadata.npy", allow_pickle=True).item()
    m = {k: np.asarray(v.numpy() if hasattr(v, "numpy") else v) for k, v in m.items()}
    mt = pl.DataFrame({"row": np.arange(len(m["H"])), "image_num": np.rint(m["image_num"]).astype(np.int64),
                       "h": np.rint(m["H"]).astype(np.int64), "k": np.rint(m["K"]).astype(np.int64),
                       "l": np.rint(m["L"]).astype(np.int64)})
    shot_num = np.array([int(str(x).rsplit("_", 1)[-1]) for x in t["shot"].to_list()], dtype=np.int64)
    t = t.with_columns(pl.Series("shot_num", shot_num), pl.col("h", "k", "l").cast(pl.Int64))
    best = None
    for off in (0, -1, 1):
        j = t.with_columns((pl.col("shot_num") + off).alias("image_num")).join(mt, on=["image_num", "h", "k", "l"])
        if best is None or len(j) > len(best[1]):
            best = (off, j)
    off, t = best
    print(f"render: {len(t):,} truth rows matched to shoeboxes (image_num = shot + {off})")
    if max_refl is not None:
        g = t.select(pl.struct("ah", "ak", "al", "plus").rank("dense").alias("g"))["g"].to_numpy() - 1
        pick = np.random.default_rng(seed).permutation(g.max() + 1)[:max_refl]
        t = t.filter(pl.Series(np.isin(g, pick)))
        print(f"render: kept {len(t):,} observations of {min(max_refl, g.max() + 1):,} reflections")

    spec = pl.read_csv(spectrum)
    lam_f, s_f = spec["wavelength"].to_numpy(), spec["intensity"].to_numpy()
    phys = yaml.safe_load((shoebox_dir / "dataset.yaml").read_text())["physics"]
    lo, hi = float(phys["beam"]["lambda_min"]), float(phys["beam"]["lambda_max"])
    n_knots = int(round((hi - lo) / 0.001)) + 1
    knots = np.linspace(lo, hi, n_knots)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sur = NanoBraggProfileSurrogate(input_dim=1, output_dim=625, data_dir=str(shoebox_dir), shape="gauss",
                                    init_n_cells=n_cells, n_domains=n_domains, spectrum_knots=n_knots,
                                    residual="none", learn_globals=False, checkpoint=False,
                                    dtype="float64").to(dev)
    with torch.no_grad():
        sur.log_spectrum.copy_(torch.as_tensor(np.log(np.clip(np.interp(knots, lam_f, s_f), 1e-12, None))))
    from integrator.physics.nanobragg import render_shoeboxes_continuous, rotation_matrices

    rows = t["row"].to_numpy()
    out = np.empty(len(rows))
    dt = torch.float64
    rot = rotation_matrices(sur._axes.to(dt), sur._frac.to(dt) * sur.mosaic_rad.to(dt))
    ys, xs = torch.meshgrid(torch.arange(25, dtype=dt, device=dev), torch.arange(25, dtype=dt, device=dev),
                            indexing="ij")
    with torch.no_grad():
        for s in range(0, len(rows), chunk):
            r = rows[s:s + chunk]
            f = lambda k: torch.as_tensor(m[k][r].astype(np.float64), device=dev)  # noqa: E731
            A = sur._A[sur._image_index(f("image_num"))].to(dt)
            hkl = torch.stack([f("H"), f("K"), f("L")], -1).round()
            fpix = f("bbox.0").reshape(-1, 1) + xs.reshape(1, -1)
            spix = f("bbox.2").reshape(-1, 1) + ys.reshape(1, -1)
            img = render_shoeboxes_continuous(fpix, spix, sur._detector(dt), sur._s0.to(dt), sur.spectrum, rot,
                                              torch.einsum("bij,bj->bi", A, hkl), sur.n_cells.to(dt),
                                              kahn=sur.kahn, polar_vector=sur._e_vec.to(dt),
                                              oversample=oversample)
            out[s:s + chunk] = img.sum(-1).cpu().numpy()
    bad = ~(out > 0)
    if bad.any():
        print(f"render: {bad.sum()} shoeboxes render to zero and are dropped")
    return t.with_columns(pl.Series("log_render", np.log(np.where(bad, np.nan, out)))).filter(~pl.Series(bad))


def join_rb_obs(t: pl.DataFrame, path: Path) -> pl.DataFrame:
    """The rb per-observation table joined to the truth on (shot, H, K, L).

    The shot is image_num or image_num + 1, whichever joins more rows; |lambda -
    lam_mean| on the joined rows is printed as a check.
    """
    o = pl.read_csv(path)
    tt = t.with_columns(shot_n=pl.col("shot").str.split("_").list.last().cast(pl.Int64),
                        h=pl.col("h").cast(pl.Int64), k=pl.col("k").cast(pl.Int64), l=pl.col("l").cast(pl.Int64))
    best = None
    for off in (0, 1):
        oo = o.with_columns(shot_n=pl.col("image_num").round().cast(pl.Int64) + off,
                            h=pl.col("H").round().cast(pl.Int64), k=pl.col("K").round().cast(pl.Int64),
                            l=pl.col("L").round().cast(pl.Int64))
        j = oo.join(tt, on=["shot_n", "h", "k", "l"], how="inner")
        if best is None or len(j) > len(best[1]):
            best = (off, j)
    off, j = best
    dlam = (j["wavelength"] - j["lam_mean"]).abs()
    print(f"rb obs: {len(o):,} rows, {len(j):,} joined to the truth (shot = image_num + {off}); "
          f"|lambda - lam_mean| median {dlam.median():.5f} A, p95 {dlam.quantile(0.95):.5f} A")
    return j


def covariate_rows(j: pl.DataFrame, dataset: str, capture: Path | None) -> list[dict]:
    """Which per-observation covariate the rb fit error e_J = log J - log I_true follows.

    Covariates: mixed_0p25 from the truth table and, with `capture` (window_capture.py
    --shoebox-metadata, joined on refl_id), log capture_box and foreign_box, and with a
    `--masks` file also foreign_valid_listed and foreign_valid_unlisted. For each, at
    lower cuts of I_true, the correlation with e_J within reflections (means removed)
    and between reflections (per-reflection means, 1/d^2 trend removed), and the rms of
    the between-reflection e_J before and after regressing out all covariates jointly.
    """
    jj = j.filter(pl.col("J") > 0)
    covs = ["mixed_0p25"]
    if capture is not None:
        c = pl.read_csv(capture)
        # window_capture.py --masks adds the foreign photons on the valid pixels, split by owner
        masked = [k for k in ("foreign_valid_listed", "foreign_valid_unlisted") if k in c.columns]
        c = c.select(pl.col("refl_id").cast(pl.Int64), "capture_box", "foreign_box", *masked)
        jj = jj.with_columns(refl_id=pl.col("refl_ids").round().cast(pl.Int64)).join(c, on="refl_id", how="inner")
        jj = jj.filter(pl.col("capture_box") > 0).with_columns(log_capture=pl.col("capture_box").log())
        covs += ["log_capture", "foreign_box", *masked]
        print(f"capture: {len(jj):,} observations joined")
    jj = jj.with_columns(e_j=pl.col("J").log() - pl.col("i_true").log())
    rows = []
    for cut in (30.0, 300.0):
        # within reflections
        w = jj.filter(pl.col("i_true") >= cut)
        g = np.unique(w["asu_id"].to_numpy(), return_inverse=True)[1]
        cnt = np.bincount(g)
        keep = cnt[g] > 1
        w, g = w.filter(pl.Series(keep)), np.unique(g[keep], return_inverse=True)[1]
        cnt = np.bincount(g)

        def dm(v, g=g, cnt=cnt):
            return v - (np.bincount(g, v) / cnt)[g]

        ej = dm(w["e_j"].to_numpy())
        r = {"dataset": dataset, "stage": f"rb e_J covariates within reflections, I_true >= {cut:g}",
             "rms_resid": float(ej.std()), "frac_var_explained": float("nan"), "n_obs": len(w)}
        X = []
        for cv in covs:
            x = dm(w[cv].to_numpy().astype(float))
            X.append(x)
            r[f"cc_e_J_vs_{cv}"] = float(np.corrcoef(ej, x)[0, 1])
        _, res = fit(ej, X)
        r["rms_e_J_after_covariates"] = float(res.std())
        rows.append(r)
        # between reflections
        per = jj.group_by("asu_id").agg(pl.col("e_j").mean(), pl.col("i_true").mean().alias("im"),
                                        pl.col("d").first(), *[pl.col(cv).mean() for cv in covs])
        per = per.filter(pl.col("im") >= cut)
        T = np.column_stack([np.ones(len(per)), 1.0 / per["d"].to_numpy() ** 2])

        def detrend(v, T=T):
            beta, *_ = np.linalg.lstsq(T, v, rcond=None)
            return v - T @ beta

        mj = detrend(per["e_j"].to_numpy())
        r = {"dataset": dataset, "stage": f"rb e_J covariates between reflections, mean I_true >= {cut:g}",
             "rms_resid": float(mj.std()), "frac_var_explained": float("nan"), "n_reflections": len(per)}
        X = []
        for cv in covs:
            x = detrend(per[cv].to_numpy().astype(float))
            X.append(x)
            r[f"cc_e_J_vs_{cv}"] = float(np.corrcoef(mj, x)[0, 1])
        beta, res = fit(mj, X)
        r.update({f"coef_{cv}": float(b) for cv, b in zip(covs, beta[1:], strict=True)})
        r["rms_e_J_after_covariates"] = float(res.std())
        rows.append(r)
    return rows


def rb_obs_stages(t: pl.DataFrame, path: Path, dataset: str, capture: Path | None = None) -> list[dict]:
    """The rb export's per-observation fit against the truth, within reflections.

    Joined on (shot, H, K, L); the shot is image_num or image_num + 1, whichever joins
    more rows, and |lambda - lam_mean| on the joined rows is printed as a check. With
    each reflection's mean removed over the joined observations of J > 0,

        e_s = log s_model - log s_true      the model scale's error
        e_J = log J - log I_true            the observation fit's error (gain drops out)
        e_J - e_s = log y, demeaned         the mates' scatter, which eta sees

    per lower cut of I_true: rms of each, their correlation and the slope of e_J on e_s.
    """
    j = join_rb_obs(t, path)
    rows = []
    for cut in (1.0, 30.0, 100.0, 300.0):
        jj = j.filter((pl.col("J") > 0) & (pl.col("i_true") >= cut))
        g = jj.select(pl.struct("ah", "ak", "al", "plus").rank("dense"))[:, 0].to_numpy() - 1
        cnt = np.bincount(g)
        keep = cnt[g] > 1
        jj, g = jj.filter(pl.Series(keep)), np.unique(g[keep], return_inverse=True)[1]
        cnt = np.bincount(g)

        def dm(v, g=g, cnt=cnt):
            return v - (np.bincount(g, v) / cnt)[g]

        # the mates' chi^2 per observation about the merged value, statistical and
        # with eta: n_h / (n_h - 1) (y - x_h)^2 / v, n_h the reflection's count in the table
        n_h = jj.group_by("asu_id").len().rename({"len": "n_h"})
        jn = jj.join(n_h, on="asu_id", how="left")
        corr = (jn["n_h"] / (jn["n_h"] - 1)).to_numpy()
        dev2 = ((jn["y"] - jn["x_h"]) ** 2).to_numpy()
        chi2_stat = float(np.mean(corr * dev2 / jn["v_stat"].to_numpy()))
        chi2_full = float(np.mean(corr * dev2 / jn["v"].to_numpy()))
        e_s = dm(np.log(jj["scale"].to_numpy())) - dm(jj["log_s"].to_numpy())
        e_j = dm(np.log(jj["J"].to_numpy())) - dm(np.log(jj["i_true"].to_numpy()))
        rows.append({"dataset": dataset, "stage": f"rb obs, I_true >= {cut:g}", "rms_resid": e_s.std(),
                     "frac_var_explained": float("nan"),
                     "n_obs": len(jj), "rms_e_J": e_j.std(), "rms_e_J_minus_e_s": (e_j - e_s).std(),
                     "cc_e_J_vs_e_s": float(np.corrcoef(e_j, e_s)[0, 1]),
                     "slope_e_J_on_e_s": float((e_j * e_s).sum() / (e_s * e_s).sum()),
                     "rms_rel_y_about_x_h": float(np.sqrt(np.mean(dev2 / np.maximum(jn["x_h"].to_numpy(), 1e-9) ** 2))),
                     "chi2_mates_stat": chi2_stat, "chi2_mates_with_eta": chi2_full})
    # Between reflections: the part of the error every mate shares, invisible to their
    # scatter. Per reflection (asu_id), over its joined observations with J > 0, the
    # means of log J - log I_true (fit) and log s_model - log s_true (scale); their
    # difference is log x_h - log |F_true|^2 up to the merge's weighting. A linear trend
    # in 1/d^2 (the overall k and B, a gauge) is removed from each before the rms;
    # rel_sigma_h = sigma_h / x_h from the table's v.
    jp = j.filter(pl.col("J") > 0).with_columns(
        e_j=pl.col("J").log() - pl.col("i_true").log(), e_s=pl.col("scale").log() - pl.col("log_s"))
    per = jp.group_by("asu_id").agg(
        pl.col("e_j").mean(), pl.col("e_s").mean(), pl.col("i_true").mean().alias("i_true_mean"),
        pl.col("d").first(), pl.col("x_h").first(), (1.0 / pl.col("v")).sum().alias("w"), pl.len().alias("n"))
    per = per.filter((pl.col("x_h") > 0) & (pl.col("w") > 0))
    X = np.column_stack([np.ones(len(per)), 1.0 / per["d"].to_numpy() ** 2])

    def detrend(v):
        beta, *_ = np.linalg.lstsq(X, v, rcond=None)
        return v - X @ beta

    mj, ms = detrend(per["e_j"].to_numpy()), detrend(per["e_s"].to_numpy())
    tot = mj - ms
    rel_sig = 1.0 / np.sqrt(per["w"].to_numpy()) / per["x_h"].to_numpy()
    im = per["i_true_mean"].to_numpy()
    for cut in (30.0, 100.0, 300.0, 1000.0):
        k = im >= cut
        if k.sum() < 10:
            continue
        rows.append({"dataset": dataset, "stage": f"rb between reflections, mean I_true >= {cut:g}",
                     "rms_resid": float(ms[k].std()), "frac_var_explained": float("nan"),
                     "n_reflections": int(k.sum()), "rms_e_J": float(mj[k].std()),
                     "rms_e_J_minus_e_s": float(tot[k].std()),
                     "cc_e_J_vs_e_s": float(np.corrcoef(mj[k], ms[k])[0, 1]),
                     "rms_rel_sigma_h": float(np.sqrt(np.mean(rel_sig[k] ** 2))),
                     "rms_e_J_minus_e_s_over_rel_sigma_h": float(np.sqrt(np.mean((tot[k] / rel_sig[k]) ** 2)))})
    if "mixed_0p25" in j.columns:
        rows += covariate_rows(j, dataset, capture)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--truth-table", type=Path, required=True)
    ap.add_argument("--truth-mtz", type=Path, required=True)
    ap.add_argument("--spectrum", type=Path, required=True)
    ap.add_argument("--physics", type=Path, required=True, help="the shoebox set's physics.yaml (detector, beam)")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--min-itrue", type=float, default=1.0)
    ap.add_argument("--checkpoint", type=Path, default=None, help="a merging run's checkpoint with a LaueSpectralScale")
    ap.add_argument("--run-dir", type=Path, default=None,
                    help="score ANY trained scale: rebuild the run's model from its config_log.yaml, load "
                         "the checkpoint (--checkpoint, default the last), and evaluate its own _get_scale "
                         "on the truth table's lambda, detector position and d")
    ap.add_argument("--lambda-range", type=float, nargs=2, default=None, help="the scale's lambda_min, lambda_max")
    ap.add_argument("--model-polarisation", type=float, nargs=4, default=None,
                    metavar=("FRACTION", "E_AXIS_DEG", "BEAM_X", "BEAM_Y"),
                    help="the checkpoint's scale is LaueKnownPhysicsScale with this polarisation: "
                         "its log P is added to the learned log G before scoring")
    ap.add_argument("--flexible", action="store_true",
                    help="also fit log s - log P as a free step function of quantile bins of lambda, of "
                         "(lambda, d), of (lambda, x, y) and of (lambda, x, y, d), jointly with one "
                         "offset per reflection when --within-reflection; each fitted on half the "
                         "reflections and scored on the other half (rms_resid_heldout)")
    ap.add_argument("--flexible-seed", type=int, default=0)
    ap.add_argument("--capture", type=Path, default=None,
                    help="with --rb-obs: window_capture.py --shoebox-metadata output, whose capture_box and "
                         "foreign_box are correlated with the rb fit error beside mixed_0p25")
    ap.add_argument("--restrict-to-rb-obs", action="store_true",
                    help="decompose only the truth observations that are in --rb-obs, i.e. the shoeboxes "
                         "the model trained on, instead of every observation of the truth table")
    ap.add_argument("--rb-obs", type=Path, default=None,
                    help="a merged rb export's per-observation table (pred.py --write-merged-rb-obs): "
                         "its scale and its observation fits J scored against the truth within "
                         "reflections (rms_resid is then the scale's error, rms_e_J the fit's)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--within-reflection", action="store_true",
                    help="subtract each reflection's mean (Friedel-separate) from log s and from every "
                         "term first: the variance a merging scale has to explain, since a factor that "
                         "depends only on h is absorbed by the merged I_h")
    ap.add_argument("--render-amplitude", type=Path, default=None,
                    help="a shoebox directory with a physics block: render each observation's un-normalised "
                         "spot with the true physics and add its log sum as a term (attach_render)")
    ap.add_argument("--render-n-cells", type=float, default=7.0,
                    help="cells per axis of the gauss render; sets the spot width (see attach_render)")
    ap.add_argument("--render-oversample", type=int, default=3, help="subpixels per pixel edge")
    ap.add_argument("--render-domains", type=int, default=100, help="mosaic domains (datsimx --mosDoms)")
    ap.add_argument("--render-max-refl", type=int, default=None,
                    help="render the observations of this many reflections chosen at random")
    ap.add_argument("--render-seed", type=int, default=0)
    a = ap.parse_args()

    phys = yaml.safe_load(a.physics.read_text())
    t = load_observations(a.truth_table, a.truth_mtz, a.min_itrue)
    if a.render_amplitude is not None:
        t = attach_render(t, a.render_amplitude, a.spectrum, a.render_n_cells, a.render_domains,
                          a.render_max_refl, a.render_seed, a.render_oversample)
    if a.restrict_to_rb_obs:
        if a.rb_obs is None:
            raise SystemExit("--restrict-to-rb-obs needs --rb-obs")
        ids = join_rb_obs(t, a.rb_obs).select("shot", "h", "k", "l")
        t = t.join(ids.with_columns(pl.col("h", "k", "l").cast(t.schema["h"])), on=["shot", "h", "k", "l"],
                   how="semi")
        print(f"restricted to the {len(t):,} truth observations that are in the rb table")
    y = t["log_s"].to_numpy()
    shot = t["shot"].to_numpy()
    _, shot_idx = np.unique(shot, return_inverse=True)
    onehot = np.eye(shot_idx.max() + 1)[shot_idx][:, 1:]
    demean = None
    if a.within_reflection:
        key = t.select(pl.struct("ah", "ak", "al", "plus").rank("dense").alias("g"))["g"].to_numpy() - 1
        cnt = np.bincount(key)
        keep = cnt[key] > 1
        t, key, onehot, shot_idx = t.filter(pl.Series(keep)), key[keep], onehot[keep], shot_idx[keep]
        _, key = np.unique(key, return_inverse=True)
        cnt = np.bincount(key)

        def demean(v):
            v = np.asarray(v, dtype=float)
            if v.ndim == 1:
                return v - (np.bincount(key, v) / cnt)[key]
            return np.column_stack([demean(c) for c in v.T])

        y = demean(t["log_s"].to_numpy())
        onehot = demean(onehot)
    print(f"{len(t):,} observations with i_true >= {a.min_itrue}"
          + (" in reflections seen more than once, reflection means removed" if demean else "")
          + f"; sd(log s) {y.std():.3f}")

    best = None
    for axis in ("as_given", "swapped"):
        g = geometry(t, phys, a.spectrum, axis)
        if demean is not None:
            g = {k: demean(v) for k, v in g.items()}
        _, r = fit(y, [g["spectrum"], g["lambda"], g["lorentz"], g["polarisation"]])
        if best is None or r.std() < best[1]:
            best = (axis, r.std(), g)
    axis, _, g = best
    print(f"polarisation axis: {axis}")

    stages = [
        ("none", []),
        ("spectrum", ["spectrum"]),
        ("+lambda", ["spectrum", "lambda"]),
        ("+lorentz", ["spectrum", "lambda", "lorentz"]),
        ("+polarisation", ["spectrum", "lambda", "lorentz", "polarisation"]),
        ("+solid_angle", ["spectrum", "lambda", "lorentz", "polarisation", "solid_angle"]),
    ]
    rows = []
    for name, terms in stages:
        beta, r = fit(y, [g[k] for k in terms])
        coefs = dict(zip(terms, beta[1:], strict=True))
        rows.append({"dataset": a.dataset, "stage": name, "rms_resid": r.std(),
                     "frac_var_explained": 1 - r.var() / y.var(), **{f"exp_{k}": v for k, v in coefs.items()}})
    phys_terms = [g[k] for k in ("spectrum", "lambda", "lorentz", "polarisation", "solid_angle")]
    beta, r = fit(y, phys_terms + [onehot])
    rows.append({"dataset": a.dataset, "stage": "+image", "rms_resid": r.std(), "frac_var_explained": 1 - r.var() / y.var()})
    beta, r = fit(y, phys_terms + [onehot] + poly3(g))
    rows.append({"dataset": a.dataset, "stage": "+residual(x,y,d)", "rms_resid": r.std(),
                 "frac_var_explained": 1 - r.var() / y.var()})

    if a.render_amplitude is not None:
        lr = t["log_render"].to_numpy()
        if demean is not None:
            lr = demean(lr)
        r = y - lr - (y - lr).mean()
        rows.append({"dataset": a.dataset, "stage": "render (exponent 1)", "rms_resid": r.std(),
                     "frac_var_explained": 1 - r.var() / y.var()})
        for name, cols in (("render", [lr]), ("physical + render", phys_terms + [lr]),
                           ("physical + render + image", phys_terms + [lr, onehot])):
            beta, r = fit(y, cols)
            i_render = 1 if name == "render" else 1 + len(phys_terms)
            rows.append({"dataset": a.dataset, "stage": name, "rms_resid": r.std(),
                         "frac_var_explained": 1 - r.var() / y.var(), "exp_render": beta[i_render]})
    if a.flexible:
        rows += flexible_stages(t, y, g, a, key if demean is not None else None)
    if a.rb_obs is not None:
        rows += rb_obs_stages(t, a.rb_obs, a.dataset, a.capture)

    if a.run_dir is not None:
        import glob

        import torch
        import yaml as _yaml

        from integrator.utils.factory_utils import construct_integrator

        cfg = _yaml.safe_load((a.run_dir / "config_log.yaml").read_text())
        ck = a.checkpoint or sorted(glob.glob(str(a.run_dir / "files" / "checkpoints" / "epoch=*.ckpt")))[-1]
        model = construct_integrator(cfg, skip_warmstart=True)
        sd = torch.load(ck, map_location="cpu", weights_only=False)["state_dict"]
        model.load_state_dict(sd, strict=False)
        model.eval()
        f32 = lambda col: torch.as_tensor(t[col].to_numpy().copy(), dtype=torch.float32)  # noqa: E731
        shot_num = torch.as_tensor(
            np.array([int(str(x).rsplit("_", 1)[-1]) - 1 for x in t["shot"].to_list()]), dtype=torch.float32)
        meta = {"wavelength": f32("lam_mean"), "xyzcal.px.0": f32("x_cen"), "xyzcal.px.1": f32("y_cen"),
                "d": f32("d"), "image_num": shot_num, "xyzcal.px.2": torch.zeros(len(t))}
        with torch.no_grad():
            log_g = np.log(np.clip(model._get_scale(meta, torch.device("cpu")).double().numpy(), 1e-30, None))
        if demean is not None:
            log_g = demean(log_g)
        dev = (log_g - log_g.mean()) - (y - y.mean())
        rows.append({"dataset": a.dataset, "stage": f"model scale ({type(model.scale_fn).__name__})",
                     "rms_resid": dev.std(), "frac_var_explained": 1 - dev.var() / y.var(),
                     "cc_learned_vs_true": float(np.corrcoef(log_g, y)[0, 1])})
    elif a.checkpoint is not None:
        import torch

        from integrator.model.loss.learned_spectrum import ChebyshevSpectrum

        sd = torch.load(a.checkpoint, map_location="cpu", weights_only=False)["state_dict"]
        c = sd["scale_fn.spectrum.c"]
        lo, hi = a.lambda_range
        spec = ChebyshevSpectrum(degree=len(c) - 1, lambda_min=lo, lambda_max=hi)
        with torch.no_grad():
            spec.c.copy_(c)
            log_g = spec.get_log_G(torch.as_tensor(t["lam_mean"].to_numpy().copy(), dtype=torch.float32)).numpy()
        if a.model_polarisation is not None:
            # the whole saved scale -- spectrum range, clamp, polarisation buffers --
            # so a spectrum rebuilt on a file's range is evaluated as it trained
            from integrator.model.scaling.chebyshev_scale import (
                LaueKnownPhysicsScale,
            )

            f, ax, bx, by = a.model_polarisation
            k = LaueKnownPhysicsScale(polarisation_fraction=f, e_axis_deg=ax, beam_center=[bx, by],
                                      lambda_min=lo, lambda_max=hi, degree=len(c) - 1)
            k.load_state_dict({key[len("scale_fn."):]: v for key, v in sd.items()
                               if key.startswith("scale_fn.")}, strict=False)
            v = lambda col: torch.as_tensor(t[col].to_numpy().copy(), dtype=torch.float32)  # noqa: E731
            with torch.no_grad():
                log_g = (k.log_G(v("lam_mean"))
                         + k.log_polarisation(v("lam_mean"), v("x_cen"), v("y_cen"), v("d"))).numpy()
        if demean is not None:
            log_g = demean(log_g)
        dev = (log_g - log_g.mean()) - (y - y.mean())
        rows.append({"dataset": a.dataset, "stage": "learned G(lambda)", "rms_resid": dev.std(),
                     "frac_var_explained": 1 - dev.var() / y.var(),
                     "cc_learned_vs_true": float(np.corrcoef(log_g, y)[0, 1]),
                     "cc_learned_vs_spectrum": float(np.corrcoef(log_g, g["spectrum"])[0, 1])})

    cols = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("dataset", "stage", "rms_resid", "frac_var_explained"), k))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    for r in rows:
        ex = " ".join(f"{k[4:]} {v:+.2f}" for k, v in r.items() if k.startswith("exp_"))
        extra = " ".join(f"{k} {v:.3f}" for k, v in r.items()
                         if k.startswith(("cc_", "coef_", "rms_resid_", "rms_e_", "rms_rel_", "slope_", "chi2_")))
        print(f"{r['stage']:20s} rms {r['rms_resid']:.4f}  explained {r['frac_var_explained']:.3f}  {ex} {extra}")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
