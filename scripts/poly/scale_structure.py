"""Which physical structure a per-observation Laue scale follows: per image, wavelength, polarization, detector, image x detector.

Reads `anomalous_eda.py obs --write-matched --matched-extra` tables (one per arm: our scale `scale` beside careless's
`Scale` on the same observations) and fits, to log scale, an additive model in blocks

    log s_i = r_{h(i)} + g_{img(i)} + w(lambda_i) + a c2_i + b s2_i + D(x_i, y_i) + A_{img(i)}(x_i, y_i) + resid

by backfitting (each block's group means of the partial residual, in turn, to convergence):

    r   per Friedel-separate reflection (asu_id): the factor a merge absorbs, so it is always in the model and every
        fraction below is of the WITHIN-reflection variance of log s;
    g   per image (the lawless/AIMLESS rotation scale, ps);
    w   per 0.005 A of wavelength (spectrum and the lambda^2 of the Laue Lorentz factor 2 lambda^2 d^2; the d^2 is a
        per-reflection factor and lies in r);
    a,b polarization, linear in c2 = (sin 2theta cos phi)^2 and s2 = (sin 2theta sin phi)^2, 2theta from
        sin theta = lambda / 2d and phi the azimuth about --beam-center;
    D   detector position, --det-bins x --det-bins on xyzcal.px (detector response, the image-averaged absorption);
    A   image x detector position, --abs-bins x --abs-bins per image (absorption, which turns with the crystal).

Per arm and per scale it writes rows (arm, scale, model, r2_within, sd_resid) for nested models
R, R+g, R+w, R+pol, R+D, R+g+w, R+g+w+pol, R+g+w+pol+D, R+g+w+pol+D+A, and, from the full fit, the components
themselves (--components): per-image g, w(lambda), the detector map and the polarization coefficients, for each
scale, so ours and careless's can be compared term by term.

    python scripts/poly/scale_structure.py --matched enc=$V/matched_enc.csv gig=$V/matched_gig.csv \\
        --out $V/scale_structure.csv --components $V/scale_components
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import polars as pl


def codes(x: np.ndarray) -> tuple[np.ndarray, int]:
    _, inv = np.unique(x, return_inverse=True)
    return inv.ravel(), int(inv.max()) + 1


def group_fit(res: np.ndarray, g: np.ndarray, n: int, w: np.ndarray | None = None) -> np.ndarray:
    if w is None:
        return np.bincount(g, weights=res, minlength=n) / np.maximum(np.bincount(g, minlength=n), 1)
    return np.bincount(g, weights=w * res, minlength=n) / np.maximum(np.bincount(g, weights=w, minlength=n), 1)


def backfit(y: np.ndarray, groups: dict, covs: np.ndarray | None, iters: int = 60, tol: float = 1e-7,
            w: np.ndarray | None = None):
    """Additive model y = sum_k f_k[group_k] + covs @ beta, by backfitting. Returns (fitted, coefficients).

    `w` (0/1) marks the observations the fit may use; the fitted values are returned for all of them, so a
    held-out observation's residual is scored against groups estimated without it.
    """
    coef = {k: np.zeros(n) for k, (_, n) in groups.items()}
    beta = np.zeros(0 if covs is None else covs.shape[1])
    fit = np.zeros_like(y)
    prev = np.inf
    for _ in range(iters):
        for k, (g, n) in groups.items():
            old = coef[k][g]
            coef[k] = group_fit(y - fit + old, g, n, w)  # group means of the residual with block k left out
            fit = fit - old + coef[k][g]
        if covs is not None:
            old = covs @ beta
            sel = slice(None) if w is None else w > 0
            beta = np.linalg.lstsq(covs[sel], (y - fit + old)[sel], rcond=None)[0]
            fit = fit - old + covs @ beta
        rss = float(np.mean((y - fit) ** 2 if w is None else w * (y - fit) ** 2))
        if prev - rss < tol * max(rss, 1e-12):
            break
        prev = rss
    return fit, coef, beta


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--matched", nargs="+", required=True, metavar="ARM=CSV")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--components", type=Path, default=None, help="directory for the full fit's components")
    ap.add_argument("--beam-center", type=float, nargs=2, default=[1990.3078185435238, 1972.797095353857])
    ap.add_argument("--det-bins", type=int, default=24)
    ap.add_argument("--abs-bins", type=int, default=4)
    ap.add_argument("--lambda-step", type=float, default=0.005)
    ap.add_argument("--holdout", type=float, default=0.0,
                    help="fraction of observations left out of every fit and scored as sd_resid_holdout, so a "
                         "fine grid's gain can be told from overfitting (0, the default, fits on all)")
    ap.add_argument("--full-only", action="store_true", help="fit only R and the full model")
    ap.add_argument("--write-fit", type=Path, default=None,
                    help="directory: per scale, fit_<label>.csv with refl_ids, the full model's structured part "
                         "exp(g + w + pol + D + A) as scale_fit (the per-reflection term r is left out: it differs "
                         "between Friedel mates and is not a function of the metadata), and w_term = w(lambda)")
    a = ap.parse_args()
    if a.components:
        a.components.mkdir(parents=True, exist_ok=True)

    rows = []
    done_careless = False
    for spec in a.matched:
        arm, path = spec.split("=", 1)
        t = pl.read_csv(path, columns=["refl_ids", "asu_id", "img", "d", "wavelength", "xyzcal_px_0", "xyzcal_px_1", "scale",
                                       "Scale"])
        t = t.filter((pl.col("scale") > 0) & (pl.col("Scale") > 0))
        lam, d = t["wavelength"].to_numpy(), t["d"].to_numpy()
        x, y = t["xyzcal_px_0"].to_numpy(), t["xyzcal_px_1"].to_numpy()
        tth = 2 * np.arcsin(np.clip(lam / (2 * d), 0, 1))
        phi = np.arctan2(y - a.beam_center[1], x - a.beam_center[0])
        covs = np.c_[(np.sin(tth) * np.cos(phi)) ** 2, (np.sin(tth) * np.sin(phi)) ** 2]
        covs = covs - covs.mean(0)
        r, nr = codes(t["asu_id"].to_numpy())
        im, ni = codes(t["img"].to_numpy())
        lb, nl = codes(np.floor(lam / a.lambda_step).astype(np.int64))
        bx = np.clip(((x - x.min()) / (np.ptp(x) + 1e-9) * a.det_bins).astype(int), 0, a.det_bins - 1)
        by = np.clip(((y - y.min()) / (np.ptp(y) + 1e-9) * a.det_bins).astype(int), 0, a.det_bins - 1)
        db, nd = codes(bx * a.det_bins + by)
        ax_ = np.clip(((x - x.min()) / (np.ptp(x) + 1e-9) * a.abs_bins).astype(int), 0, a.abs_bins - 1)
        ay_ = np.clip(((y - y.min()) / (np.ptp(y) + 1e-9) * a.abs_bins).astype(int), 0, a.abs_bins - 1)
        ab, na = codes(t["img"].to_numpy().astype(np.int64) * a.abs_bins ** 2 + ax_ * a.abs_bins + ay_)
        blocks = {"R": (r, nr), "g": (im, ni), "w": (lb, nl), "D": (db, nd), "A": (ab, na)}
        models = [("R",), ("R", "g"), ("R", "w"), ("R", "pol"), ("R", "D"), ("R", "g", "w"), ("R", "g", "w", "pol"),
                  ("R", "g", "w", "pol", "D"), ("R", "g", "w", "pol", "D", "A")]
        if a.full_only:
            models = [models[0], models[-1]]
        wt = None
        if a.holdout > 0:
            wt = (np.random.default_rng(0).random(len(lam)) >= a.holdout).astype(float)
        ho = None if wt is None else wt == 0
        for col, label in (("scale", arm), ("Scale", "careless")):
            if col == "Scale" and done_careless:
                continue
            v = np.log(t[col].to_numpy())
            base = None
            for m in models:
                groups = {k: blocks[k] for k in m if k != "pol"}
                fit, coef, beta = backfit(v, groups, covs if "pol" in m else None, w=wt)
                res = v - fit
                if m == ("R",):
                    base = float(np.var(res))
                    base_ho = None if ho is None else float(np.var(res[ho]))
                rows.append({"arm": arm, "scale": label, "model": "+".join(m), "n_obs": len(v),
                             "var_within": base, "r2_within": 1 - float(np.var(res)) / base,
                             "sd_resid": float(np.std(res)),
                             "abs_bins": a.abs_bins,
                             "sd_resid_holdout": None if ho is None else float(np.std(res[ho])),
                             "r2_within_holdout": None if ho is None else 1 - float(np.var(res[ho])) / base_ho,
                             "pol_c2": float(beta[0]) if len(beta) else None,
                             "pol_s2": float(beta[1]) if len(beta) else None})
                print(f"{label:10s} {'+'.join(m):18s} r2_within {rows[-1]['r2_within']:.3f}  sd_resid "
                      f"{rows[-1]['sd_resid']:.3f}"
                      + ("" if ho is None else f"  held-out sd {rows[-1]['sd_resid_holdout']:.3f} r2 "
                                               f"{rows[-1]['r2_within_holdout']:.3f}") + (f"  pol c2 {beta[0]:+.3f} s2 {beta[1]:+.3f}" if len(beta)
                                                         else ""), flush=True)
            if a.write_fit:
                a.write_fit.mkdir(parents=True, exist_ok=True)
                structured = fit - coef["R"][r]
                pl.DataFrame({"refl_ids": t["refl_ids"].to_numpy(), "scale_fit": np.exp(structured),
                              "w_term": coef["w"][lb]}).write_csv(a.write_fit / f"fit_{label}.csv")
            if a.components:
                img_ids = np.unique(t["img"].to_numpy())
                lam_ids = np.unique(np.floor(lam / a.lambda_step).astype(np.int64))
                det_ids = np.unique(bx * a.det_bins + by)
                pl.DataFrame({"img": img_ids, "g": coef["g"] - coef["g"].mean()}).write_csv(
                    a.components / f"image_{label}.csv")
                pl.DataFrame({"lambda": (lam_ids + 0.5) * a.lambda_step, "w": coef["w"] - coef["w"].mean(),
                              "n": np.bincount(lb, minlength=nl)}).write_csv(a.components / f"lambda_{label}.csv")
                pl.DataFrame({"bx": det_ids // a.det_bins, "by": det_ids % a.det_bins,
                              "D": coef["D"] - coef["D"].mean(), "n": np.bincount(db, minlength=nd)}).write_csv(
                    a.components / f"detector_{label}.csv")
            if col == "Scale":
                done_careless = True
    out = pl.DataFrame(rows)
    out.write_csv(a.out)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
