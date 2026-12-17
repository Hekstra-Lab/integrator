"""The resolution dependence of the per-reflection scale level on hewl_1118: ours, careless's, and what correcting it does.

Reads the tables of `scripts/figures/tidy_resolution_curve.py` from --src. Every merge is the prior-free
inverse-variance merge of our J by one scale, so the merges differ only in the scale.

Figure `resolution_curve_<dataset>`, four panels:

1. per shell, log mean I minus log mean |F_calc|^2, with its least-squares line in 1/d^2 over d < 3.4 A removed (an
   overall scale and B, which refinement absorbs), for our scale, careless's, and ours times careless's cubic-in-1/d^2 trend.
   Dashed: our merge divided by d^2, with the same line removed. Shaded: d > 3.4 A, where |F_calc|^2 lacks bulk
   solvent and the comparison is not clean. The power p of d fitted to each curve over d < 3.4 A,
   y = a + b/d^2 + p ln d, is in the legend.
2. per Friedel pair, log(Scale_careless / s_ours) averaged over the pair's observations, with its line in 1/d^2
   removed: 2-D histogram, the median per 0.01 A^-2, and the part of each scale outside its own structured fit
   (image, wavelength, polarization, detector, image x detector), whose difference is the median.
3. log mean of our merge's posterior I_h and of the inverse-variance mean of J/s by shell, beside the learned
   Wilson mean G exp(-B / (2 d^2)) of the same run: how far the prior is from pinning the shell means.
4. R-free against mean anomalous peak height for each refined merge, F (filled) and I (open).

    uv run --with-editable /Users/luis/master/software/figtex \\
        python scripts/figures/fig_resolution_curve.py --src docs/figures/data/resolution_curve_1118
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import figstyle  # noqa: E402

OUT = ROOT / "docs" / "figures" / "cmp"
D_CLEAN = 3.4  # A; above this |F_calc|^2 without bulk solvent is not a fair reference
LABELS = {
    "ours": "our scale",
    "careless_scale": "careless's scale",
    "ours_x_careless_trend": "ours x careless's trend",
    "ours_x_careless_level": "ours x careless's per-pair level",
    "ours_x_careless_level_detrended": "ours x careless's level, trend removed",
}


def detrend(x: np.ndarray, y: np.ndarray, sel: np.ndarray | None = None) -> np.ndarray:
    sel = np.ones_like(x, bool) if sel is None else sel
    return y - np.polyval(np.polyfit(x[sel], y[sel], 1), x)


def power_of_d(x: np.ndarray, y: np.ndarray, sel: np.ndarray) -> float:
    """p in y = a + b x + p ln d, x = 1/d^2, so ln d = -ln(x) / 2."""
    a = np.c_[np.ones(sel.sum()), x[sel], -0.5 * np.log(x[sel])]
    return float(np.linalg.lstsq(a, y[sel], rcond=None)[0][2])


def shells_panel(ax, s: pl.DataFrame, pal: dict) -> None:
    for m in ("ours", "careless_scale", "ours_x_careless_trend"):
        t = s.filter(pl.col("method") == m).sort("inv_d2")
        x = t["inv_d2"].to_numpy()
        y = (t["log_mean_I"] - t["log_mean_fc2"]).to_numpy()
        clean = t["d_lo"].to_numpy() < D_CLEAN
        p = power_of_d(x, y, clean)
        ax.plot(x, detrend(x, y, clean), marker="o", ms=2.5, lw=1.1, color=pal[m], label=f"{LABELS[m]} ($p={p:+.1f}$)")
        if m == "ours":
            yd = y + np.log(x)  # I / d^2
            ax.plot(x, detrend(x, yd, clean), ls="--", lw=1.0, color=pal[m],
                    label=f"our scale, I/d$^2$ ($p={power_of_d(x, yd, clean):+.1f}$)")
    ax.axvspan(0, 1 / D_CLEAN**2, color="0.85", lw=0, zorder=0)
    ax.axhline(0.0, **figstyle.reference_style())
    ax.set_xlim(0, None)
    ax.set_xlabel(r"$1/d^2$ (\AA$^{-2}$)")
    ax.set_ylabel(r"$\log\langle I\rangle/\langle |F_c|^2\rangle$ $-$ line")
    ax.set_ylim(-0.35, 0.45)
    ax.legend(fontsize="xx-small", loc="upper right", framealpha=0.9)


def pairs_panel(ax, p: pl.DataFrame, pal: dict) -> None:
    p = p.drop_nulls()
    x = 1.0 / p["d"].to_numpy() ** 2
    y = detrend(x, p["level"].to_numpy())
    lim = np.quantile(y, [0.01, 0.99])
    h, xe, ye = np.histogram2d(x, y, bins=[80, 80], range=[[0, x.max()], lim])
    ax.pcolormesh(xe, ye, np.log1p(h).T, cmap=figstyle.cmap(), rasterized=True)
    edges = np.arange(0, x.max() + 0.01, 0.01)
    idx = np.digitize(x, edges)
    keep = [k for k in np.unique(idx) if (idx == k).sum() >= 30]
    xc = np.array([x[idx == k].mean() for k in keep])
    ax.plot(xc, [np.median(y[idx == k]) for k in keep], color=pal["gap"], lw=1.4,
            label=r"median, $\log(\mathrm{Scale}_\mathrm{careless}/s_\mathrm{ours})$")
    for col, m in (("level_unstructured_careless", "careless_scale"), ("level_unstructured_ours", "ours")):
        u = detrend(x, p[col].to_numpy())
        ax.plot(xc, [np.median(u[idx == k]) for k in keep], color=pal[m], lw=1.0, ls=":",
                label=f"{LABELS[m]}, outside its structured fit")
    ax.axhline(0.0, **figstyle.reference_style())
    ax.set_ylim(lim)
    ax.set_xlabel(r"$1/d^2$ (\AA$^{-2}$)")
    ax.set_ylabel("pair log level $-$ line")
    ax.legend(fontsize="xx-small", loc="upper center", framealpha=0.9)


def prior_panel(ax, q: pl.DataFrame, pal: dict) -> None:
    q = q.sort("inv_d2")
    x = q["inv_d2"].to_numpy()
    ax.plot(x, q["log_mean_iv"].to_numpy(), marker="o", ms=2.5, lw=1.1, color=pal["ours"],
            label=r"inverse-variance mean of $J/s$")
    ax.plot(x, q["log_mean_posterior"].to_numpy(), marker="s", ms=2.0, lw=0.8, color=pal["ours"], ls=":",
            label=r"posterior mean $I_h$")
    ax.plot(x, q["log_wilson"].to_numpy(), color="0.3", lw=1.0, ls="--",
            label=r"learned Wilson mean $G e^{-B/2d^2}$")
    ax.set_xlabel(r"$1/d^2$ (\AA$^{-2}$)")
    ax.set_ylabel(r"$\log$ shell mean, our merge")
    ax.legend(fontsize="xx-small")


def swaps_panel(ax, w: pl.DataFrame, pal: dict) -> None:
    for m in w["method"].unique(maintain_order=True):
        t = w.filter(pl.col("method") == m)
        c = pal[m]
        for tag, face in (("F", c), ("I", "none")):
            r = t.filter(pl.col("refine") == tag)
            ax.scatter(r["mean_peak"], r["r_free"], s=18, facecolors=face, edgecolors=c,
                       label=LABELS[m] if tag == "F" else None)
    ax.set_xlabel("mean anomalous peak height")
    ax.set_ylabel(r"$R_\mathrm{free}$")
    ax.legend(fontsize="xx-small", loc="upper right")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--dataset", default="hewl_1118")
    ap.add_argument("--out-dir", type=Path, default=OUT)
    a = ap.parse_args()
    figstyle.use()
    w = pl.read_csv(a.src / "swaps.csv")
    pal = figstyle.arm_colors([*LABELS, "gap"])
    fig, ax = plt.subplots(2, 2, figsize=figstyle.figsize("full", aspect=0.8), layout="constrained")
    shells_panel(ax[0, 0], pl.read_csv(a.src / "shells.csv"), pal)
    pairs_panel(ax[0, 1], pl.read_csv(a.src / "pairs.csv"), pal)
    prior_panel(ax[1, 0], pl.read_csv(a.src / "prior.csv"), pal)
    swaps_panel(ax[1, 1], w, pal)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    figstyle.save(fig, a.out_dir / f"resolution_curve_{a.dataset}")


if __name__ == "__main__":
    main()
