"""Trained svae_merging arms against careless on hewl_1118: per-observation intensities and scales, and merged F and DANO.

Reads the tables of `scripts/figures/tidy_arm_vs_careless.py` from --src.

Figure `arm_vs_careless_obs_<dataset>`, one row per arm. careless is config 4 on laue-dials Iobs (method
`careless_laue`), the reference every arm shares.

1. log10 J against log10 Iobs, 2-D histogram, identity line: our per-observation profile-fit intensity against
   laue.integrate's, both unscaled.
2. median and interquartile range of J / Iobs per bin of laue-dials Iobs / SigIobs: an integration bias that depends
   on brightness, where the weak end is decided.
3. e_w against wavelength, where e = log s - log Scale and e_w = e minus its mean over the observations of the same
   Friedel-separate reflection (asu_id). The reflection mean is the common mode I_h absorbs, so e_w is the part of
   the scale disagreement a merge cannot remove. Median and interquartile range per 0.005 A.
4. mean e_w on the detector, 24 x 24 bins of xyzcal.px, on a diverging scale fixed at +-0.15.
5. histogram of the Friedel difference of reflection means of e, mean e(+) - mean e(-) per acentric pair; half of it
   enters DANO_F / F as a spurious Bijvoet difference. The rms is printed on the panel and logged.

Figure `arm_vs_careless_merged_<dataset>`, one column per MTZ, against careless config 4 on our J of `_enc`
(`careless_ourJ`, R-free 0.1681, mean peak 9.58):

1. log10 F(+) against the reference's;
2. DANO = F(+) - F(-) against the reference's, acentric, with the correlation;
3. DANO against DANO_calc from 9b7c with f'' at 1.1 A, with CC and least-squares slope;
4. median sigma(DANO) / sigma(DANO_ref) per resolution shell.

Figure `arm_vs_careless_shells_<dataset>`: CC(DANO, DANO_calc) and slope by shell, every MTZ on one axes.

    uv run --with-editable /Users/luis/master/software/figtex \\
        python scripts/figures/fig_arm_vs_careless.py --src docs/figures/data/arm_vs_careless_1118
"""

from __future__ import annotations

import argparse
import logging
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

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

OUT = ROOT / "docs" / "figures" / "cmp"
REF_OBS = "careless_laue"
REF_MERGED = "careless_ourJ"


def hist2d(ax, x, y, lim, bins=120):
    h, xe, ye = np.histogram2d(x, y, bins=bins, range=[lim, lim])
    ax.pcolormesh(xe, ye, np.log1p(h).T, cmap=figstyle.cmap(), rasterized=True)
    ax.plot(lim, lim, **figstyle.reference_style())
    ax.set_xlim(lim)
    ax.set_ylim(lim)


def binned(ax, x, y, edges, color):
    mid, lo, hi, xc = [], [], [], []
    for a, b in zip(edges[:-1], edges[1:], strict=True):
        s = (x >= a) & (x < b)
        if s.sum() < 30:
            continue
        q = np.percentile(y[s], [25, 50, 75])
        lo.append(q[0]), mid.append(q[1]), hi.append(q[2]), xc.append(0.5 * (a + b))
    ax.fill_between(xc, lo, hi, color=color, alpha=0.25, lw=0)
    ax.plot(xc, mid, color=color, lw=1.2)


def obs_figure(obs: pl.DataFrame, arms: list[str], dataset: str, out: Path) -> None:
    ref = obs.filter(pl.col("method") == REF_OBS).select(
        "refl_ids", pl.col("J").alias("Iobs"), pl.col("v_stat").alias("vI"), pl.col("scale").alias("Scale"))
    pal = figstyle.arm_colors(arms)
    fig, axes = plt.subplots(len(arms), 5, figsize=figstyle.figsize("full", aspect=0.22 * len(arms)),
                             layout="constrained", squeeze=False)
    for r, arm in enumerate(arms):
        t = obs.filter(pl.col("method") == arm).join(ref, on="refl_ids", how="inner")
        J, Io, vI = t["J"].to_numpy(), t["Iobs"].to_numpy(), t["vI"].to_numpy()
        snr = Io / np.sqrt(np.maximum(vI, 1e-12))
        pos = (J > 0) & (Io > 0)

        ax = axes[r, 0]
        hist2d(ax, np.log10(Io[pos]), np.log10(J[pos]), [0.0, 5.0])
        ax.set_ylabel(f"{arm}\n" + r"$\log_{10} J$")
        if r == len(arms) - 1:
            ax.set_xlabel(r"$\log_{10} I_\mathrm{obs}$ (laue)")

        ax = axes[r, 1]
        binned(ax, snr[pos], J[pos] / Io[pos], np.r_[0.5, 1, 2, 3, 5, 8, 12, 20, 35, 60, 100, 200], pal[arm])
        ax.set_xscale("log")
        ax.axhline(1.0, **figstyle.reference_style())
        ax.set_ylim(0.8, 2.0)
        ax.set_ylabel(r"$J / I_\mathrm{obs}$")
        if r == len(arms) - 1:
            ax.set_xlabel(r"$I_\mathrm{obs}/\sigma$ (laue)")

        e = np.log(t["scale"].to_numpy()) - np.log(t["Scale"].to_numpy())
        asu = t["asu_id"].to_numpy()
        _, inv = np.unique(asu, return_inverse=True)
        em = np.bincount(inv, weights=e) / np.bincount(inv)
        ew = e - em[inv]
        lam = t["wavelength"].to_numpy()
        ax = axes[r, 2]
        binned(ax, lam, ew, np.arange(lam.min(), lam.max() + 0.005, 0.005), pal[arm])
        ax.axhline(0.0, **figstyle.reference_style())
        ax.set_ylim(-0.4, 0.4)
        ax.set_ylabel(r"$e_w$")
        if r == len(arms) - 1:
            ax.set_xlabel(r"$\lambda$ (\AA)")

        x, y = t["px_x"].to_numpy(), t["px_y"].to_numpy()
        sw, xe, ye = np.histogram2d(x, y, bins=24, weights=ew)
        n, _, _ = np.histogram2d(x, y, bins=[xe, ye])
        ax = axes[r, 3]
        ax.pcolormesh(xe, ye, (sw / np.maximum(n, 1)).T, cmap=figstyle.diverging_cmap(), vmin=-0.15, vmax=0.15,
                      rasterized=True)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        if r == 0:
            ax.set_title(r"mean $e_w$, detector", fontsize="x-small")

        sign = t["sign"].to_numpy()
        cen = t["centric"].to_numpy().astype(bool)
        nid = t["nonanom_id"].to_numpy()
        a = ~cen
        key = pl.DataFrame({"nid": nid[a], "sign": sign[a], "e": e[a]}).group_by("nid", "sign").agg(pl.col("e").mean())
        wide = key.pivot(on="sign", index="nid", values="e").drop_nulls()
        dd = (wide["1"] - wide["0"]).to_numpy() if {"0", "1"} <= set(wide.columns) else np.array([np.nan])
        rms = float(np.sqrt(np.nanmean(dd ** 2)))
        ax = axes[r, 4]
        ax.hist(dd, bins=np.linspace(-0.5, 0.5, 81), color=pal[arm], alpha=0.8)
        ax.text(0.97, 0.92, f"rms {rms:.3f}", transform=ax.transAxes, ha="right", va="top")
        if r == len(arms) - 1:
            ax.set_xlabel(r"$\bar e(+) - \bar e(-)$")
        logger.info("%-10s n=%d  median J/Iobs %.3f  sd(e_w) %.3f  rms Friedel diff of e %.4f (%d pairs)",
                    arm, t.height, float(np.median(J[pos] / Io[pos])), float(np.std(ew)), rms, len(dd))
    figstyle.save(fig, out / f"arm_vs_careless_obs_{dataset}")
    plt.close(fig)


def merged_figure(m: pl.DataFrame, labels: list[str], dataset: str, out: Path) -> None:
    """One column per MTZ against careless config 4 on our J.

    The MTZs are on unrelated absolute scales (careless's F is about 1/100 of ours), so each is put on the
    reference's by k = median(F_ref / F) over acentric reflections at 1.85-5 A, and its DANO and sigma(DANO) with it.
    The correlations are over d < 5 A: DANO_calc carries no bulk solvent, which matters below that.
    """
    ref = m.filter(pl.col("method") == REF_MERGED).select(
        "H", "K", "L", pl.col("Fp").alias("Fp_r"), pl.col("Fm").alias("Fm_r"), pl.col("sFp").alias("sFp_r"),
        pl.col("sFm").alias("sFm_r"))
    pal = figstyle.arm_colors(labels)
    fig, axes = plt.subplots(len(labels), 4, figsize=figstyle.figsize("full", aspect=0.24 * len(labels)),
                             layout="constrained", squeeze=False)
    for c, lab in enumerate(labels):
        t = m.filter(pl.col("method") == lab).join(ref, on=["H", "K", "L"]).drop_nans().drop_nulls()
        t = t.filter((pl.col("Fp") > 0) & (pl.col("Fp_r") > 0))
        base = t.filter(~pl.col("centric") & (pl.col("d") < 5) & (pl.col("d") > 1.85))
        k = float(np.median(base["Fp_r"].to_numpy() / base["Fp"].to_numpy()))
        dom = t.filter(pl.col("d") < 5)
        ac = dom.filter(~pl.col("centric"))
        fp, fr = k * t["Fp"].to_numpy(), t["Fp_r"].to_numpy()
        lim = list(np.log10(np.percentile(fr, [0.5, 99.9])))
        ax = axes[c, 0]
        hist2d(ax, np.log10(fr), np.log10(fp), lim, bins=70)
        ax.set_ylabel(lab.replace("_", " ") + "\n" + r"$\log_{10} kF$", fontsize="x-small")
        if c == len(labels) - 1:
            ax.set_xlabel(r"$\log_{10} F_\mathrm{ref}$")

        do = k * (ac["Fp"] - ac["Fm"]).to_numpy()
        dr = (ac["Fp_r"] - ac["Fm_r"]).to_numpy()
        dc = ac["dano_c"].to_numpy()
        ax = axes[c, 1]
        lim = [-float(np.percentile(np.abs(dr), 99)), float(np.percentile(np.abs(dr), 99))]
        hist2d(ax, dr, do, lim, bins=70)
        r = float(np.corrcoef(do, dr)[0, 1])
        ax.set_title(f"r {r:.3f}", fontsize="x-small")
        if c == len(labels) - 1:
            ax.set_xlabel(r"DANO$_\mathrm{ref}$")
        ax.set_ylabel(r"$k\,$DANO")

        ax = axes[c, 2]
        kc = float(np.median(base["Fp_r"].to_numpy() / base["Fc"].to_numpy()))
        lim = [-float(np.percentile(np.abs(kc * dc), 99)), float(np.percentile(np.abs(kc * dc), 99))]
        hist2d(ax, kc * dc, do, [3 * lim[0], 3 * lim[1]], bins=70)
        cc = float(np.corrcoef(do, dc)[0, 1])
        slope = float((do * dc).sum() / (dc * dc).sum()) / kc
        ax.set_title(f"CC {cc:.3f}, slope {slope:.2f}", fontsize="x-small")
        if c == len(labels) - 1:
            ax.set_xlabel(r"DANO$_\mathrm{calc}$ (ref scale)")
        ax.set_ylabel(r"$k\,$DANO")

        sd = k * np.hypot(ac["sFp"].to_numpy(), ac["sFm"].to_numpy())
        sr = np.hypot(ac["sFp_r"].to_numpy(), ac["sFm_r"].to_numpy())
        s2 = 1.0 / ac["d"].to_numpy() ** 2
        ax = axes[c, 3]
        binned(ax, s2, sd / np.maximum(sr, 1e-12), np.quantile(s2, np.linspace(0, 1, 11)), pal[lab])
        ax.axhline(1.0, **figstyle.reference_style())
        ax.set_ylim(0.0, 3.0)
        if c == len(labels) - 1:
            ax.set_xlabel(r"$1/d^2$")
        ax.set_ylabel(r"$k\sigma / \sigma_\mathrm{ref}$")
        logger.info("%-26s k %.4g  n=%d acentric(d<5) %d  r(DANO, ref) %.3f  CC(DANO, calc) %.3f  slope %.2f  "
                    "median k sigma ratio %.2f", lab, k, t.height, ac.height, r, cc, slope,
                    float(np.median(sd / np.maximum(sr, 1e-12))))
    figstyle.save(fig, out / f"arm_vs_careless_merged_{dataset}")
    plt.close(fig)


def shells_figure(s: pl.DataFrame, labels: list[str], dataset: str, out: Path) -> None:
    s = s.filter(pl.col("shell") >= 0)
    ser = figstyle.arm_colors(labels)
    fig, axes = plt.subplots(1, 2, figsize=figstyle.figsize("full", aspect=0.36), layout="constrained")
    for lab in labels:
        t = s.filter(pl.col("method") == lab).sort("shell")
        x = 1.0 / (0.5 * (t["d_hi"].to_numpy().clip(max=8) + t["d_lo"].to_numpy())) ** 2
        axes[0].plot(x, t["cc_dano"].to_numpy(), marker="o", ms=2.5, lw=1.0, color=ser[lab], label=lab)
        axes[1].plot(x, t["slope_dano"].to_numpy(), marker="o", ms=2.5, lw=1.0, color=ser[lab])
    axes[0].set_ylabel(r"CC(DANO, DANO$_\mathrm{calc}$)")
    axes[1].set_ylabel(r"slope of DANO on DANO$_\mathrm{calc}$")
    for ax in axes:
        ax.set_xlabel(r"$1/d^2$ (\AA$^{-2}$)")
    axes[0].legend(fontsize="x-small", frameon=False)
    figstyle.save(fig, out / f"arm_vs_careless_shells_{dataset}")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=OUT)
    ap.add_argument("--arms", default=None, help="comma-separated arms, in row order (default: all in obs.csv)")
    a = ap.parse_args()
    figstyle.use()
    a.out_dir.mkdir(parents=True, exist_ok=True)

    obs = pl.read_csv(a.src / "obs.csv")
    dataset = obs["dataset"][0]
    arms = a.arms.split(",") if a.arms else sorted(set(obs["method"].unique()) - {REF_OBS})
    obs_figure(obs, arms, dataset, a.out_dir)

    m = pl.read_csv(a.src / "merged.csv")
    present = set(m["method"].unique())
    labels = [x for x in arms if x in present] + [x for x in ("careless_scale_our_merge", "careless_laue")
                                                   if x in present]
    merged_figure(m, labels, dataset, a.out_dir)
    shells_figure(pl.read_csv(a.src / "merged_shells.csv"), labels + [REF_MERGED], dataset, a.out_dir)


if __name__ == "__main__":
    main()
