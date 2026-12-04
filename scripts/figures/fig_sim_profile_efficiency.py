"""Efficiency of each method's profile against the truth-profile fit, one column per mosaic spread.

Every method's profile p goes through one estimator, the profile fit with the true background,
I_fit = sum p (c - b_true) / sum p^2 (dump_profile_truth_examples.py --fit-out), so the methods
differ only in p. The reference is the same fit with the true profile p_t (method
`truth_mask_profile`). Two rows, binned on the noiseless I_true:

  cos^2(p, p_t)   median over the bin of (sum p p_t)^2 / (sum p^2 sum p_t^2).
                  The fit has expectation kappa I + pickup, kappa = sum p p_t / sum p^2, and
                  variance V = sum p^2 lam / (sum p^2)^2. Rescaled by 1 / kappa to the same
                  expectation as the truth-profile fit, its variance is V / kappa^2; when the
                  rate lam on the window is the background b (Laue shoeboxes are ~97 %
                  background), V_t / (V / kappa^2) = cos^2(p, p_t) exactly, by Cauchy-Schwarz at
                  most 1. This is the ratio of the truth-profile fit's variance, which in that
                  limit equals the Cramer-Rao bound b / sum p_t^2 for known b and p_t, to the
                  variance of p at matched expectation.
  kappa           median of sum p p_t / sum p^2, the fraction of this reflection's own signal
                  that a fit with p assigns to it; 1 for p = p_t.

The stored `efficiency_median` (median V_t / V, without the 1 / kappa rescaling) is not drawn:
it rewards a profile narrower than the truth (kappa < 1), which lowers V by recovering fewer
photons, and so exceeds 1 for geom_both at mosaic 0.05 deg (1.58) and for laue.integrate at
the bright end (2.36 at 0.25 deg). Inputs, under docs/figures/data, per column
LABEL=DATASET[:DATASET2], with DATASET2 (e.g. the 41x41 shoeboxes) drawn dashed:

    profile_fit_vs_truth_<DATASET>.csv

    uv run --with-editable /Users/luis/master/software/figtex python scripts/figures/fig_sim_profile_efficiency.py \\
        --set "mosaic 0.05°=mos005_pc_m0_default" --set "mosaic 0.10°=mos010_pc_default:mos010_pc_default41" \\
        --out sim_profile_efficiency_mosaic
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

import figstyle  # noqa: E402
from fig_sim_truth_scores import colours  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "docs" / "figures" / "data"
OUT = ROOT / "docs" / "figures" / "sim"
# profile_fit method -> (legend label, method name whose architecture sets the colour)
METHODS = {
    "laue_integrate": ("laue.integrate", "laue_integrate"),
    "svae_bg": ("svae\\_bg (learned basis)", "svae_bg_rb"),
    "t0": ("T0", "t0_rb"),
    "p2": ("P2", "p2_rb"),
    "b1": ("B1", "b1_rb"),
    "geom_both": ("geom\\_both (geometric basis)", "geom_both_rb"),
    "comet": ("comet", "comet_rb"),
    "pose": ("pose", "pose_rb"),
}
# Drawn only when present, and then coloured over the methods present: adding
# them to METHODS would put it over figstyle's eight categorical colours and
# turn every existing efficiency figure into a ramp of one hue.
EXTRA_METHODS = {
    # svae_refinement: geom_both with the sigma_A prior of an atomic model (2026-12)
    "svaeref": ("svae\\_refinement, $B$ fixed", "svaeref_rb"),
    "svaeref_isoB": ("svae\\_refinement, $B$ refined", "svaeref_isoB_rb"),
    # streak_pose_profile: streak_kmix_pose_profile rewritten, one pose per Monte Carlo sample (2026-12)
    "streak_pose": ("streak\\_pose", "streak_pose_rb"),
}
ROWS = (("c2", "median $\\cos^2(p, p_\\mathrm{true})$", 1.0, (0.0, 1.05)),
        ("kappa_median", "median $\\kappa = \\sum p\\,p_\\mathrm{true} / \\sum p^2$", 1.0, (0.3, 1.3)))


def centre(lo, hi):
    hi = np.asarray(hi, dtype=float)
    hi = np.where(np.isfinite(hi) & (hi < 1e8), hi, 3 * np.asarray(lo, float))
    return np.sqrt(np.maximum(np.asarray(lo, float), 0.3) * hi)


def load(data: Path, ds: str, min_itrue: float) -> pl.DataFrame:
    return (pl.read_csv(data / f"profile_fit_vs_truth_{ds}.csv", infer_schema_length=None)
            .filter((pl.col("bin_kind") == "i_true") & (pl.col("lo") >= min_itrue))
            .with_columns((pl.col("cos_median") ** 2).alias("c2")).sort("lo"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--set", action="append", required=True, help="LABEL=DATASET[:DATASET2]")
    ap.add_argument("--data", type=Path, default=DATA)
    ap.add_argument("--out", default="sim_profile_efficiency_mosaic")
    ap.add_argument("--min-itrue", type=float, default=1.0, help="leftmost I_true bin edge drawn")
    ap.add_argument("--add", type=Path, action="append", default=[],
                    help="a profile_fit_vs_truth csv whose rows of a set's first dataset, for methods not already in it, are added to it")
    ap.add_argument("--methods", default=None, help="draw only these profile_fit methods, comma separated")
    ap.add_argument("--diff-from", default=None,
                    help="one row instead: median cos^2 of each method minus that of this method, per I_true bin")
    a = ap.parse_args()
    if a.methods:
        keep = [m.strip() for m in a.methods.split(",")]
        for m in [m for m in METHODS if m not in keep]:
            del METHODS[m]

    sets = []
    for spec in a.set:
        label, rest = spec.split("=", 1)
        dfs = [load(a.data, ds, a.min_itrue) for ds in rest.split(":")]
        for f in a.add:
            more = load(f.parent, f.stem.replace("profile_fit_vs_truth_", ""), a.min_itrue)
            ds0 = rest.split(":")[0]
            more = more.filter((pl.col("dataset") == ds0) & ~pl.col("method").is_in(dfs[0]["method"].unique().to_list()))
            dfs[0] = pl.concat([dfs[0], more], how="diagonal_relaxed").sort("lo")
        sets.append((label, dfs))
    figstyle.use()
    present = {m for _, dfs in sets for df in dfs for m in df["method"].unique().to_list()}
    extra = {m: v for m, v in EXTRA_METHODS.items() if m in present}
    if extra:
        METHODS.update(extra)
        colour = colours([v[1] for m, v in METHODS.items() if m in present])
    else:
        colour = colours([v[1] for v in METHODS.values()])
    ink = figstyle.roles()["ink"]
    ref = figstyle.reference_style()
    if a.diff_from:
        draw_diff(sets, a.diff_from, colour, ink, ref, a.out)
        return
    fig, axes = plt.subplots(len(ROWS), len(sets), figsize=figstyle.figsize("full", aspect=0.55),
                             layout="constrained", sharex=True, sharey="row", squeeze=False)
    for j, (label, dfs) in enumerate(sets):
        for k, df in enumerate(dfs):
            for m, (name, cm) in METHODS.items():
                d = df.filter(pl.col("method") == m)
                if not d.height:
                    continue
                x = centre(d["lo"], d["hi"])
                for i, (col, _, _, lim) in enumerate(ROWS):
                    axes[i][j].plot(x, np.clip(d[col].to_numpy(), *lim), color=colour.get(cm.rsplit("_rb", 1)[0], ink),
                                    ls="-" if k == 0 else "--", lw=1.0, marker="o" if k == 0 else None, ms=2,
                                    label=name if k == 0 else None)
        axes[0][j].set_title(label, fontsize=7)
        for i, (_, _, r, lim) in enumerate(ROWS):
            axes[i][j].axhline(r, **ref)
            axes[i][j].set_xscale("log")
            axes[i][j].set_ylim(*lim)
    fig.supxlabel("$I_\\mathrm{true}$ (photons)", fontsize=7)
    for i, (_, ylabel, _, _) in enumerate(ROWS):
        axes[i][0].set_ylabel(ylabel, fontsize=6)
    handles, labels = axes[0][0].get_legend_handles_labels()
    if any(len(dfs) > 1 for _, dfs in sets):
        handles.append(plt.Line2D([], [], color=ink, ls="--", lw=1.0))
        labels.append("41$\\times$41 shoeboxes")
    fig.legend(handles, labels, loc="outside upper center", ncol=min(len(labels), 7), fontsize=5, frameon=False)
    OUT.mkdir(parents=True, exist_ok=True)
    for p in figstyle.save(fig, OUT / a.out):
        print(p)
    plt.close(fig)


def draw_diff(sets, base: str, colour: dict, ink: str, ref: dict, out: str) -> None:
    """median cos^2(p, p_t) of each method minus that of `base`, matched on the I_true bin, one panel per set."""
    fig, axes = plt.subplots(1, len(sets), figsize=figstyle.figsize("full", aspect=0.32),
                             layout="constrained", sharex=True, sharey=True, squeeze=False)
    for j, (label, dfs) in enumerate(sets):
        df = dfs[0]
        b = df.filter(pl.col("method") == base).select("lo", pl.col("c2").alias("b"))
        ax = axes[0][j]
        for m, (name, cm) in METHODS.items():
            if m == base:
                continue
            d = df.filter(pl.col("method") == m).join(b, on="lo").sort("lo")
            if not d.height:
                continue
            ax.plot(centre(d["lo"], d["hi"]), (d["c2"] - d["b"]).to_numpy(), color=colour.get(cm.rsplit("_rb", 1)[0], ink),
                    lw=1.0, marker="o", ms=2, label=name)
        ax.axhline(0, **ref)
        ax.set_xscale("log")
        ax.set_title(label, fontsize=7)
    base_name = METHODS.get(base, (base,))[0]
    axes[0][0].set_ylabel(f"median $\\cos^2$ $-$ that of {base_name}", fontsize=6)
    fig.supxlabel("$I_\\mathrm{true}$ (photons)", fontsize=7)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=min(len(labels), 7), fontsize=5, frameon=False)
    for p in figstyle.save(fig, OUT / out):
        print(p)
    plt.close(fig)


if __name__ == "__main__":
    main()
