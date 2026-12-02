"""svae_refinement's atomic model over training: distance to the true model, sigma_A and k_sol by epoch.

Reads `docs/figures/data/refinement_trajectory/refinement_trajectory.csv`
(`dump_refinement_trajectory.py`, pulled by `pull_figdata.sh refine_traj`),
one row per (method, epoch); epoch -1 is the starting model. Panels:

  * RMSD of the atom posterior means to the true model (the simulation's own
    7LVC), all matched atoms solid and amino acids dashed, with the starting
    model's value as a grey line;
  * RMSD from the starting model;
  * sigma_A at s^2 = 0, s^2_max / 2 and s^2_max (the ends and midpoint of the
    Chebyshev domain), one line style each;
  * k_sol and the mean refined B.

    uv run --with-editable /Users/luis/master/software/figtex \\
        python scripts/figures/fig_sim_refinement_trajectory.py
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import arms  # noqa: E402
import figstyle  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import polars as pl  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "docs" / "figures" / "data" / "refinement_trajectory" / "refinement_trajectory.csv"
OUT = ROOT / "docs" / "figures" / "sim" / "refinement"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--src", type=Path, default=DATA)
    ap.add_argument("--out", default="sim_refinement_trajectory")
    ap.add_argument("--out-dir", type=Path, default=OUT)
    a = ap.parse_args()
    t = pl.read_csv(a.src, infer_schema_length=None)
    methods = t["method"].unique(maintain_order=True).to_list()
    figstyle.use()
    pal = arms.colours(methods)
    fig, axes = plt.subplots(1, 4, figsize=figstyle.figsize("full", aspect=0.3), layout="constrained")
    ax_b = axes[3].twinx()
    start = t.filter(pl.col("epoch") < 0)
    run = t.filter(pl.col("epoch") >= 0).sort("epoch")
    for m in methods:
        d = run.filter(method=m)
        c = pal[m]
        e = d["epoch"].to_numpy()
        axes[0].plot(e, d["rmsd_truth"].to_numpy(), color=c, lw=1.0, marker="o", ms=2.5, label=arms.label(m))
        axes[0].plot(e, d["rmsd_truth_protein"].to_numpy(), color=c, lw=0.8, ls="--")
        axes[1].plot(e, d["shift_start"].to_numpy(), color=c, lw=1.0, marker="o", ms=2.5)
        for col, ls in (("sigma_a_s0", ":"), ("sigma_a_mid", "--"), ("sigma_a_smax", "-")):
            axes[2].plot(e, d[col].to_numpy(), color=c, lw=1.0, ls=ls)
        axes[3].plot(e, d["k_sol"].to_numpy(), color=c, lw=1.0)
        ax_b.plot(e, d["b_mean"].to_numpy(), color=c, lw=0.8, ls="--")
    if start.height:
        axes[0].axhline(float(start["rmsd_truth"][0]), color="0.6", lw=0.6)
    axes[0].set_ylabel("RMSD to truth (Å)")
    axes[1].set_ylabel("RMSD from start (Å)")
    axes[2].set_ylabel(r"$\sigma_A$")
    for lab, ls in (("$s^2 = 0$", ":"), (r"$s^2_\mathrm{max}/2$", "--"), (r"$s^2_\mathrm{max}$", "-")):
        axes[2].plot([], [], color="0.3", lw=1.0, ls=ls, label=lab)
    axes[2].legend(fontsize=6, frameon=False)
    axes[3].set_ylabel(r"$k_\mathrm{sol}$ (solid)")
    ax_b.set_ylabel(r"mean $B$ (Å$^2$, dashed)")
    for ax in axes:
        ax.set_xlabel("epoch")
    axes[0].legend(fontsize=6, frameon=False)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    for p in figstyle.save(fig, a.out_dir / a.out):
        print(p)
    last = run.group_by("method").agg(pl.all().sort_by("epoch").last())
    for r in last.iter_rows(named=True):
        print(f"{r['method']}: epoch {r['epoch']} rmsd_truth {r['rmsd_truth']:.3f} A, "
              f"sigma_A {r['sigma_a_s0']:.2f}/{r['sigma_a_mid']:.2f}/{r['sigma_a_smax']:.2f}, k_sol {r['k_sol']:.2f}")
    plt.close(fig)


if __name__ == "__main__":
    main()
