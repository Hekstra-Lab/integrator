"""How a `streak_kmix_profile` run's profile moves from its initialisation over training.

Reads `kmix_training_<dataset>.npz` (`scripts/sim_truth/dump_kmix_training.py`)
and the `profile_truth_examples_<dataset>.npz` it was dumped for. Epoch -1 is
the initialisation (theta0 from the window and init_grid_scale, f(m) near 0);
checkpoint `epoch=N` is drawn as N + 1 epochs completed.

Figure `sim_kmix_training_profiles_<dataset>`: one column per example
reflection, faint to bright; rows are the counts, the true profile, then the
run's profile at initialisation and at the listed checkpoints. The true and
model profiles share one colour scale per column, from 0 to the largest of them.
Each model panel carries cos^2(p, p_true) = (sum p p_true)^2 / (sum p^2 sum p_true^2).

Figure `sim_kmix_training_params_<dataset>`: against epochs completed, over every
reflection of the shoebox set, the median (line) and interquartile range (band)
of the along-streak sd a_k, the across-streak sd c_k and the weight w_k of each
component (line style per component), and the fraction of reflections whose
centre shift is within 10 % of max_shift (along solid, across dashed). Colour
is the run.

    uv run --with-editable /Users/luis/master/software/figtex \\
        python scripts/figures/fig_sim_kmix_training.py --dataset mos025_pc_m0_default --run T0
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import figstyle  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "docs" / "figures" / "data"
OUT = ROOT / "docs" / "figures" / "sim"
STYLE = ("-", "--", ":", "-.", (0, (1, 1)))


def bare(ax) -> None:
    ax.set_xticks([])
    ax.set_yticks([])


def cos2(p, t) -> float:
    p, t = np.asarray(p, float).ravel(), np.asarray(t, float).ravel()
    return float(np.dot(p, t) ** 2 / (np.dot(p, p) * np.dot(t, t)))


def label(ep: int) -> str:
    return "init" if ep < 0 else f"epoch {ep + 1}"


def draw_profiles(k, ex, run: str, show: list[int], out: Path) -> None:
    epochs = list(k[f"{run}_epochs"])
    idx = [epochs.index(e) for e in show if e in epochs]
    prof = k[f"{run}_profile"]
    order = np.argsort(ex["i_true"])
    n = len(order)
    rows = ["counts", "true profile"] + [f"{run}, {label(epochs[i])}" for i in idx]
    fig, axes = plt.subplots(len(rows), n, squeeze=False, layout="constrained",
                             figsize=figstyle.figsize("full", aspect=len(rows) / n * 1.05))
    cm = figstyle.cmap()
    ink = figstyle.roles()["ink"]
    for j, r in enumerate(order):
        true = ex["true_profile"][r]
        hi = max(float(true.max()), *(float(prof[i, r].max()) for i in idx))
        imgs = [(ex["counts"][r], None, None, None), (true, 0, hi, None)]
        imgs += [(prof[i, r], 0, hi, cos2(prof[i, r], true)) for i in idx]
        for i, (img, lo, top, c2) in enumerate(imgs):
            ax = axes[i][j]
            ax.imshow(img, cmap=cm, vmin=lo, vmax=top, interpolation="nearest")
            bare(ax)
            if c2 is not None:
                ax.text(0.03, 0.97, f"$\\cos^2$ {c2:.2f}", transform=ax.transAxes, fontsize=4.5,
                        va="top", ha="left", color=ink)
        axes[0][j].set_title(f"$I_\\mathrm{{true}}$ {ex['i_true'][r]:.0f}, $d$ {ex['d'][r]:.2f} \\AA", fontsize=5)
    for i, name in enumerate(rows):
        axes[i][0].set_ylabel(name, fontsize=5)
    for p in figstyle.save(fig, out):
        print(p)
    plt.close(fig)


def draw_params(k, runs: list[str], out: Path) -> None:
    colour = figstyle.arm_colors(runs)
    fig, axes = plt.subplots(1, 4, figsize=figstyle.figsize("full", aspect=0.32), layout="constrained")
    titles = ("along-streak sd $a_k$ (px)", "across-streak sd $c_k$ (px)", "weight $w_k$",
              "fraction with |shift| $\\geq 0.9$ max")
    for run in runs:
        x = np.asarray(k[f"{run}_epochs"]) + 1
        for ax, key in zip(axes[:3], ("all_a_q", "all_c_q", "all_w_q")):
            q = k[f"{run}_{key}"]  # (epochs, 3 quartiles, K)
            for c in range(q.shape[-1]):
                ax.plot(x, q[:, 1, c], color=colour[run], ls=STYLE[c % len(STYLE)], lw=1,
                        label=f"{run}, $k$ = {c}" if ax is axes[0] else None)
                ax.fill_between(x, q[:, 0, c], q[:, 2, c], color=colour[run], alpha=0.15, lw=0)
        b = k[f"{run}_all_shift_at_bound"]  # (epochs, 2)
        axes[3].plot(x, b[:, 0], color=colour[run], ls="-", lw=1, label=f"{run}, along")
        axes[3].plot(x, b[:, 1], color=colour[run], ls="--", lw=1, label=f"{run}, across")
    for ax, t in zip(axes, titles):
        ax.set_title(t, fontsize=6)
        ax.set_xlabel("epochs completed (0 = init)", fontsize=6)
        ax.tick_params(labelsize=6)
    axes[0].legend(fontsize=4.5, frameon=False)
    axes[3].legend(fontsize=4.5, frameon=False)
    for p in figstyle.save(fig, out):
        print(p)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--data", type=Path, default=DATA)
    ap.add_argument("--run", default="T0", help="run whose profiles are drawn")
    ap.add_argument("--epochs", default="-1,4,9,19,39,59", help="checkpoints drawn; -1 is the initialisation")
    a = ap.parse_args()
    k = np.load(a.data / f"kmix_training_{a.dataset}.npz", allow_pickle=True)
    ex = np.load(a.data / f"profile_truth_examples_{a.dataset}.npz", allow_pickle=True)
    if not np.array_equal(k["refl_ids"], ex["refl_ids"]):
        raise SystemExit("kmix_training and profile_truth_examples hold different reflections")
    figstyle.use()
    OUT.mkdir(parents=True, exist_ok=True)
    draw_profiles(k, ex, a.run, [int(e) for e in a.epochs.split(",")],
                  OUT / f"sim_kmix_training_profiles_{a.dataset}")
    draw_params(k, [str(r) for r in k["runs"]], OUT / f"sim_kmix_training_params_{a.dataset}")


if __name__ == "__main__":
    main()
