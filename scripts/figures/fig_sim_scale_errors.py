"""Scale and observation-fit errors of the svae_merging scale arms against the simulation's truth.

Reads `scale_errors.csv` from --src (`tidy_svaemerge.py`, from
`true_scale_decomposition.py --within-reflection --restrict-to-rb-obs --rb-obs`), one
row set per arm. All quantities are rms of natural logs over the observations in the
shoeboxes, with the truth's per-observation intensity I_true and scale
s_true = I_true / |F_true|^2:

- (a) the true log s with each reflection's mean removed (from the rows of method
  "truth" when the table has them), after the parametric
  physical terms and after free step functions of binned lambda, (lambda, d) and
  (lambda, x, y, d) with P (held-out half of the reflections), beside each trained
  scale's error e_s = log s_model - log s_true (markers, I_true >= 1);
- (b) within reflections: e_s (solid) and the rb observation fit's error
  e_J = log J - log I_true (dashed), against the lower cut of I_true;
- (c) between reflections, the part every mate shares (per-reflection means, linear
  trend in 1/d^2 removed): e_s (solid), e_J (dashed), and sigma_h / x_h of the
  merge (dotted), against the lower cut of the reflection's mean I_true;
- (d) the mates' chi^2 / (n - 1) about the merged value with the export's eta,
  against the lower cut of I_true.

    uv run --with-editable /Users/luis/master/software/figtex \\
        python scripts/figures/fig_sim_scale_errors.py --src docs/figures/data/sim_svaemerge
"""

import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import figstyle  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import polars as pl  # noqa: E402
from arms import colours, label  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "figures" / "sim"
# the arms in the order they are compared: spectrum only, + polarisation, + Lorentz d^2,
# the spectrum as an MLP, then MLPs that also see the detector
ORDER = ("svaemerge_g_rb", "svaemerge_pol_rb", "svaemerge_pol_d2_rb", "svaemerge_lammlp_pol_rb",
         "svaemerge_lammlp_pol_d2_rb", "svaemerge_mlpphi_pol_d2_rb", "svaemerge_mlpxy_pol_d2_rb",
         "svaemerge_mlp_rb")
STAGES = (
    ("spectrum", r"$S(\lambda)^a$"),
    ("+lambda", r"$+\ \lambda^b$"),
    ("+polarisation", r"$+\ P^e$"),
    ("+solid_angle", r"$+$ solid angle"),
    ("free G(lambda) 400 bins + P", r"free $G(\lambda)$ $+$ $P$"),
    ("free G(lambda, d) 40x20 + P", r"free $G(\lambda, d)$ $+$ $P$"),
    ("free G(lambda, x, y, d) 40x8x8x20 + P", r"free $G(\lambda, x, y, d)$ $+$ $P$"),
)


def cut_of(stage: str) -> float:
    return float(re.search(r">= ([0-9.]+)", stage).group(1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    figstyle.use()
    ref = figstyle.reference_style()

    t = pl.read_csv(a.src / "scale_errors.csv", infer_schema_length=None)
    dataset = t["dataset"][0]
    # rows of method "truth" (tidy_svaemerge.py, from a --flexible run on the same
    # observations) carry the truth-only stages; otherwise the first arm's file does
    truth = t.filter(method="truth")
    t = t.filter(pl.col("method") != "truth")
    present = set(t["method"].to_list())
    # the scale arms only: a Student-t export (svaemerge_<arm>_t<nu>_rb) has its parent's
    # trained scale and differs in the merge, so its scale rows repeat the parent's
    methods = [m for m in ORDER if m in present] + sorted(m for m in present - set(ORDER)
                                                         if not re.search(r"_t[0-9]+_rb$", m))
    col = colours(methods)

    fig, ax = plt.subplots(2, 2, figsize=figstyle.figsize("full", aspect=0.75), layout="constrained")
    ax = ax.ravel()

    # (a) truth decomposition and the trained scales
    first = truth if truth.height else t.filter(method=methods[0])
    ys, names = [], []
    for i, (stage, name) in enumerate(STAGES):
        r = first.filter(stage=stage)
        if r.height == 0:
            continue
        v = r["rms_resid_heldout"][0] if "rms_resid_heldout" in r.columns and r["rms_resid_heldout"][0] is not None \
            else r["rms_resid"][0]
        ax[0].plot([v], [i], "s", color=ref["color"], ms=3.5)
        ys.append(i)
        names.append(name)
    y_model = len(STAGES) + 0.5
    for k, m in enumerate(methods):
        r = t.filter(method=m, stage="rb obs, I_true >= 1")
        if r.height:
            ax[0].plot([r["rms_resid"][0]], [y_model + 0.35 * k], "o", color=col[m], ms=3.5)
    ys.append(y_model + 0.35 * (len(methods) - 1) / 2)
    names.append("trained scales")
    ax[0].set_yticks(ys, names)
    ax[0].invert_yaxis()
    ax[0].set_xlabel(r"rms of $\log s$ within reflections")

    # (b) within reflections; (d) mates' chi^2
    for m in methods:
        r = t.filter(method=m).filter(pl.col("stage").str.starts_with("rb obs, I_true"))
        if r.height == 0:
            continue
        r = r.with_columns(cut=pl.col("stage").map_elements(cut_of, return_dtype=pl.Float64)).sort("cut")
        ax[1].plot(r["cut"], r["rms_resid"], "-o", color=col[m], ms=2.5, lw=1, label=label(m))
        ax[1].plot(r["cut"], r["rms_e_J"], "--", color=col[m], lw=0.8)
        if "chi2_mates_with_eta" in r.columns:
            ax[3].plot(r["cut"], r["chi2_mates_with_eta"], "-o", color=col[m], ms=2.5, lw=1)
    ax[1].set_ylabel("rms within reflections\n$e_s$ (solid), $e_J$ (dashed)")
    ax[3].axhline(1.0, **ref)
    ax[3].set_ylabel(r"mates' $\chi^2/(n-1)$ with $\eta$")

    # (c) between reflections
    for m in methods:
        r = t.filter(method=m).filter(pl.col("stage").str.starts_with("rb between reflections"))
        if r.height == 0:
            continue
        r = r.with_columns(cut=pl.col("stage").map_elements(cut_of, return_dtype=pl.Float64)).sort("cut")
        ax[2].plot(r["cut"], r["rms_resid"], "-o", color=col[m], ms=2.5, lw=1)
        ax[2].plot(r["cut"], r["rms_e_J"], "--", color=col[m], lw=0.8)
        ax[2].plot(r["cut"], r["rms_rel_sigma_h"], ":", color=col[m], lw=0.8)
    ax[2].set_ylabel("rms shared by a reflection\n$e_s$ (solid), $e_J$ (dashed), $\\sigma_h/x_h$ (dotted)")
    for x in ax[1:]:
        x.set_xscale("log")
    for x in (ax[1], ax[3]):
        x.set_xlabel(r"$I_\mathrm{true} \geq$ (photons)")
    ax[2].set_xlabel(r"mean $I_\mathrm{true} \geq$ (photons)")
    h, lab = ax[1].get_legend_handles_labels()
    fig.legend(h, lab, loc="outside lower center", ncols=4, frameon=False, fontsize="x-small")
    for p in figstyle.save(fig, OUT / f"sim_scale_errors_{dataset}{a.tag}"):
        print(p)


if __name__ == "__main__":
    main()
