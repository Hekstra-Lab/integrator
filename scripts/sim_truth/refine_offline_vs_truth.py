"""Refine a start model against one merged MTZ with TorchRef, and score it and phenix's model against the true atoms.

Fable audit experiment E3. It separates the atom block of a refinement from the data:
the MTZ, the R-free flags, the start model and the resolution limit are those phenix
used, so a difference between the TorchRef model and phenix's on the same MTZ is a
difference in the refinement (target, optimiser, restraints, bulk solvent), not in
the data. Each arm sets TorchRef's geometry and ADP restraint weights; weight 0 is
an unrestrained refinement. Scores are the distance to the true atoms
(`score_models_vs_truth.score`) and the R-work and R-free TorchRef reports.

Runs in an environment that has TorchRef (it is not a dependency of this project):

    ~/micromamba/envs/refltorch/bin/python scripts/sim_truth/refine_offline_vs_truth.py \\
        --mtz merged_rb.mtz --flags reference_data/sim_7lvc_rfree.mtz \\
        --start reference_data/shaken_7lvc_noh.pdb --truth reference_data/7lvc.pdb \\
        --phenix refined_2.pdb --dmin 1.70 --out-dir e3/
"""

from __future__ import annotations

import argparse
import csv
import inspect
import json
import sys
import time
from pathlib import Path

import reciprocalspaceship as rs

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_models_vs_truth import atoms, score  # noqa: E402

# (label, geometry weight, adp weight); TorchRef's own defaults are 0.2 and 0.02
ARMS = (
    ("torchref, restrained (default weights)", 0.2, 0.02),
    ("torchref, unrestrained", 0.0, 0.0),
)


def prepare_mtz(mtz: str, flags: str, dmin: float, out: Path) -> Path:
    """The merged MTZ with the R-free flags joined in, cut at dmin, non-anomalous F/SIGF and I/SIGI."""
    m = rs.read_mtz(mtz)
    f = rs.read_mtz(flags)
    cols = {c.upper(): c for c in m.columns}
    if "F(+)" in cols:
        m = m.stack_anomalous()
        cols = {c.upper(): c for c in m.columns}
        m = m.groupby(level=[0, 1, 2]).first() if m.index.duplicated().any() else m
    keep = {cols["F"]: "F", cols["SIGF"]: "SIGF", cols["I"]: "I", cols["SIGI"]: "SIGI"}
    m = m[list(keep)].rename(columns=keep).dropna()
    m = m.join(f[["R-free-flags"]], how="inner").compute_dHKL()
    m = m[m.dHKL >= dmin].drop(columns="dHKL")
    m.infer_mtz_dtypes(inplace=True)
    m.write_mtz(str(out))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mtz", required=True)
    ap.add_argument("--flags", required=True)
    ap.add_argument("--start", required=True)
    ap.add_argument("--truth", required=True)
    ap.add_argument("--phenix", help="phenix's refined model on the same MTZ, scored beside")
    ap.add_argument("--dmin", type=float, default=1.70)
    ap.add_argument("--macro-cycles", type=int, default=5)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()

    from torchref import LBFGSRefinement
    from torchref.refinement.base_refinement import DEFAULT_GROUP_WEIGHTS, Refinement
    from torchref.refinement.weighting import ManualWeighting

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    mtz = prepare_mtz(a.mtz, a.flags, a.dmin, out / "data_with_flags.mtz")
    truth = atoms(a.truth)
    rows = [{"model": "start", **score(atoms(a.start), truth)}]
    if a.phenix:
        rows.append({"model": "phenix (pipeline refine2)", **score(atoms(a.phenix), truth)})

    for label, w_geom, w_adp in ARMS:
        t0 = time.time()
        kwargs = dict(data_file=str(mtz), pdb=a.start, french_wilson=False, anomalous=False,
                      adp_mode="isotropic", max_res=a.dmin)
        if "verbose" in inspect.signature(Refinement.__init__).parameters:  # 0.6.x only
            kwargs["verbose"] = 0
        ref = LBFGSRefinement(**kwargs)
        # TorchRef reads its group weights from `weighting` when it builds the loss state;
        # start from its own defaults (which gain keys between versions) and set two
        weights = dict(DEFAULT_GROUP_WEIGHTS, geometry=w_geom, adp=w_adp)
        ref.weighting = ManualWeighting(weights)
        ref.refine_everything(macro_cycles=a.macro_cycles)
        rwork, rfree = (float(x) for x in ref.get_rfactor())
        pdb = out / f"torchref_geom{w_geom:g}_adp{w_adp:g}.pdb"
        ref.write_out_pdb(str(pdb))
        rows.append({"model": label, "r_work": rwork, "r_free": rfree,
                     "seconds": round(time.time() - t0, 1), **score(atoms(pdb), truth)})
        print(json.dumps(rows[-1]), flush=True)

    keys = sorted({k for r in rows for k in r}, key=lambda k: (k != "model", k))
    with open(out / "refine_offline_vs_truth.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(f"{r['model']:42s} rmsd {r['rmsd']:.3f} median {r['median_dist']:.3f} "
              f"<0.1 {r['frac_within_0p1']:.2f} dB {r['b_err_mean']:+.1f}±{r['b_err_sd']:.1f}"
              + (f"  R {r['r_work']:.4f}/{r['r_free']:.4f}" if "r_free" in r else ""))


if __name__ == "__main__":
    main()
