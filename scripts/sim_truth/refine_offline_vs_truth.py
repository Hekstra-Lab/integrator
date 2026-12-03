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


def run_torchref(a, mtz: Path, truth: dict, out: Path) -> list[dict]:
    from torchref import LBFGSRefinement
    from torchref.refinement.base_refinement import DEFAULT_GROUP_WEIGHTS, Refinement
    from torchref.refinement.weighting import ManualWeighting

    rows = []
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

    return rows


def run_own(a, mtz: Path, truth: dict, out: Path) -> list[dict]:
    """`integrator.model.scaling.atom_refinement`: MLF, sigma_A on the free set, library restraints, L-BFGS."""
    import gemmi
    import torch

    from integrator.model.scaling.atom_refinement import (
        GeometryRestraints, MergedAmplitudes, RefineConfig, build_monomer_library, refine_atoms)
    from integrator.model.scaling.atomic_structure_factors import AtomicStructureFactors

    m = rs.read_mtz(str(mtz))
    hkl = m.get_hkls()
    st = gemmi.read_structure(a.start)
    names = sorted({r.name for ch in st[0] for r in ch})
    monlib = build_monomer_library(a.chem_data, names, out / "monlib")
    restraints = GeometryRestraints(a.start, monlib)
    print("restraints", restraints.counts, flush=True)
    rows = []
    for w in (float(x) for x in a.own_weights.split(",")):
        t0 = time.time()
        torch.manual_seed(0)
        at = AtomicStructureFactors(a.start, dmin=a.dmin, anisou="drop", solvent_units="e_per_A3",
                                    k_sol_init=0.40, B_sol_init=120.0)
        data = MergedAmplitudes.from_arrays(at, hkl, m["F"].to_numpy(float), m["SIGF"].to_numpy(float),
                                            m["R-free-flags"].to_numpy() == 1, m.spacegroup)
        cfg = RefineConfig(macro_cycles=a.macro_cycles, w_geometry=w, w_adp=w if w > 0 else 0.0)
        hist = refine_atoms(at, data, restraints if w > 0 else None, cfg)
        pdb = out / f"own_geom{w:g}.pdb"
        write_pdb(a.start, at.atom_pos_mu.detach().numpy(), at.atom_b_iso.detach().numpy(), pdb)
        rows.append({"model": f"own atom block, restraint weight {w:g}", "r_work": hist[-1]["r_work"],
                     "r_free": hist[-1]["r_free"], "seconds": round(time.time() - t0, 1),
                     **score(atoms(pdb), truth)})
        print(json.dumps(rows[-1]), flush=True)
    return rows


def write_pdb(template: str, xyz, b, out: Path) -> None:
    """The template with its non-hydrogen atoms' positions and B replaced, in file order."""
    import gemmi

    st = gemmi.read_structure(template)
    k = 0
    for ch in st[0]:
        for res in ch:
            for at in res:
                if at.element.name in ("H", "D"):
                    continue
                at.pos = gemmi.Position(*map(float, xyz[k]))
                at.b_iso = float(b[k])
                at.aniso = gemmi.SMat33f(0, 0, 0, 0, 0, 0)
                k += 1
    st.write_pdb(str(out))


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
    ap.add_argument("--engines", default="torchref", help="comma list of torchref, own")
    ap.add_argument("--chem-data", help="phenix chem_data directory (engine own: monomer library)")
    ap.add_argument("--own-weights", default="0,1", help="engine own: geometry weights, comma list")
    a = ap.parse_args()

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    mtz = prepare_mtz(a.mtz, a.flags, a.dmin, out / "data_with_flags.mtz")
    truth = atoms(a.truth)
    rows = [{"model": "start", **score(atoms(a.start), truth)}]
    if a.phenix:
        rows.append({"model": "phenix (pipeline refine2)", **score(atoms(a.phenix), truth)})

    if "torchref" in a.engines:
        rows += run_torchref(a, mtz, truth, out)
    if "own" in a.engines:
        rows += run_own(a, mtz, truth, out)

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
