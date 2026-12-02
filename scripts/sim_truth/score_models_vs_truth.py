"""Atomic models against the model a simulation was made from: positions and B-factors.

For each `name=pdb`, the non-hydrogen atoms are matched to the true model on
(chain, residue number, residue name, atom name, altloc) and, per model, one
row is appended to --out (long format, `method` and `dataset` keys):

    n                 matched atoms
    rmsd, rmsd_protein, median_dist, p90_dist   |x - x_true| in A, all atoms and amino acids
    frac_within_0p1   fraction of atoms within 0.1 A of the truth
    b_err_mean, b_err_sd   B - B_true in A^2

This scores a refinement where the truth is known, which R-free cannot do on
its own: R-free mixes the model with the data it was refined against. RMSD
alone hides the shape of the error, since a refinement that puts most atoms
on the truth and a few far off and one that moves every atom part way can
share an RMSD (phenix pass 2 against svae_refinement's atoms on mos005: 0.211
against 0.178 A RMSD, 0.032 against 0.138 A median), so the median, the 90th
percentile and the fraction within 0.1 A are reported beside it.

    python scripts/sim_truth/score_models_vs_truth.py --truth reference_data/7lvc.pdb \\
        --method svaeref --dataset mos005_pc_m0_default --out models_vs_truth.csv \\
        start=reference_data/shaken_7lvc_noh.pdb own=final_svaeref.pdb phenix=refine2/refined_2.pdb
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import gemmi
import numpy as np

_PROTEIN = {
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
}
COLUMNS = ["method", "dataset", "model", "n", "rmsd", "rmsd_protein", "median_dist", "p90_dist",
           "frac_within_0p1", "b_err_mean", "b_err_sd"]


def atoms(path) -> dict:
    st = gemmi.read_structure(str(path))
    return {
        (c.chain.name, c.residue.seqid.num, c.residue.name, c.atom.name, c.atom.altloc):
            (np.array(c.atom.pos.tolist()), c.atom.b_iso)
        for c in st[0].all() if c.atom.element.name not in ("H", "D")
    }


def score(model: dict, truth: dict) -> dict:
    keys = [k for k in model if k in truth]
    if not keys:
        raise SystemExit("no atom of the model matches the truth")
    d = np.array([np.linalg.norm(model[k][0] - truth[k][0]) for k in keys])
    db = np.array([model[k][1] - truth[k][1] for k in keys])
    prot = np.array([k[2] in _PROTEIN for k in keys])
    return {
        "n": len(keys),
        "rmsd": math.sqrt((d**2).mean()),
        "rmsd_protein": math.sqrt((d[prot] ** 2).mean()) if prot.any() else float("nan"),
        "median_dist": float(np.median(d)),
        "p90_dist": float(np.percentile(d, 90)),
        "frac_within_0p1": float((d < 0.1).mean()),
        "b_err_mean": float(db.mean()),
        "b_err_sd": float(db.std()),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("models", nargs="+", help="name=pdb")
    ap.add_argument("--truth", required=True)
    ap.add_argument("--method", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out", required=True, help="long CSV, appended to")
    a = ap.parse_args()
    truth = atoms(a.truth)
    out = Path(a.out)
    new = not out.exists()
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS)
        if new:
            w.writeheader()
        for spec in a.models:
            name, path = spec.split("=", 1)
            row = {"method": a.method, "dataset": a.dataset, "model": name, **score(atoms(path), truth)}
            w.writerow(row)
            print(f"{a.method} {name:10s} rmsd {row['rmsd']:.3f} median {row['median_dist']:.3f} "
                  f"p90 {row['p90_dist']:.3f} within 0.1 A {row['frac_within_0p1']:.2f} "
                  f"B err {row['b_err_mean']:+.1f} +- {row['b_err_sd']:.1f}")


if __name__ == "__main__":
    main()
