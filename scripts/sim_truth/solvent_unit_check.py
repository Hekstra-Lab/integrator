"""How well SFcalculator's F from the TRUE atoms reproduces a simulation's true F, by solvent setting.

For a datsimx row the atoms the images were made from are known (`7lvc.pdb`), so the
gap between F_calc(true atoms) and the true |F| (`ground_truth.mtz`) is the error of the
structure-factor model alone: solvent, form factors, hydrogens. This evaluates it per
resolution shell (CC of F, and R after one overall scale) for:

    grid      the default `AtomicStructureFactors` solvent: k_sol in SFcalculator's
              grid-dependent units, mask zeroed at d <= 3 A
    e_per_A3  k_sol in e/A^3 (`solvent_units="e_per_A3"`), at the given k_sol, B_sol
    fitted    e_per_A3 with k_sol, B_sol chosen on a grid to maximise CC at d > 3 A
    none      no solvent

    uv run python scripts/sim_truth/solvent_unit_check.py --truth-pdb reference_data/7lvc.pdb \\
        --truth-mtz ground_truth.mtz --dmin 1.63 --out solvent_unit_check.csv
"""

from __future__ import annotations

import argparse
import csv

import numpy as np
import reciprocalspaceship as rs
import torch

from integrator.model.scaling.atomic_structure_factors import AtomicStructureFactors, _softplus_inverse

SHELLS = ((1.63, 2.0), (2.0, 3.0), (3.0, 6.0), (6.0, 1e9))


def true_amplitudes(mtz_path: str) -> dict:
    gt = rs.read_mtz(mtz_path)
    gt = gt.assign(F=gt[["F(+)", "F(-)"]].astype(float).mean(axis=1, skipna=True))
    f = gt[["F"]].hkl_to_asu()["F"]
    return {tuple(map(int, k)): float(v) for k, v in f.items()}


def score(atoms: AtomicStructureFactors, k: float, b: float, truth: dict) -> list[dict]:
    with torch.no_grad():
        # the stable inverse: log(expm1(x)) overflows float32 above x ~ 88
        atoms.raw_k_sol.copy_(_softplus_inverse(torch.tensor(max(k, 1e-6))))
        atoms.raw_B_sol.copy_(_softplus_inverse(torch.tensor(float(b))))
        fc = atoms.f_sq().sqrt().numpy()
    hasu = np.asarray(atoms.sfcalc.Hasu_array, dtype=int)
    d = atoms.d_hasu.numpy()
    ft = np.array([truth.get(tuple(r), np.nan) for r in hasu.tolist()])
    ok = np.isfinite(ft)
    out = []
    for lo, hi in SHELLS:
        sel = ok & (d >= lo) & (d < hi)
        a, t = fc[sel], ft[sel]
        kscale = np.sum(a * t) / np.sum(a * a)
        out.append({"d_lo": lo, "d_hi": hi, "n": int(sel.sum()), "cc_F": float(np.corrcoef(a, t)[0, 1]),
                    "r_F": float(np.sum(np.abs(kscale * a - t)) / np.sum(t))})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--truth-pdb", required=True)
    ap.add_argument("--truth-mtz", required=True)
    ap.add_argument("--dmin", type=float, default=1.63)
    ap.add_argument("--k-sol", type=float, default=0.40, help="e/A^3; datsimx's mmtbx default")
    ap.add_argument("--b-sol", type=float, default=120.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    truth = true_amplitudes(a.truth_mtz)
    rows = []

    def add(label, atoms, k, b):
        for r in score(atoms, k, b, truth):
            rows.append({"setting": label, "k_sol": k, "B_sol": b, **r})

    grid = AtomicStructureFactors(a.truth_pdb, dmin=a.dmin, anisou="drop", bulk_solvent=True)
    add("grid, k 0.35, B 46 (default)", grid, 0.35, 46.0)
    add("none", grid, 0.0, 46.0)
    for cut in (3.0, 0.0):
        phys = AtomicStructureFactors(a.truth_pdb, dmin=a.dmin, anisou="drop", bulk_solvent=True,
                                      solvent_units="e_per_A3", solvent_dmin_nonzero=cut)
        add(f"e_per_A3, mask zeroed below {cut} A", phys, a.k_sol, a.b_sol)
        best = None
        for k in np.linspace(0.0, 0.6, 25):
            for b in (20, 40, 60, 80, 100, 120, 160, 200):
                cc = np.mean([r["cc_F"] for r in score(phys, k, float(b), truth) if r["d_lo"] >= 3.0])
                if best is None or cc > best[0]:
                    best = (cc, float(k), float(b))
        add(f"e_per_A3 fitted, mask zeroed below {cut} A", phys, best[1], best[2])

    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{'setting':42s} {'k_sol':>6s} {'B_sol':>6s} " + " ".join(f"{lo}-{hi if hi < 1e8 else 'inf'}" for lo, hi in SHELLS))
    for s in dict.fromkeys(r["setting"] for r in rows):
        rr = [r for r in rows if r["setting"] == s]
        print(f"{s:42s} {rr[0]['k_sol']:6.3f} {rr[0]['B_sol']:6.0f} "
              + "  ".join(f"CC {r['cc_F']:.3f} R {r['r_F']:.3f}" for r in rr))


if __name__ == "__main__":
    main()
