"""How well SFcalculator's F from the TRUE atoms reproduces a simulation's true F, by solvent setting.

For a datsimx row the atoms the images were made from are known (`7lvc.pdb`), so the
gap between F_calc(true atoms) and the true |F| (`ground_truth.mtz`) is the error of the
structure-factor model alone: solvent, form factors, hydrogens. This evaluates it per
resolution shell (CC of F, and R after one overall scale) for:

    grid      the default `AtomicStructureFactors` solvent: k_sol in SFcalculator's
              grid-dependent units, mask zeroed at d <= 3 A
    none      no solvent
    e_per_A3  k_sol in e/A^3 (`solvent_units="e_per_A3"`) at --k-sol, --b-sol
    fitted    e_per_A3 with the falloff's parameters chosen to maximise the mean CC of
              the shells at d > 3 A, for `solvent_falloff` debye_waller (k_sol, B_sol)
              and sigmoid (k_sol, d_half, n; TorchRef's form)

The protein part and the mask are computed once; the falloff is applied through
`AtomicStructureFactors.solvent_scale`, so its definition lives in one place.

    uv run python scripts/sim_truth/solvent_unit_check.py --truth-pdb reference_data/7lvc.pdb \\
        --truth-mtz ground_truth.mtz --dmin 1.63 --out solvent_unit_check.csv
"""

from __future__ import annotations

import argparse
import csv
import itertools
import math

import numpy as np
import reciprocalspaceship as rs
import torch
from scipy.optimize import minimize

from integrator.model.scaling.atomic_structure_factors import AtomicStructureFactors, _softplus_inverse

SHELLS = ((1.63, 2.0), (2.0, 3.0), (3.0, 6.0), (6.0, 1e9))


def true_amplitudes(mtz_path: str) -> dict:
    gt = rs.read_mtz(mtz_path)
    gt = gt.assign(F=gt[["F(+)", "F(-)"]].astype(float).mean(axis=1, skipna=True))
    f = gt[["F"]].hkl_to_asu()["F"]
    return {tuple(map(int, k)): float(v) for k, v in f.items()}


class Evaluator:
    """F_protein (complex) and F_mask of one AtomicStructureFactors, against the true |F|."""

    def __init__(self, atoms: AtomicStructureFactors, truth: dict):
        self.atoms = atoms
        with torch.no_grad():
            atoms.sfcalc.atom_pos_orth = atoms.atom_pos_mu.detach()
            atoms.sfcalc.atom_b_iso = atoms.atom_b_iso.detach()
            self.fp = atoms.sfcalc.calc_fprotein(Return=True).detach().numpy()
        self.fm = atoms.F_mask.numpy() if atoms.bulk_solvent else np.zeros_like(self.fp)
        hasu = np.asarray(atoms.sfcalc.Hasu_array, dtype=int)
        self.d = atoms.d_hasu.numpy()
        self.ft = np.array([truth.get(tuple(r), np.nan) for r in hasu.tolist()])
        ok = np.isfinite(self.ft)
        self.sel = [ok & (self.d >= lo) & (self.d < hi) for lo, hi in SHELLS]

    def set(self, **p) -> None:
        a = self.atoms
        with torch.no_grad():
            if "k_sol" in p:
                a.raw_k_sol.copy_(_softplus_inverse(torch.tensor(max(p["k_sol"], 1e-6))))
            if "B_sol" in p:
                a.raw_B_sol.copy_(_softplus_inverse(torch.tensor(float(p["B_sol"]))))
            if "d_half" in p:
                a.log_ss_half.copy_(torch.tensor(math.log(1.0 / (4.0 * p["d_half"] ** 2))))
            if "n" in p:
                a.log_n_exp.copy_(torch.tensor(math.log(p["n"])))

    def score(self, **p) -> list[dict]:
        self.set(**p)
        with torch.no_grad():
            scale = self.atoms.solvent_scale().numpy()
        fc = np.abs(self.fp + scale * self.fm)
        out = []
        for (lo, hi), sel in zip(SHELLS, self.sel):
            a, t = fc[sel], self.ft[sel]
            k = np.sum(a * t) / np.sum(a * a)
            out.append({"d_lo": lo, "d_hi": hi, "n": int(sel.sum()), "cc_F": float(np.corrcoef(a, t)[0, 1]),
                        "r_F": float(np.sum(np.abs(k * a - t)) / np.sum(t))})
        return out

    def low_res_cc(self, **p) -> float:
        return float(np.mean([r["cc_F"] for r in self.score(**p) if r["d_lo"] >= 3.0]))


def fit(ev: Evaluator, names: tuple, grid: dict, to_x, from_x) -> dict:
    """Best grid point, then Nelder-Mead in transformed coordinates."""
    best = max((dict(zip(names, v)) for v in itertools.product(*(grid[n] for n in names))),
               key=lambda p: ev.low_res_cc(**p))
    res = minimize(lambda x: -ev.low_res_cc(**from_x(x)), to_x(best), method="Nelder-Mead",
                   options={"xatol": 1e-3, "fatol": 1e-6, "maxiter": 400})
    p = from_x(res.x)
    return p if ev.low_res_cc(**p) >= ev.low_res_cc(**best) else best


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--truth-pdb", required=True)
    ap.add_argument("--truth-mtz", required=True)
    ap.add_argument("--dmin", type=float, default=1.63)
    ap.add_argument("--k-sol", type=float, default=0.40, help="e/A^3")
    ap.add_argument("--b-sol", type=float, default=120.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    truth = true_amplitudes(a.truth_mtz)
    rows = []

    def add(label, ev, **p):
        for r in ev.score(**p):
            rows.append({"setting": label, **{("n_exp" if k == "n" else k): p.get(k, "") for k in ("k_sol", "B_sol", "d_half", "n")}, **r})

    common = dict(dmin=a.dmin, anisou="drop", bulk_solvent=True)
    grid = Evaluator(AtomicStructureFactors(a.truth_pdb, **common), truth)
    add("grid units, k 0.35, B 46 (default)", grid, k_sol=0.35, B_sol=46.0)
    add("none", grid, k_sol=0.0, B_sol=46.0)

    dw = Evaluator(AtomicStructureFactors(a.truth_pdb, solvent_units="e_per_A3", **common), truth)
    add("e/A^3, Debye-Waller", dw, k_sol=a.k_sol, B_sol=a.b_sol)
    p = fit(dw, ("k_sol", "B_sol"), {"k_sol": np.linspace(0.05, 0.8, 16), "B_sol": (20, 50, 100, 200, 400, 800)},
            lambda q: [q["k_sol"], math.log(q["B_sol"])],
            lambda x: {"k_sol": float(abs(x[0])), "B_sol": float(math.exp(x[1]))})
    add("e/A^3, Debye-Waller, fitted", dw, **p)

    sg = Evaluator(AtomicStructureFactors(a.truth_pdb, solvent_units="e_per_A3", solvent_falloff="sigmoid",
                                          **common), truth)
    add("e/A^3, sigmoid (TorchRef defaults)", sg, k_sol=0.35, d_half=3.59, n=5.0)
    p = fit(sg, ("k_sol", "d_half", "n"),
            {"k_sol": np.linspace(0.05, 0.8, 16), "d_half": (2.5, 3.5, 5.0, 7.0, 10.0), "n": (1.0, 2.0, 5.0, 10.0)},
            lambda q: [q["k_sol"], math.log(q["d_half"]), math.log(q["n"])],
            lambda x: {"k_sol": float(abs(x[0])), "d_half": float(math.exp(x[1])),
                       "n": float(min(max(math.exp(x[2]), 1.0), 20.0))})
    add("e/A^3, sigmoid, fitted", sg, **p)

    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for s in dict.fromkeys(r["setting"] for r in rows):
        rr = [r for r in rows if r["setting"] == s]
        par = " ".join(f"{k} {rr[0][k]:.3g}" for k in ("k_sol", "B_sol", "d_half", "n_exp") if rr[0][k] != "")
        print(f"{s:36s} {par:34s} "
              + "  ".join(f"{r['d_lo']}-: CC {r['cc_F']:.3f} R {r['r_F']:.3f}" for r in rr))


if __name__ == "__main__":
    main()
