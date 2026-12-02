"""The atomic model of an svae_refinement run over training, as PDBs and a table.

For each checkpoint of each run (`name=run_dir`), the atom posterior means and
B-factors are written into a copy of the starting model, one MODEL per epoch,
MODEL 0 being the start itself:

    <out>/trajectory_<name>.pdb    B column = refined B (8 pi^2 sigma^2),
                                   occupancy column = |x - x_true| in A
    <out>/truth.pdb                the true model restricted to the same atoms (with --truth)
    <out>/final_<name>.pdb         the last checkpoint as a scoreable model: occupancy 1,
                                   the B-factors its F_calc used (see below)
    <out>/refinement_trajectory.csv  long format, one row per (method, epoch)

The atoms are matched to the truth on (chain, residue number, insertion code,
residue name, atom name, altloc); every atom of the starting model must match.
The order is the starting model's own, which is the order SFcalculator reads
and so the order of `atoms.atom_pos_mu`.

The CSV's columns: rmsd_truth (all matched atoms), rmsd_truth_protein (amino
acids only), shift_start (RMSD from the starting model), b_mean, sigma_a at
s^2 = 0, s^2_max / 2 and s^2_max (the Chebyshev domain ends and midpoint),
k_sol, B_sol; with `method` and `dataset` key columns.

Run on the cluster with the integrator-sfc interpreter; only the outputs
travel (pull_figdata.sh refine_traj).

    python scripts/figures/dump_refinement_trajectory.py \\
        svaeref=$S/integrator_runs/svaeref_mos005_geom_both \\
        svaeref_isoB=$S/integrator_runs/svaeref_mos005_geom_both_isoB \\
        --start reference_data/shaken_7lvc_noh.pdb --truth reference_data/7lvc.pdb \\
        --dataset mos005_pc_m0_default --out $PF/mos005/figdata_svaeref/trajectory
"""

from __future__ import annotations

import argparse
import csv
import glob
import math
import re
from pathlib import Path

import gemmi
import numpy as np
import torch
import torch.nn.functional as F
import yaml

EIGHT_PI_SQ = 8.0 * math.pi**2
_PROTEIN = {
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
}


def _key(chain, res, atom):
    return (chain.name, res.seqid.num, res.seqid.icode, res.name, atom.name, atom.altloc)


def _atoms(st: gemmi.Structure):
    return [(_key(ch, res, at), at) for ch in st[0] for res in ch for at in res]


def _chebyshev(x: torch.Tensor, n: int) -> torch.Tensor:
    t = [torch.ones_like(x), x]
    for _ in range(2, n):
        t.append(2.0 * x * t[-1] - t[-2])
    return torch.stack(t[:n], dim=-1)


def _epoch(path: str) -> int:
    return int(re.search(r"epoch=(\d+)", path).group(1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("runs", nargs="+", help="name=run_dir")
    ap.add_argument("--start", required=True, help="the starting model the run refined")
    ap.add_argument("--truth", default=None,
                    help="the model the data were simulated from; without it the distance columns are empty")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    start = gemmi.read_structure(args.start)
    start.setup_entities()
    keys = [k for k, _ in _atoms(start)]
    S0 = np.stack([np.array(a.pos.tolist()) for _, a in _atoms(start)])
    protein = np.array([k[3] in _PROTEIN for k in keys])
    T = None
    if args.truth is not None:
        truth = gemmi.read_structure(args.truth)
        truth_pos = {k: np.array(a.pos.tolist()) for k, a in _atoms(truth)}
        missing = [k for k in keys if k not in truth_pos]
        if missing:
            raise SystemExit(f"{len(missing)} start atoms have no truth atom, e.g. {missing[:3]}")
        T = np.stack([truth_pos[k] for k in keys])
        # the truth restricted to the start's atoms, in the start's order
        t_only = start.clone()
        for (_, at), x in zip(_atoms(t_only), T, strict=True):
            at.pos = gemmi.Position(*x)
            at.aniso = gemmi.SMat33f(0, 0, 0, 0, 0, 0)
        t_only.write_pdb(str(out / "truth.pdb"))

    rows = []
    for spec in args.runs:
        name, run_dir = spec.split("=", 1)
        paths = yaml.safe_load(open(Path(run_dir) / "run_paths.yaml"))
        cfg = yaml.safe_load(open(paths["config"]))
        dmin = float(cfg["integrator"]["args"]["dmin"])
        s_sq_max = 1.0 / (4.0 * dmin**2)
        ckpts = sorted(glob.glob(f"{paths['log_dir']}/checkpoints/epoch=*.ckpt"), key=_epoch)
        if not ckpts:
            raise SystemExit(f"{name}: no checkpoints under {paths['log_dir']}")

        traj = gemmi.Structure()
        traj.cell, traj.spacegroup_hm = start.cell, start.spacegroup_hm
        frames = [(-1, S0, np.array([a.b_iso for _, a in _atoms(start)]), None)]
        for ck in ckpts:
            sd = torch.load(ck, map_location="cpu", weights_only=False)["state_dict"]
            mu = sd["atoms.atom_pos_mu"].numpy()
            sigma = F.softplus(sd["atoms.atom_raw_sigma"]) + 1e-6
            b = (EIGHT_PI_SQ * sigma.pow(2)).numpy()
            frames.append((_epoch(ck), mu, b, sd))

        for i, (ep, X, B, sd) in enumerate(frames):
            model = start[0].clone()
            model.num = i + 1  # MODEL 1 is the start, MODEL n+1 the n-th checkpoint
            dist = np.linalg.norm(X - T, axis=1) if T is not None else np.full(len(X), np.nan)
            atoms = [a for ch in model for res in ch for a in res]
            for at, x, bb, dd in zip(atoms, X, B, dist, strict=True):
                at.pos = gemmi.Position(*x)
                at.b_iso = float(bb)
                at.occ = float(dd) if T is not None else 1.0
                at.aniso = gemmi.SMat33f(0, 0, 0, 0, 0, 0)
            traj.add_model(model)
            row = {
                "method": name,
                "dataset": args.dataset,
                "epoch": ep,
                "rmsd_truth": float(np.sqrt((dist**2).mean())),
                "rmsd_truth_protein": float(np.sqrt((dist[protein] ** 2).mean())),
                "shift_start": float(np.sqrt(((X - S0) ** 2).sum(1).mean())),
                "b_mean": float(B.mean()),
            }
            if sd is not None:
                c = sd["sigma_a_coef"]
                xs = torch.tensor([-1.0, 0.0, 1.0])
                sa = torch.sigmoid(_chebyshev(xs, len(c)) @ c)
                row.update(
                    sigma_a_s0=float(sa[0]), sigma_a_mid=float(sa[1]), sigma_a_smax=float(sa[2]),
                    k_sol=float(F.softplus(sd["atoms.raw_k_sol"])) if "atoms.raw_k_sol" in sd else float("nan"),
                    B_sol=float(F.softplus(sd["atoms.raw_B_sol"])) if "atoms.raw_B_sol" in sd else float("nan"),
                    s_sq_max=s_sq_max,
                )
            rows.append(row)
        traj.write_pdb(str(out / f"trajectory_{name}.pdb"))

        # the last checkpoint as a model phenix can score: occupancies 1, and
        # the B-factors the run's F_calc used -- its refined isotropic B under
        # `atom_anisou: drop`, the starting model's ANISOU otherwise, because
        # SFcalculator then ignored the isotropic B
        anisou = cfg["integrator"]["args"].get("atom_anisou", "keep")
        final = start.clone()
        _, X, B, _ = frames[-1]
        for (_, at), x, bb in zip(_atoms(final), X, B, strict=True):
            at.pos = gemmi.Position(*x)
            at.occ = 1.0
            if anisou == "drop":
                at.b_iso = float(bb)
                at.aniso = gemmi.SMat33f(0, 0, 0, 0, 0, 0)
        final.write_pdb(str(out / f"final_{name}.pdb"))

        last = rows[-1]
        print(f"{name}: {len(frames)} models, rmsd to truth {rows[-len(frames)]['rmsd_truth']:.3f} -> "
              f"{last['rmsd_truth']:.3f} A, written {out / f'trajectory_{name}.pdb'} and final_{name}.pdb "
              f"(atom_anisou {anisou})")

    cols = ["method", "dataset", "epoch", "rmsd_truth", "rmsd_truth_protein", "shift_start", "b_mean",
            "sigma_a_s0", "sigma_a_mid", "sigma_a_smax", "k_sol", "B_sol", "s_sq_max"]
    with open(out / "refinement_trajectory.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in cols})
    print(f"wrote {out / 'refinement_trajectory.csv'} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
