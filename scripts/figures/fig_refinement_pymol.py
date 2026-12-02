"""PyMOL renders of an svae_refinement run's atomic model moving over training.

Reads the output of `dump_refinement_trajectory.py` (pulled to
docs/figures/data/refinement_trajectory/ by `pull_figdata.sh refine_traj`):
`trajectory_<method>.pdb`, one MODEL per checkpoint (MODEL 1 = the starting
model) with the distance to the true atom in the occupancy column, and
`truth.pdb`. Writes, under docs/figures/sim/refinement/:

  <method>_distance_start.png, <method>_distance_final.png
      cartoon and sticks coloured by |x - x_true| on one fixed scale
      (0 to --dmax A, blue to red; by default the start's 95th percentile), the true model as thin grey lines;
  <method>_arrows.png
      for the --n-arrows atoms whose distance to the truth fell most, an arrow
      from the starting position along the refined displacement (marine) and
      one along the displacement to the true position (grey), both magnified
      --magnify times; an arrow that lies on its grey partner moved the right way;
  <method>_frames/frame_XXX.png and <method>_trajectory.mp4
      one frame per checkpoint, coloured as above, with ffmpeg when on PATH.

The shifts are a tenth of an angstrom, so the arrows are magnified and say so
in their file's caption line printed on completion; the distance colouring is
not magnified.

This renders images rather than a figTeX plot, so it runs in the `pymol`
micromamba env (pymol-open-source from conda-forge), not through figtex:

    ~/micromamba/envs/pymol/bin/python scripts/figures/fig_refinement_pymol.py \\
        --data docs/figures/data/refinement_trajectory --method svaeref_isoB
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path

import gemmi
import numpy as np

REPO = Path(__file__).resolve().parents[2]


def _models(path: Path):
    st = gemmi.read_structure(str(path))
    X = [np.array([a.pos.tolist() for ch in m for r in ch for a in r]) for m in st]
    D = [np.array([a.occ for ch in m for r in ch for a in r]) for m in st]
    names = [
        (ch.name, r.seqid.num, r.name, a.name) for ch in st[0] for r in ch for a in r
    ]
    return X, D, names


def _arrow(start, vec, color, radius=0.12):
    """CGO cylinder plus cone from `start` along `vec`."""
    from pymol import cgo

    end = start + vec
    n = np.linalg.norm(vec)
    if n < 1e-6:
        return []
    head = end - 0.3 * vec / max(n, 1e-6) * min(n, 1.0)
    return [
        cgo.CYLINDER, *start, *head, radius, *color, *color,
        cgo.CONE, *head, *end, radius * 2.2, 0.0, *color, *color, 1.0, 0.0,
    ]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, default=REPO / "docs/figures/data/refinement_trajectory")
    ap.add_argument("--method", required=True)
    ap.add_argument("--out", type=Path, default=REPO / "docs/figures/sim/refinement")
    ap.add_argument("--dmax", type=float, default=None,
                    help="top of the distance colour scale, A; default the 95th percentile of the start's distances")
    ap.add_argument("--magnify", type=float, default=10.0)
    ap.add_argument("--n-arrows", type=int, default=60)
    ap.add_argument("--width", type=int, default=1600)
    ap.add_argument("--height", type=int, default=1200)
    args = ap.parse_args()

    import pymol

    pymol.finish_launching(["pymol", "-qc"])
    from pymol import cmd

    traj = args.data / f"trajectory_{args.method}.pdb"
    truth = args.data / "truth.pdb"
    X, D, names = _models(traj)
    if args.dmax is None:
        args.dmax = float(np.percentile(D[0], 95))
    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    cmd.bg_color("white")
    cmd.set("ray_opaque_background", 1)
    cmd.set("cartoon_transparency", 0.55)
    cmd.set("stick_radius", 0.14)
    cmd.load(str(truth), "truth")
    cmd.hide("everything", "truth")
    cmd.show("lines", "truth and not hydro")
    cmd.color("grey70", "truth")
    cmd.load(str(traj), "traj")
    cmd.split_states("traj", prefix="f")
    cmd.delete("traj")
    frames = sorted(cmd.get_names("objects", 0, "f*"))

    def style(obj):
        cmd.hide("everything", obj)
        cmd.show("cartoon", obj)
        cmd.show("sticks", f"{obj} and not hydro and not name N+C+O")
        cmd.spectrum("q", "blue_white_red", obj, minimum=0.0, maximum=args.dmax)

    for f in frames:
        style(f)
        cmd.disable(f)
    cmd.orient(frames[0])
    view = cmd.get_view()

    def render(obj, path):
        for f in frames:
            cmd.disable(f)
        cmd.enable(obj)
        cmd.set_view(view)
        cmd.png(str(path), width=args.width, height=args.height, dpi=300, ray=1)

    render(frames[0], out / f"{args.method}_distance_start.png")
    render(frames[-1], out / f"{args.method}_distance_final.png")

    fdir = out / f"{args.method}_frames"
    fdir.mkdir(exist_ok=True)
    for i, f in enumerate(frames):
        render(f, fdir / f"frame_{i:03d}.png")
    mp4 = out / f"{args.method}_trajectory.mp4"
    if shutil.which("ffmpeg"):
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-framerate", "4", "-i", str(fdir / "frame_%03d.png"),
             "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", "-pix_fmt", "yuv420p", str(mp4)],
            check=True,
        )

    # arrows on the atoms that improved most
    T = np.array([a.pos.tolist() for ch in gemmi.read_structure(str(truth))[0] for r in ch for a in r])
    x0, x1 = X[0], X[-1]
    gain = np.linalg.norm(x0 - T, axis=1) - np.linalg.norm(x1 - T, axis=1)
    pick = np.argsort(gain)[::-1][: args.n_arrows]
    obj = []
    for i in pick:
        obj += _arrow(x0[i], args.magnify * (x1[i] - x0[i]), (0.12, 0.35, 0.75))
        obj += _arrow(x0[i], args.magnify * (T[i] - x0[i]), (0.6, 0.6, 0.6), radius=0.07)
    cmd.load_cgo(obj, "arrows")
    for f in frames:
        cmd.disable(f)
    cmd.enable(frames[0])
    cmd.hide("sticks", frames[0])
    cmd.color("grey90", frames[0])
    cmd.set_view(view)
    cmd.png(str(out / f"{args.method}_arrows.png"), width=args.width, height=args.height, dpi=300, ray=1)

    cos = np.einsum("ij,ij->i", x1 - x0, T - x0) / (
        np.linalg.norm(x1 - x0, axis=1) * np.linalg.norm(T - x0, axis=1) + 1e-12
    )
    print(f"{args.method}: {len(frames)} frames; distance scale 0-{args.dmax:.2f} A; "
          f"arrows on the {len(pick)} most-improved atoms, magnified {args.magnify}x; "
          f"median cos(refined shift, shift to truth) over all atoms {np.median(cos):.2f}, "
          f"over the arrowed atoms {np.median(cos[pick]):.2f}; "
          f"top atoms {[names[i] for i in pick[:5]]}")
    print(f"wrote {out}/{args.method}_*.png" + (f" and {mp4}" if mp4.exists() else ""))


if __name__ == "__main__":
    main()
