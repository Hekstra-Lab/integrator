"""Profiles and shape parameters of a `streak_kmix_profile` run at initialisation and at every saved checkpoint.

A T0 or P2 profile is a function of the reflection's metadata alone (residual:
none, no shape posterior), so it is evaluated here from the checkpoint's
`surrogates.qp.*` weights and the shoebox metadata, with no forward pass of the
integrator. Per run (NAME=RUN_DIR, the training directory holding
`config_log.yaml` and `files/checkpoints/epoch=*.ckpt`) and per checkpoint, with
epoch -1 the initialisation:

    profile            (n_epochs, n_refl, side, side) for the reflections of
                       --examples (a dump_profile_truth_examples.py npz), on
                       their shoebox masks
    a, c, w, shift     the unpacked theta = theta0 + f(m) of those reflections:
                       along and across sds (px, before + 1/12), weights, centre
                       shift (px, along and across)
    theta0_*           the shared theta0 alone, unpacked the same way
    mask, xyzcal,      the example reflections' shoebox masks, predicted centroids,
    bbox_x0, bbox_y0,  window corners and wavelengths, and per run the beam centre and
    wavelength         floor, so a figure can rebuild each profile step by step
    all_*              over every reflection of the shoebox set: quartiles of
                       a_k, c_k and w_k, and the fraction of reflections whose
                       shift is within 10 % of max_shift, along and across

The initialisation is the run's config built afresh: theta0 is set by the window
and init_grid_scale alone, and f(m) starts with its last layer at sd 1e-3, so the
initial profile matches the run's own to that order (training was unseeded).

usage: python dump_kmix_training.py --run T0=RUN_DIR [--run ...]
           --examples profile_truth_examples_<ds>.npz --data SHOEBOX_DIR --out kmix_training_<ds>.npz
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import torch
import yaml

from integrator.registry import REGISTRY

KMIX = ("streak_kmix_profile", "streak_kmix_v2_profile")


def build(cfg: dict, sd: dict | None):
    q = cfg["surrogates"]["qp"]
    if q["name"] not in KMIX:
        raise SystemExit(f"{q['name']} is not a streak_kmix profile")
    torch.manual_seed(0)
    mod = REGISTRY["surrogates"][q["name"]](**q["args"])
    if getattr(mod, "residual", "none") != "none" or getattr(mod, "shape_posterior", "none") != "none" \
            or getattr(mod, "post", "none") != "none":
        raise SystemExit("only metadata-only profiles (residual none, no shape posterior) are evaluated here")
    if sd is not None:
        sub = {k[len("surrogates.qp."):]: v for k, v in sd.items() if k.startswith("surrogates.qp.")}
        mod.load_state_dict(sub, strict=True)
    return mod.eval()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", action="append", required=True, help="NAME=RUN_DIR")
    ap.add_argument("--examples", type=Path, required=True, help="dump_profile_truth_examples.py npz")
    ap.add_argument("--data", type=Path, required=True, help="shoebox dataset directory (metadata.npy, masks.npy)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    ex = np.load(a.examples, allow_pickle=True)
    m = np.load(a.data / "metadata.npy", allow_pickle=True).item()
    rid = np.asarray(m["refl_ids"]).astype(np.int64)
    row_of = {int(r): i for i, r in enumerate(rid)}
    rows = np.array([row_of[int(r)] for r in ex["refl_ids"]])
    side = int(ex["side"])
    masks = np.load(a.data / "masks.npy", mmap_mode="r")
    mask_ex = torch.as_tensor(np.asarray(masks[rows]).reshape(len(rows), -1).astype(np.float32))
    meta_all = {k: torch.as_tensor(np.asarray(v, dtype=np.float32)) for k, v in m.items()
                if np.asarray(v).dtype.kind in "fiub" and np.asarray(v).shape[:1] == rid.shape}
    meta_ex = {k: v[rows] for k, v in meta_all.items()}

    out = dict(refl_ids=np.asarray(ex["refl_ids"]), runs=np.array([s.split("=", 1)[0] for s in a.run]),
               mask=mask_ex.numpy().reshape(len(rows), side, side),
               xyzcal=np.stack([meta_ex["xyzcal.px.0"].numpy(), meta_ex["xyzcal.px.1"].numpy()], -1),
               bbox_x0=meta_ex["bbox.0"].numpy(), bbox_y0=meta_ex["bbox.2"].numpy(),
               wavelength=meta_ex["wavelength"].numpy())
    for spec in a.run:
        name, run_dir = spec.split("=", 1)
        run_dir = Path(run_dir)
        cfg = yaml.safe_load((run_dir / "config_log.yaml").read_text())
        cks = sorted((run_dir / "files" / "checkpoints").glob("epoch=*.ckpt"),
                     key=lambda p: int(re.search(r"epoch=(\d+)", p.name).group(1)))
        epochs = [-1] + [int(re.search(r"epoch=(\d+)", p.name).group(1)) for p in cks]
        acc: dict[str, list] = {}
        for ep, ck in zip(epochs, [None] + cks):
            sd = None if ck is None else torch.load(ck, map_location="cpu", weights_only=False)["state_dict"]
            qp = build(cfg, sd)
            with torch.no_grad():
                x = torch.zeros(len(rows), 1)
                prof = qp(x, metadata=meta_ex, mask=mask_ex).mean_profile.reshape(-1, side, side)
                _, th, _ = qp.prior_mean(meta_ex, torch.float32, "cpu")
                al, ac, w, sh = (v.numpy() for v in qp.unpack(th))
                t0 = [v.numpy() for v in qp.unpack(qp.theta0)]
                _, th_all, _ = qp.prior_mean(meta_all, torch.float32, "cpu")
                A, C, W, S = (v.numpy() for v in qp.unpack(th_all))
            near = 0.9 * qp.max_shift
            vals = dict(profile=prof.numpy(), a=al, c=ac, w=w, shift=sh,
                        theta0_a=t0[0], theta0_c=t0[1], theta0_w=t0[2], theta0_shift=t0[3],
                        all_a_q=np.quantile(A, [0.25, 0.5, 0.75], axis=0),
                        all_c_q=np.quantile(C, [0.25, 0.5, 0.75], axis=0),
                        all_w_q=np.quantile(W, [0.25, 0.5, 0.75], axis=0),
                        all_shift_at_bound=(np.abs(S) >= near).mean(axis=0),
                        all_shift_q=np.quantile(np.abs(S), [0.5, 0.9, 0.99], axis=0))
            for k, v in vals.items():
                acc.setdefault(k, []).append(v)
            print(f"{name} epoch {ep}: median along {np.median(A, 0).round(2)}, across {np.median(C, 0).round(2)}, "
                  f"weights {np.median(W, 0).round(2)}, shift at bound {vals['all_shift_at_bound'].round(3)}")
        out[f"{name}_epochs"] = np.array(epochs)
        out[f"{name}_max_shift"] = np.array(qp.max_shift)
        out[f"{name}_cap"] = np.array(qp.cap)
        out[f"{name}_floor"] = np.array(qp.base_floor / (side * side))
        out[f"{name}_beam_center"] = np.array(qp.beam_center)
        for k, v in acc.items():
            out[f"{name}_{k}"] = np.stack(v)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, **out)
    print(a.out)


if __name__ == "__main__":
    main()
