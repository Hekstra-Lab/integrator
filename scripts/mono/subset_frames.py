"""A monochromatic shoebox dataset cut to its first frames, with the DIALS reference cut the same way.

Keeps every reflection whose predicted centroid frame `xyzcal.px.2` is below
--frame-max, and writes beside it everything the training and scoring chain
reads, so a model trained on the subset and DIALS's own integration of the same
frames go through one identical `dials.scale` -> `dials.merge` -> phenix -> peaks
chain:

    counts.npy, masks.npy,      the kept rows, in the source order
    metadata.npy, concentration.npy, group_labels_*.npy
    dataset.yaml                the source's, with n_reflections and the
                                normalisation stats recomputed over the kept rows
                                (`make_shoeboxes._stats_from_memmap`); refl_file
                                stays the source's, because the prediction writer
                                selects its rows by `refl_ids`, which are kept
    subset.yaml                 where the subset came from and the rule
    processing_config.yaml      the source's, with expt_file the sliced
                                experiment list below and the three reference
                                entries pointing at the reference run's outputs
    dials_ref/<expt>            the experiment list sliced to images
                                1..frame_max by `dials.slice_sequence`
                                (the crystal model is scan-varying, so the scan
                                is not cut by hand)
    dials_ref/run/              a run directory holding DIALS's integrated.refl
                                cut by the same `xyzcal.px` z < frame_max rule, as
                                `predictions/dials/preds_dials_f<frame_max>.refl`,
                                for `SKIP_PREDICT=1 03_pipeline.sh`

The source's dataset-level files (bg_prior*, asu_id_to_hkl.pt, crystal.yaml,
the Hermite basis) are linked, not recomputed. Per-reflection files the two
configs here do not read (metadata_sh.npy, metadata_aliased.pt, friedel_pairs/)
are not carried; a config that needs them fails on the missing file.

usage: python scripts/mono/subset_frames.py --src <scaling_dataset> --dst <new dir> --frame-max 720
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import yaml
from numpy.lib.format import open_memmap

LINKED = ("bg_prior_1.npy", "bg_prior_20.npy", "bg_prior_30.npy", "bg_prior.pt", "asu_id_to_hkl.pt",
          "crystal.yaml", "hermite_profile_basis_30.pt")


def subset_rows(src: Path, dst: Path, keep: np.ndarray, chunk: int) -> None:
    a = np.load(src, mmap_mode="r")
    out = open_memmap(dst, mode="w+", dtype=a.dtype, shape=(len(keep),) + a.shape[1:])
    for i in range(0, len(keep), chunk):
        idx = keep[i:i + chunk]
        out[i:i + len(idx)] = a[idx]
    out.flush()
    del out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--dst", type=Path, required=True)
    ap.add_argument("--frame-max", type=float, required=True, help="keep xyzcal.px.2 < this")
    ap.add_argument("--dials-refl", type=Path, default=None,
                    help="DIALS integrated.refl; default: integrated.refl beside the source's expt_file")
    ap.add_argument("--chunk", type=int, default=20_000)
    a = ap.parse_args()

    src, dst = a.src.resolve(), a.dst.resolve()
    if dst.exists() and any(dst.iterdir()):
        raise SystemExit(f"{dst} exists and is not empty")
    dst.mkdir(parents=True, exist_ok=True)
    tag = f"f{int(a.frame_max)}"

    meta = np.load(src / "metadata.npy", allow_pickle=True).item()
    n = int(np.asarray(meta["refl_ids"]).shape[0])
    keep = np.flatnonzero(np.asarray(meta["xyzcal.px.2"]) < a.frame_max)
    print(f"keeping {len(keep):,} of {n:,} reflections (xyzcal.px.2 < {a.frame_max})")

    # per-reflection arrays
    for name in ("counts.npy", "masks.npy"):
        subset_rows(src / name, dst / name, keep, a.chunk)
        print(f"  {name}")
    np.save(dst / "metadata.npy",
            {k: (np.asarray(v)[keep] if np.asarray(v).shape[:1] == (n,) else v) for k, v in meta.items()},
            allow_pickle=True)
    for p in sorted(src.glob("group_labels_*.npy")) + [src / "concentration.npy"]:
        if p.exists():
            arr = np.load(p, allow_pickle=False)
            if arr.shape[:1] != (n,):
                raise SystemExit(f"{p} has {arr.shape[0]} rows, not {n}")
            np.save(dst / p.name, arr[keep])
            print(f"  {p.name}")
    for name in LINKED:
        if (src / name).exists():
            os.symlink(src / name, dst / name)

    # dataset.yaml with the count and the stats of the kept rows
    from integrator.cli.make_shoeboxes import _stats_from_memmap

    spec = yaml.safe_load((src / "dataset.yaml").read_text())
    spec["n_reflections"] = int(len(keep))
    spec["stats"] = _stats_from_memmap(dst / "counts.npy", dst / "masks.npy")
    (dst / "dataset.yaml").write_text(yaml.safe_dump(spec, sort_keys=False))
    print(f"  dataset.yaml: stats {spec['stats']}")

    # DIALS: the experiment list sliced to the kept images, and integrated.refl cut by the same rule
    proc = yaml.safe_load((src / "processing_config.yaml").read_text())
    expt = Path(proc["expt_file"])
    refl = a.dials_refl or expt.with_name("integrated.refl")
    ref = dst / "dials_ref"
    pred = ref / "run" / "predictions" / "dials"
    pred.mkdir(parents=True)
    sliced = ref / f"{expt.stem}_{tag}.expt"
    subprocess.run(["dials.slice_sequence", str(expt), f"image_range=1 {int(a.frame_max)}",
                    f"output.experiments={sliced}"], cwd=ref, check=True)

    from dials.array_family import flex

    rt = flex.reflection_table.from_file(str(refl))
    z = rt["xyzcal.px"].parts()[2]
    rt = rt.select(z < a.frame_max)
    out_refl = pred / f"preds_dials_{tag}.refl"
    rt.as_file(str(out_refl))
    print(f"  {out_refl}: {len(rt):,} DIALS reflections")
    (ref / "run" / "run_paths.yaml").write_text(yaml.safe_dump({"predictions_dir": str(pred.parent)}))

    done = pred / "dials"  # where process_single.py writes for this .refl
    proc["expt_file"] = str(sliced)
    proc["dials_merge_html"] = str(done / "merged.html")
    proc["phenix_refine_log"] = str(done / "phenix_out" / "refine_001.log")
    proc["anomalous_peaks"] = str(done / "phenix_out" / "peaks.csv")
    (dst / "processing_config.yaml").write_text(yaml.safe_dump(proc, sort_keys=False))
    shutil.copy2(src / "processing_config.yaml", dst / "processing_config.source.yaml")

    (dst / "subset.yaml").write_text(yaml.safe_dump({
        "source": str(src), "rule": f"xyzcal.px.2 < {a.frame_max}", "n_source": n, "n_kept": int(len(keep)),
        "dials_refl": str(refl), "dials_refl_kept": int(len(rt)), "expt_sliced": str(sliced),
    }, sort_keys=False))
    print(f"wrote {dst}")


if __name__ == "__main__":
    main()
