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

--laue --images N cuts a laue-dials stills dataset to its first N images BY
RANK of `image_num`, the convention of the MTZ BATCH column laue-dials writes
and careless's image_id: hewl_1118 stores image_num as an offset (0-999, 992
distinct values) while integrated_HEWL_anom_0999.mtz numbers the same images
1-992, so the 360-image reference (`BATCH <= 360`, data/1118/run_360.sbatch) is
the first 360 distinct image_num values, not image_num < 360. Every per-
reflection array (.npy or .pt, leading dimension n) is cut, dataset-level files
are linked, and there is no DIALS step: the reference is the laue-dials MTZ cut
by the same rule.

usage: python scripts/mono/subset_frames.py --laue --src <laue dataset> --dst <new dir> --images 360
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


def _load_any(p: Path):
    if p.suffix == ".npy":
        return np.load(p, allow_pickle=True)
    import torch

    return torch.load(p, weights_only=False)


def _cut(v, keep: np.ndarray, n: int):
    """Rows `keep` of an array, tensor or dict of them with leading dimension n; None if not per-reflection."""
    if isinstance(v, dict):
        out = {k: _cut(x, keep, n) for k, x in v.items()}
        return out if all(o is not None for o in out.values()) and out else None
    shape = getattr(v, "shape", None)
    if shape is None or len(shape) == 0 or shape[0] != n:
        return None
    if hasattr(v, "numpy") and not isinstance(v, np.ndarray):
        import torch

        return v[torch.as_tensor(keep)]
    return np.asarray(v)[keep]


def subset_laue(a) -> None:
    src, dst = a.src.resolve(), a.dst.resolve()
    if dst.exists() and any(dst.iterdir()):
        raise SystemExit(f"{dst} exists and is not empty")
    dst.mkdir(parents=True, exist_ok=True)
    mfile = src / "metadata.npy" if (src / "metadata.npy").exists() else src / "metadata.pt"
    meta = _load_any(mfile)
    if isinstance(meta, np.ndarray):
        meta = meta.item()
    img = np.asarray(meta["image_num"]).astype(np.int64)
    n = len(img)
    uniq = np.unique(img)
    if a.images > len(uniq):
        raise SystemExit(f"--images {a.images} but the dataset has {len(uniq)} images")
    rank = np.searchsorted(uniq, img)
    keep = np.flatnonzero(rank < a.images)
    print(f"keeping {len(keep):,} of {n:,} reflections: images of rank < {a.images}, "
          f"image_num {uniq[0]}-{uniq[a.images - 1]} of {uniq[0]}-{uniq[-1]} ({len(uniq)} images)")

    for name in ("counts.npy", "masks.npy"):
        subset_rows(src / name, dst / name, keep, a.chunk)
        print(f"  {name}")
    cut, linked = [], []
    for p in sorted(src.iterdir()):
        if p.name in ("counts.npy", "masks.npy", "dataset.yaml") or p.is_dir():
            continue
        if p.suffix in (".npy", ".pt") and p.stat().st_size > 0:
            try:
                v = _load_any(p)
            except Exception:
                v = None
            if isinstance(v, np.ndarray) and v.dtype == object and v.shape == ():
                v = v.item()
            c = None if v is None else _cut(v, keep, n)
            if c is not None:
                if p.suffix == ".npy":
                    np.save(dst / p.name, c, allow_pickle=isinstance(c, dict))
                else:
                    import torch

                    torch.save(c, dst / p.name)
                cut.append(p.name)
                continue
        if p.suffix in (".npy", ".pt", ".yaml", ".refl"):
            os.symlink(p, dst / p.name)
            linked.append(p.name)
    print(f"  cut {cut}")
    print(f"  linked {linked}")

    from integrator.cli.make_shoeboxes import _stats_from_memmap

    spec = yaml.safe_load((src / "dataset.yaml").read_text())
    spec["n_reflections"] = int(len(keep))
    spec["stats"] = _stats_from_memmap(dst / "counts.npy", dst / "masks.npy")
    (dst / "dataset.yaml").write_text(yaml.safe_dump(spec, sort_keys=False))
    (dst / "subset.yaml").write_text(yaml.safe_dump({
        "source": str(src), "rule": f"rank of image_num < {a.images} (laue-dials BATCH <= {a.images})",
        "image_num_kept": [int(uniq[0]), int(uniq[a.images - 1])],
        "n_source": n, "n_kept": int(len(keep)), "cut": cut, "linked": linked,
    }, sort_keys=False))
    print(f"wrote {dst}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--dst", type=Path, required=True)
    ap.add_argument("--frame-max", type=float, default=None, help="keep xyzcal.px.2 < this")
    ap.add_argument("--laue", action="store_true",
                    help="laue-dials stills: keep the first --images images by rank of image_num")
    ap.add_argument("--images", type=int, default=None, help="with --laue: number of images to keep")
    ap.add_argument("--dials-refl", type=Path, default=None,
                    help="DIALS integrated.refl; default: integrated.refl beside the source's expt_file")
    ap.add_argument("--chunk", type=int, default=20_000)
    a = ap.parse_args()
    if a.laue:
        if a.images is None:
            raise SystemExit("--laue needs --images")
        return subset_laue(a)
    if a.frame_max is None:
        raise SystemExit("--frame-max is required without --laue")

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
