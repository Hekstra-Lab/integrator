"""Merge the per-task outputs of make_shoeboxes_allruns_024_rg101_16array.sh.

Each Slurm task (chunk_<T>_start_<S>_n_<N>/) is a complete make_shoeboxes
--mfx output: counts.npy, masks.npy, metadata.npy. This script concatenates
them into one data dir and recomputes the GLOBAL image_id.

image_id (fixed 2026-11-10)
---------------------------
image_id = index of source_refl in sorted(set(source_refl)) over ALL merged
rows, via integrator.cli.utils.image_ids (the same rule as
make_shoeboxes._add_image_id_metadata). n_images = number of unique
source_refl. The result is validated (dense, one-to-one, one image_num per
source_refl) and the merge fails otherwise.

Earlier versions used the rank of image_index / image_num. That value is
per-run-local (r0271 frame 1418 and r0284 frame 1418 are different frames),
which gave 35,330 IDs for 124,975 frames in the July full-data merge.
image_num is still stored, unchanged, as a column; it is never used as an ID.

Row order
---------
--chunk-order is REQUIRED because it defines row order (refl_ids, and through
preprocess the train/val split and chunk layout):
  lexicographic  sorted(glob("chunk_*")) on full names: chunk_0, chunk_10,
                 ..., chunk_15, chunk_1, chunk_2, ..., chunk_9 ("chunk_10_"
                 sorts before "chunk_1_" because "0" < "_"). This is what the July
                 2026 full-data merge (commit a4d3533) used; required to
                 reproduce mfx_shoebox_allruns_269_289_no275_024_rg101 rows.
  numeric        chunk_0, chunk_1, ..., chunk_15 (by task number).
image_id does not depend on the order.

Other behaviour (unchanged from the July version): metadata keys present in
every task are kept (sorted key order), concatenated in chunk order;
refl_ids = 0..N-1 (int64); image_num = int64 copy of image_index/image_num;
stats.raw, concentration.npy and dataset.yaml as before.

Safety: refuses to write into an --out-dir that already has any output file.

Usage (cctbx or integrator env; needs numpy, pyyaml, pandas optional):
  PYTHONPATH=$REPO/src python merge_allruns_024_rg101_shoebox_chunks.py \
      --chunks-dir $BASE/mfx_shoebox_allruns_269_289_no275_024_rg101_chunks \
      --out-dir    $BASE/<NEW_DATA_DIR> \
      --chunk-order lexicographic --expected-tasks 16 \
      --expected-n-images 124975
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml
from numpy.lib.format import open_memmap

from integrator.cli.utils.image_ids import (
    assign_image_ids_from_source_refl,
    validate_image_ids,
)

OUTPUT_FILES = ("counts.npy", "masks.npy", "metadata.npy", "concentration.npy", "dataset.yaml")
ROW_CHUNK_SIZE = 10000


def chunk_number(path: Path) -> int:
    """Slurm task number from names such as chunk_3_start_939_n_313."""
    return int(path.name.split("_")[1])


def order_task_dirs(dirs, chunk_order: str):
    if chunk_order == "lexicographic":
        return sorted(dirs)
    if chunk_order == "numeric":
        return sorted(dirs, key=chunk_number)
    raise ValueError(f"unknown chunk order {chunk_order!r}")


def merge_metadata(all_meta: list[dict], total_rows: int) -> dict:
    """Concatenate per-task metadata and assign global image_id / n_images.

    Pure function (no I/O) so it can be unit-tested on synthetic metadata.
    """
    common_keys = set(all_meta[0].keys())
    for metadata in all_meta[1:]:
        common_keys &= set(metadata.keys())
    common_keys = sorted(common_keys)

    merged = {key: np.concatenate([np.asarray(m[key]) for m in all_meta], axis=0) for key in common_keys}
    for key, value in merged.items():
        if len(value) != total_rows:
            raise ValueError(f"merged metadata key {key!r} has {len(value)} rows, expected {total_rows}")

    merged["refl_ids"] = np.arange(total_rows, dtype=np.int64)

    # Keep the per-run-local frame number as a plain column (unchanged
    # behaviour). It is NOT used to build image_id.
    if "image_index" in merged:
        frame_key = "image_index"
    elif "image_num" in merged:
        frame_key = "image_num"
    else:
        raise KeyError("Metadata has neither image_index nor image_num")
    merged["image_num"] = np.asarray(merged[frame_key], dtype=np.int64)

    if "source_refl" not in merged:
        raise KeyError(
            "merged metadata has no source_refl; cannot build a global image_id "
            "(image_num is per-run-local and collides across runs)"
        )
    image_id, n_images, _ = assign_image_ids_from_source_refl(merged["source_refl"])
    merged["image_id"] = image_id
    merged["n_images"] = np.full(total_rows, n_images, dtype=np.int64)
    return merged


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--chunks-dir", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--chunk-order", required=True, choices=["lexicographic", "numeric"])
    ap.add_argument("--expected-tasks", type=int, default=16)
    ap.add_argument("--expected-n-images", type=int, default=None)
    ap.add_argument("--allow-missing-tasks", action="store_true",
                    help="merge even if fewer than --expected-tasks completed (default: fail)")
    a = ap.parse_args(argv)

    out = a.out_dir
    existing = [f for f in OUTPUT_FILES if (out / f).exists()]
    if existing:
        sys.exit(f"REFUSING: {out} already contains {existing}; choose a new --out-dir")
    if out.resolve() == a.chunks_dir.resolve() or a.chunks_dir.resolve() in out.resolve().parents:
        sys.exit("REFUSING: --out-dir must not be inside --chunks-dir")

    good_dirs = []
    for dataset_dir in order_task_dirs(a.chunks_dir.glob("chunk_*"), a.chunk_order):
        needed = [dataset_dir / "counts.npy", dataset_dir / "masks.npy", dataset_dir / "metadata.npy"]
        if all(p.exists() for p in needed):
            good_dirs.append(dataset_dir)
        else:
            print(f"SKIP missing final files: {dataset_dir}")
    if not good_dirs:
        sys.exit(f"No completed dataset folders found in {a.chunks_dir}")
    if len(good_dirs) != a.expected_tasks:
        msg = f"expected {a.expected_tasks} completed tasks, found {len(good_dirs)}"
        if not a.allow_missing_tasks:
            sys.exit("ERROR: " + msg)
        print("WARNING:", msg)

    print(f"Datasets to merge ({a.chunk_order} order):")
    for d in good_dirs:
        print(" ", d)

    # ---- inspect shapes and metadata
    total_rows, n_pixels, counts_dtype, all_meta = 0, None, None, []
    for d in good_dirs:
        counts = np.load(d / "counts.npy", mmap_mode="r")
        masks = np.load(d / "masks.npy", mmap_mode="r")
        metadata = np.load(d / "metadata.npy", allow_pickle=True).item()
        print(d.name, "counts:", counts.shape, "masks:", masks.shape)
        if counts.ndim != 2:
            raise ValueError(f"Expected 2D counts array in {d}, got shape {counts.shape}")
        if masks.shape != counts.shape:
            raise ValueError(f"Mask/count shape mismatch in {d}: {masks.shape} versus {counts.shape}")
        if n_pixels is None:
            n_pixels, counts_dtype = counts.shape[1], counts.dtype
        elif counts.shape[1] != n_pixels:
            raise ValueError(f"Pixel-count mismatch in {d}: {counts.shape[1]} versus {n_pixels}")
        n_rows = counts.shape[0]
        for key, value in metadata.items():
            try:
                value_length = len(value)
            except TypeError:
                continue
            if value_length != n_rows:
                raise ValueError(f"Metadata key {key!r} in {d} has {value_length} rows, but counts has {n_rows}")
        total_rows += n_rows
        all_meta.append(metadata)
    print("Total rows:", total_rows, " pixels/shoebox:", n_pixels, " dtype:", counts_dtype)

    # ---- metadata first (cheap; fail before writing the large arrays)
    merged_meta = merge_metadata(all_meta, total_rows)
    del all_meta
    summary = validate_image_ids(
        merged_meta["image_id"],
        merged_meta["source_refl"],
        merged_meta["n_images"],
        frame_index=merged_meta["image_num"],
        expected_n_images=a.expected_n_images,
    )
    print("image_id validation:", json.dumps(summary))

    out.mkdir(parents=True, exist_ok=True)

    # ---- counts / masks
    counts_out = open_memmap(out / "counts.npy", mode="w+", dtype=counts_dtype, shape=(total_rows, n_pixels))
    masks_out = open_memmap(out / "masks.npy", mode="w+", dtype=np.bool_, shape=(total_rows, n_pixels))
    row0 = 0
    for d in good_dirs:
        counts = np.load(d / "counts.npy", mmap_mode="r")
        masks = np.load(d / "masks.npy", mmap_mode="r")
        row1 = row0 + counts.shape[0]
        print(f"Copying {d.name}: rows {row0}:{row1}")
        counts_out[row0:row1] = counts
        masks_out[row0:row1] = masks
        row0 = row1
    counts_out.flush()
    masks_out.flush()
    del counts_out, masks_out

    np.save(out / "metadata.npy", merged_meta)

    # ---- raw stats over valid pixels
    counts = np.load(out / "counts.npy", mmap_mode="r")
    masks = np.load(out / "masks.npy", mmap_mode="r")
    s, s2, nvalid = 0.0, 0.0, 0
    for start in range(0, total_rows, ROW_CHUNK_SIZE):
        end = min(start + ROW_CHUNK_SIZE, total_rows)
        c = counts[start:end].astype(np.float64, copy=False)
        valid = c[masks[start:end].astype(bool, copy=False)]
        s += valid.sum(dtype=np.float64)
        s2 += np.square(valid, dtype=np.float64).sum(dtype=np.float64)
        nvalid += valid.size
    if nvalid == 0:
        raise RuntimeError("No valid pixels found while computing statistics")
    mean = s / nvalid
    var = max(s2 / nvalid - mean * mean, 0.0)
    stats = {"raw": [float(mean), float(var)]}
    print("Raw stats:", stats)

    # ---- concentration
    conc = open_memmap(out / "concentration.npy", mode="w+", dtype=np.float32, shape=(total_rows,))
    for start in range(0, total_rows, ROW_CHUNK_SIZE):
        end = min(start + ROW_CHUNK_SIZE, total_rows)
        conc[start:end] = (counts[start:end].astype(np.float32, copy=False) * masks[start:end]).sum(
            axis=1, dtype=np.float32
        )
    conc.flush()
    del conc

    dataset_yaml = {
        "geometry": {"d": 1, "h": 25, "w": 25},
        "n_reflections": int(total_rows),
        "polychromatic": False,
        "anscombe": False,
        "files": {"counts": "counts.npy", "masks": "masks.npy", "reference": "metadata.npy"},
        "crystal": None,
        "stats": stats,
        "refl_file": None,
    }
    with open(out / "dataset.yaml", "w", encoding="utf-8") as stream:
        yaml.safe_dump(dataset_yaml, stream, sort_keys=False)

    # ---- final validation from disk
    fc = np.load(out / "counts.npy", mmap_mode="r")
    fm = np.load(out / "masks.npy", mmap_mode="r")
    md = np.load(out / "metadata.npy", allow_pickle=True).item()
    if fc.shape != fm.shape or fc.shape[0] != total_rows or len(md["refl_ids"]) != total_rows:
        raise RuntimeError("Final row counts / shapes are inconsistent")
    final = validate_image_ids(
        md["image_id"], md["source_refl"], md["n_images"],
        frame_index=md["image_num"], expected_n_images=a.expected_n_images,
    )
    report = {"chunks_dir": str(a.chunks_dir), "out_dir": str(out), "chunk_order": a.chunk_order,
              "task_dirs": [d.name for d in good_dirs], "n_rows": int(total_rows),
              "image_id_validation": final, "stats_raw": stats["raw"]}
    (out / "merge_report.json").write_text(json.dumps(report, indent=1))
    print("\nMerge completed successfully:", json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
