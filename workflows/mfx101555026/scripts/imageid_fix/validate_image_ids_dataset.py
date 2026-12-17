#!/usr/bin/env python
"""Validate image_id in an MFX data dir and/or chunk dir. READ-ONLY.

Fails (exit 1) unless image_id is a dense, one-to-one, canonical map of
source_refl (image_id = rank of source_refl in sorted(set(source_refl))).

  --data-dir D    D/metadata.npy (make_shoeboxes / merge output). Full row-level
                  check incl. one image_num per source_refl. Loads the whole
                  pickle (full MFX data: ~18 GB file, needs ~60 GB RAM).
  --chunk-dir C   C/chunk_*/metadata.npz (image_id) + strings.parquet
                  (source_refl) from integrator.preprocess; checks the global
                  (source_refl, image_id) pairs, manifest.yaml n_images and,
                  if present, wilson_bg_running_sums.npy n_images.
  --image-id-map P  optional image_id_map.parquet to compare against.
  --expected-n-images N

Env: integrator env (numpy, pandas, pyarrow, pyyaml), PYTHONPATH=$REPO/src.
Example (full data, on a compute node):
  python validate_image_ids_dataset.py \
     --chunk-dir $BASE/..._corrected_imageid_p13defect8/chunks_sqrt_squareplus \
     --image-id-map $BASE/..._corrected_imageid_p13defect8/image_id_map.parquet \
     --expected-n-images 124975 --out /tmp/imageid_check.json
"""

from __future__ import annotations

import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from integrator.cli.utils.image_ids import ImageIdError, validate_image_ids


def _chunk_pairs(chunk: str):
    import pandas as pd

    c = Path(chunk)
    with np.load(c / "metadata.npz") as m:
        ids = np.asarray(m["image_id"]).astype(np.int64)
    src = pd.read_parquet(c / "strings.parquet", columns=["source_refl"])["source_refl"].to_numpy(object)
    if len(src) != len(ids):
        raise ImageIdError(f"{c.name}: {len(src)} source_refl vs {len(ids)} image_id rows")
    df = pd.DataFrame({"source_refl": src, "image_id": ids}).drop_duplicates()
    return c.name, len(ids), df


def check_data_dir(d: Path, expected):
    md = np.load(d / "metadata.npy", allow_pickle=True).item()
    return validate_image_ids(
        md["image_id"], md["source_refl"], md.get("n_images"),
        frame_index=md.get("image_num"), expected_n_images=expected,
    )


def check_chunk_dir(c: Path, expected, workers: int):
    import pandas as pd
    import yaml

    chunks = sorted(str(p) for p in c.glob("chunk_*") if p.is_dir())
    if not chunks:
        raise ImageIdError(f"no chunk_* dirs in {c}")
    if workers <= 1:
        parts = [_chunk_pairs(ch) for ch in chunks]
    else:
        with Pool(workers) as pool:
            parts = pool.map(_chunk_pairs, chunks, chunksize=8)
    n_rows = sum(p[1] for p in parts)
    pairs = pd.concat([p[2] for p in parts], ignore_index=True).drop_duplicates()
    n_img = int(pairs["source_refl"].nunique())
    summary = validate_image_ids(
        pairs["image_id"].to_numpy(), pairs["source_refl"].to_numpy(object), n_img,
        expected_n_images=expected,
    )
    summary["n_rows"] = int(n_rows)
    summary["n_chunks"] = len(chunks)
    man = yaml.safe_load((c / "manifest.yaml").read_text()) if (c / "manifest.yaml").exists() else None
    if man is not None:
        summary["manifest_n_images"] = man.get("n_images")
        if man.get("n_images") != n_img:
            raise ImageIdError(f"manifest n_images {man.get('n_images')} != {n_img}")
    w = c / "wilson_bg_running_sums.npy"
    if w.exists():
        wn = int(np.load(w, allow_pickle=True).item()["n_images"])
        summary["wilson_bg_n_images"] = wn
        if wn != n_img:
            raise ImageIdError(f"wilson_bg_running_sums n_images {wn} != {n_img}")
    return summary, pairs


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path)
    ap.add_argument("--chunk-dir", type=Path)
    ap.add_argument("--image-id-map", type=Path)
    ap.add_argument("--expected-n-images", type=int)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", type=Path, help="optional JSON report (refuses to overwrite)")
    a = ap.parse_args(argv)
    if not (a.data_dir or a.chunk_dir):
        ap.error("give --data-dir and/or --chunk-dir")
    if a.out and a.out.exists():
        sys.exit(f"refusing to overwrite {a.out}")

    R, ok = {}, True
    try:
        if a.data_dir:
            R["data_dir"] = {"path": str(a.data_dir), **check_data_dir(a.data_dir, a.expected_n_images)}
        if a.chunk_dir:
            s, pairs = check_chunk_dir(a.chunk_dir, a.expected_n_images, a.workers)
            R["chunk_dir"] = {"path": str(a.chunk_dir), **s}
            if a.image_id_map:
                import pandas as pd

                ref = pd.read_parquet(a.image_id_map, columns=["image_id", "source_refl"])
                got = dict(zip(pairs["source_refl"], pairs["image_id"]))
                exp = dict(zip(ref["source_refl"], ref["image_id"].astype(np.int64)))
                same = got == exp
                R["image_id_map_equal"] = bool(same)
                if not same:
                    raise ImageIdError(f"chunk image_id differs from {a.image_id_map}")
    except ImageIdError as e:
        R["error"] = str(e)
        ok = False
    R["PASS"] = ok
    text = json.dumps(R, indent=1, default=str)
    print(text)
    if a.out:
        a.out.write_text(text)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
