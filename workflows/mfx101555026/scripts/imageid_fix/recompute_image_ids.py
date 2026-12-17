#!/usr/bin/env python
"""Repair image_id in an EXISTING merged data dir, writing a NEW dir. Old dir read-only.

Repository version of the one-time full-data repair of 2026-10-26
(archive_20261026/build_corrected_metadata.py), generalised: paths and
expected counts are arguments, and the shared rule/validator from
integrator.cli.utils.image_ids is used.

Only image_id and n_images change:
    image_id := rank of source_refl in sorted(set(source_refl))
    n_images := number of unique source_refl
Every other column, the column order and the row order are copied and
verified unchanged after reloading the written file.

NEW dir receives:
    metadata.npy            corrected
    dataset.yaml            copy
    counts.npy, masks.npy, concentration.npy, group_labels_*.npy, bg_prior_*.npy
                            SYMLINKS to the old dir (whichever exist)
    image_id_map.parquet    one row per physical frame (same columns as 2026-10-26)
    metadata_fix_report.json

Use only for data dirs merged by the OLD (pre-2026-11-10) merge script. Data
merged by the current merge script already has correct IDs.

Env: integrator env (numpy, pandas, pyarrow), PYTHONPATH=$REPO/src.
Full MFX data needs ~400 GB RAM (the 2026-10-26 run used a 400G milano node).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

from integrator.cli.utils.image_ids import assign_image_ids_from_source_refl, validate_image_ids

T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)


def sha256(p, bs=16 << 20):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(bs), b""):
            h.update(b)
    return h.hexdigest()


def frame_table(md, new_id, old_id, uniq_sorted):
    import pandas as pd

    n = len(new_id)
    df = pd.DataFrame({
        "image_id": new_id, "old_image_id": old_id,
        "image_num": np.asarray(md["image_num"], dtype=np.int64),
        "source_expt": pd.Categorical(md["source_expt"]),
        "wavelength": md["wavelength"], "row": np.arange(n),
    })
    g = df.groupby("image_id", sort=True)
    fr = pd.DataFrame({
        "source_refl": uniq_sorted,
        "n_rows": g.size().values,
        "first_row": g["row"].min().values,
        "last_row": g["row"].max().values,
        "image_num_nuniq": g["image_num"].nunique().values,
        "image_num": g["image_num"].first().values,
        "old_image_id_nuniq": g["old_image_id"].nunique().values,
        "old_image_id": g["old_image_id"].first().values,
        "source_expt_nuniq": g["source_expt"].nunique().values,
        "source_expt": g["source_expt"].first().astype(str).values,
        "wavelength_nuniq": g["wavelength"].nunique().values,
    })
    fr.insert(0, "image_id", np.arange(len(uniq_sorted)))
    fr["run"] = fr["source_refl"].str.slice(0, 5)
    fr["contiguous"] = (fr["last_row"] - fr["first_row"] + 1) == fr["n_rows"]
    return fr


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src-dir", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--expected-n-images", type=int)
    ap.add_argument("--expected-rows", type=int)
    a = ap.parse_args(argv)
    OLD, NEW = a.src_dir, a.out_dir
    if NEW.exists():
        sys.exit(f"REFUSING: {NEW} already exists")
    meta_path = OLD / "metadata.npy"
    sha_before = sha256(meta_path)

    md = np.load(meta_path, allow_pickle=True).item()
    keys = list(md.keys())
    n = len(md["source_refl"])
    log("loaded", n, "rows,", len(keys), "columns")
    if a.expected_rows is not None and n != a.expected_rows:
        sys.exit(f"rows {n} != expected {a.expected_rows}")
    for k in keys:
        if len(md[k]) != n:
            sys.exit(f"column {k} has {len(md[k])} rows, expected {n}")

    old_id = np.asarray(md["image_id"], dtype=np.int64)
    new_id, n_frames, uniq_sorted = assign_image_ids_from_source_refl(md["source_refl"])
    summary = validate_image_ids(new_id, md["source_refl"], n_frames, frame_index=md["image_num"],
                                 expected_n_images=a.expected_n_images)
    log("validated:", summary)
    fr = frame_table(md, new_id, old_id, uniq_sorted)
    chk = {
        "n_rows": int(n), "columns": keys,
        "old_unique_image_id": int(len(np.unique(old_id))),
        "new_unique_image_id": int(n_frames),
        "frames_single_source_expt": int((fr.source_expt_nuniq == 1).sum()),
        "frames_single_wavelength": int((fr.wavelength_nuniq == 1).sum()),
        "frames_rows_contiguous": int(fr.contiguous.sum()),
        "old_ids_with_collisions(>1 frame)": int((fr.groupby("old_image_id").size() > 1).sum()),
        "n_runs": int(fr.run.nunique()),
    }
    if chk["frames_single_source_expt"] != n_frames:
        sys.exit("some source_refl have more than one source_expt")

    NEW.mkdir(parents=True)
    out_md = {k: (new_id if k == "image_id" else np.full(n, n_frames, dtype=np.int64) if k == "n_images" else md[k])
              for k in keys}
    np.save(NEW / "metadata.npy", out_md)
    del out_md
    shutil.copy2(OLD / "dataset.yaml", NEW / "dataset.yaml")
    links = {}
    for p in sorted(OLD.iterdir()):
        if p.name in ("counts.npy", "masks.npy", "concentration.npy") or (
            p.suffix == ".npy" and p.name.startswith(("group_labels_", "bg_prior_"))
        ):
            os.symlink(p.resolve(), NEW / p.name)
            links[p.name] = str(p.resolve())
    fr.to_parquet(NEW / "image_id_map.parquet", index=False)

    nm = np.load(NEW / "metadata.npy", allow_pickle=True).item()
    if list(nm) != keys:
        sys.exit("column order changed")
    changed = []
    for k in keys:
        if k in ("image_id", "n_images"):
            continue
        x, y = nm[k], md[k]
        if x.dtype != y.dtype or not (np.array_equal(x, y) if x.dtype == object
                                      else np.array_equal(x, y, equal_nan=x.dtype.kind == "f")):
            changed.append(k)
    if changed:
        sys.exit(f"columns changed: {changed}")
    if sha256(meta_path) != sha_before:
        sys.exit("old metadata.npy changed during the run")

    rep = dict(chk, validation=summary, old_metadata=str(meta_path), old_metadata_sha256=sha_before,
               new_metadata=str(NEW / "metadata.npy"), new_metadata_sha256=sha256(NEW / "metadata.npy"),
               changed_columns=["image_id", "n_images"], symlinks=links,
               mapping_rule="image_id = index of source_refl in sorted(set(source_refl))")
    (NEW / "metadata_fix_report.json").write_text(json.dumps(rep, indent=2, default=str))
    log("DONE", NEW)


if __name__ == "__main__":
    main()
