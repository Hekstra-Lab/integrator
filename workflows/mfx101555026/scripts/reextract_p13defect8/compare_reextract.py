#!/usr/bin/env python
"""Compare the true p13defect8 re-extraction with the existing datasets. READ-ONLY.

Writes only --out (JSON). Env: integrator-cuda-dev-v2, PYTHONPATH=$REPO/src.

Expected (if calibration constants are unchanged since July):
  re-extraction == mask-only derivation (fix A, ..._corrected_imageid_p13defect8)
  bit for bit, at every level, except the manifest's source_data_dir and the
  merge-only files (merge_report.json; no image_id_map.parquet).

R1 tasks   : 16 task dirs, same names and row counts as the July tasks
R2 merged  : rows 115,146,952; merge_report image_id validation PASS;
             counts.npy  == July counts.npy        (calibration unchanged)
             masks.npy   == fix A masks.npy        (== July masks minus 8 px)
             metadata    == fix A metadata, every column (incl. image_id,
                            detector_mask path) ; image_id == corrected map
             concentration.npy == fix A ; dataset.yaml stats vs fix A
R3 chunks  : manifest fields == fix A except source_data_dir; n_chunks 2303,
             rows / train / val counts; required files in every chunk;
             counts/shoebox/mask/metadata.npz/strings.parquet == fix A;
             no defect pixel valid; train/val labels == fix A;
             bg_prior_1.npy values == corrected (16-thread) ;
             Wilson B/G: n_images 124,975, finite, 0 fallbacks, == fix A
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

BASE = Path("/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx")
NEW = BASE / "mfx_shoebox_allruns_269_289_no275_024_rg101_p13defect8_reextract"
TASKS = BASE / "mfx_shoebox_allruns_269_289_no275_024_rg101_p13defect8_reextract_tasks"
JULY_TASKS = BASE / "mfx_shoebox_allruns_269_289_no275_024_rg101_chunks"
JULY = BASE / "mfx_shoebox_allruns_269_289_no275_024_rg101"
CORR = BASE / "mfx_shoebox_allruns_269_289_no275_024_rg101_corrected_imageid"
FIXA = BASE / "mfx_shoebox_allruns_269_289_no275_024_rg101_corrected_imageid_p13defect8"
SUB = "chunks_sqrt_squareplus"
N_ROWS, N_IMAGES, N_CHUNKS, N_TRAIN, N_VAL = 115_146_952, 124_975, 2303, 92_117_222, 23_029_730
DEFECT = [(13, 160, 135), (13, 158, 134), (13, 159, 134), (13, 160, 134),
          (13, 159, 135), (13, 161, 135), (13, 162, 136), (13, 163, 136)]
W = H = 25
CHUNK_FILES = ("counts.npy", "shoebox.npy", "mask.npy", "metadata.npz", "strings.parquet")
BLOCK = 2_000_000
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def rows(p):
    return int(np.load(p, mmap_mode="r").shape[0])


def r1_tasks():
    new = sorted(d.name for d in TASKS.glob("chunk_*"))
    old = sorted(d.name for d in JULY_TASKS.glob("chunk_*"))
    per = {n: {"rows_new": rows(TASKS / n / "counts.npy"), "rows_july": rows(JULY_TASKS / n / "counts.npy")}
           for n in new if (JULY_TASKS / n).exists()}
    ok = new == old and len(new) == 16 and all(v["rows_new"] == v["rows_july"] for v in per.values())
    return {"n_tasks": len(new), "names_equal_july": new == old, "per_task_rows": per, "ok": bool(ok)}


def cmp_big(a_path, b_path, kind):
    a = np.load(a_path, mmap_mode="r")
    b = np.load(b_path, mmap_mode="r")
    out = {"shape_new": list(a.shape), "shape_ref": list(b.shape), "dtype_equal": a.dtype == b.dtype}
    if a.shape != b.shape:
        out["equal"] = False
        return out
    n_rows_diff = n_el_diff = 0
    max_abs = 0.0
    first = None
    for s in range(0, a.shape[0], BLOCK):
        x, y = np.asarray(a[s:s + BLOCK]), np.asarray(b[s:s + BLOCK])
        d = x != y
        if d.any():
            rd = d.reshape(d.shape[0], -1).any(1)
            n_rows_diff += int(rd.sum())
            n_el_diff += int(d.sum())
            if first is None:
                first = int(s + np.flatnonzero(rd)[0])
            if kind == "float":
                max_abs = max(max_abs, float(np.nanmax(np.abs(x.astype(np.float64) - y.astype(np.float64)))))
    out.update({"equal": n_el_diff == 0, "n_rows_differ": n_rows_diff, "n_elements_differ": n_el_diff,
                "first_row_differ": first})
    if kind == "float":
        out["max_abs_diff"] = max_abs
    return out


def r2_merged():
    import yaml

    R = {}
    rep = json.loads((NEW / "merge_report.json").read_text())
    R["merge_report"] = {"chunk_order": rep.get("chunk_order"), "n_rows": rep.get("n_rows"),
                         "image_id_validation": rep.get("image_id_validation")}
    log("R2 counts vs July")
    R["counts_vs_july"] = cmp_big(NEW / "counts.npy", JULY / "counts.npy", "float")
    log("R2 masks vs fix A")
    R["masks_vs_fixA"] = cmp_big(NEW / "masks.npy", FIXA / "masks.npy", "bool")
    R["concentration_vs_fixA"] = cmp_big(NEW / "concentration.npy", FIXA / "concentration.npy", "float")
    yn = yaml.safe_load((NEW / "dataset.yaml").read_text())
    ya = yaml.safe_load((FIXA / "dataset.yaml").read_text())
    sn, sa = np.array(yn["stats"]["raw"]), np.array(ya["stats"]["raw"])
    R["dataset_yaml"] = {"stats_raw_new": sn.tolist(), "stats_raw_fixA": sa.tolist(),
                         "max_rel_diff": float(np.max(np.abs(sn - sa) / np.abs(sa))),
                         "n_reflections_equal": yn["n_reflections"] == ya["n_reflections"]}
    log("R2 metadata vs fix A (loads both pickles)")
    mn = np.load(NEW / "metadata.npy", allow_pickle=True).item()
    ma = np.load(FIXA / "metadata.npy", allow_pickle=True).item()
    cols = {}
    for k in sorted(set(mn) | set(ma)):
        if k not in mn or k not in ma:
            cols[k] = "missing in " + ("new" if k not in mn else "fixA")
            continue
        x, y = np.asarray(mn[k]), np.asarray(ma[k])
        if x.shape != y.shape:
            cols[k] = f"shape {x.shape} vs {y.shape}"
        elif x.dtype != y.dtype:
            cols[k] = f"dtype {x.dtype} vs {y.dtype}" + ("" if np.array_equal(x, y) else " and values differ")
        elif not (np.array_equal(x, y) if x.dtype == object else np.array_equal(x, y, equal_nan=x.dtype.kind == "f")):
            cols[k] = f"values differ ({int((x != y).sum())} rows)"
    R["metadata_vs_fixA"] = {"n_columns_new": len(mn), "n_columns_fixA": len(ma),
                             "key_order_equal": list(mn) == list(ma), "differences": cols,
                             "equal": not cols, "n_rows": int(len(mn["image_id"]))}
    import pandas as pd

    imap = pd.read_parquet(CORR / "image_id_map.parquet", columns=["image_id", "source_refl"])
    got = pd.DataFrame({"source_refl": mn["source_refl"], "image_id": mn["image_id"]}).drop_duplicates()
    R["image_id_vs_corrected_map"] = {
        "equal": bool(dict(zip(got.source_refl, got.image_id)) == dict(zip(imap.source_refl, imap.image_id))),
        "n_images": int(got.source_refl.nunique())}
    ok = (R["counts_vs_july"]["equal"] and R["masks_vs_fixA"]["equal"] and R["metadata_vs_fixA"]["equal"]
          and R["image_id_vs_corrected_map"]["equal"] and R["metadata_vs_fixA"]["n_rows"] == N_ROWS
          and (R["merge_report"]["image_id_validation"] or {}).get("n_images") == N_IMAGES
          and R["merge_report"]["chunk_order"] == "lexicographic")
    R["ok"] = bool(ok)
    return R


def defect_positions(panel, x0, y0):
    rr, cc = [], []
    for p, x, y in DEFECT:
        s = np.flatnonzero((panel == p) & (x0 <= x) & (x < x0 + W) & (y0 <= y) & (y < y0 + H))
        rr.append(s)
        cc.append((y - y0[s]) * W + (x - x0[s]))
    return np.concatenate(rr).astype(np.int64), np.concatenate(cc).astype(np.int64)


def check_chunk(name):
    import polars as pl

    n, a = NEW / SUB / name, FIXA / SUB / name
    r = {"chunk": name, "errors": []}
    try:
        missing = [f for f in CHUNK_FILES if not (n / f).exists()]
        if missing:
            r["errors"].append(f"missing {missing}")
            return r
        for f in ("counts.npy", "shoebox.npy", "mask.npy"):
            if not np.array_equal(np.load(n / f), np.load(a / f)):
                r["errors"].append(f"{f} differs from fix A")
        with np.load(n / "metadata.npz") as x, np.load(a / "metadata.npz") as y:
            if sorted(x.files) != sorted(y.files):
                r["errors"].append("metadata.npz keys differ")
            dk = [k for k in x.files if k in y.files and not np.array_equal(x[k], y[k], equal_nan=x[k].dtype.kind == "f")]
            if dk:
                r["errors"].append(f"metadata.npz differs: {dk}")
            md = {k: x[k] for k in ("panel", "bbox.0", "bbox.2", "is_train", "is_val")}
        if not pl.read_parquet(n / "strings.parquet").equals(pl.read_parquet(a / "strings.parquet")):
            r["errors"].append("strings.parquet differs")
        m = np.load(n / "mask.npy")
        dr, dc = defect_positions(md["panel"].astype(np.int64), md["bbox.0"].astype(np.int64), md["bbox.2"].astype(np.int64))
        r["n_rows"] = int(m.shape[0])
        r["n_defect_px_valid"] = int(m[dr, dc].sum())
        r["n_train"], r["n_val"] = int(md["is_train"].sum()), int(md["is_val"].sum())
    except Exception as e:  # noqa: BLE001
        r["errors"].append(repr(e)[:300])
    return r


def r3_chunks(nproc):
    import yaml

    mn = yaml.safe_load((NEW / SUB / "manifest.yaml").read_text())
    ma = yaml.safe_load((FIXA / SUB / "manifest.yaml").read_text())
    fields = {k: mn.get(k) == ma.get(k) for k in ma if k != "source_data_dir"}
    R = {"manifest": {"fields_equal_fixA_except_source": fields, "all_equal": all(fields.values()),
                      "source_data_dir": mn.get("source_data_dir"),
                      "source_data_dir_ok": mn.get("source_data_dir") == str(NEW),
                      "n_chunks": mn["n_chunks"], "n_valid_rows": mn["n_valid_rows"],
                      "n_train": mn["n_train"], "n_val": mn["n_val"], "n_images": mn["n_images"],
                      "transform": mn["transform"], "n_bins": mn["n_bins"], "chunk_size": mn["chunk_size"],
                      "split": mn["split"]}}
    names = [c["dir"] for c in mn["chunks"]]
    log("R3 chunk-by-chunk vs fix A:", len(names))
    with get_context("spawn").Pool(nproc) as pool:
        res = list(pool.imap(check_chunk, names, chunksize=4))
    bad = [r for r in res if r["errors"]]
    R["chunks"] = {"n_checked": len(res), "n_with_errors": len(bad), "errors_sample": bad[:10],
                   "total_rows": sum(r.get("n_rows", 0) for r in res),
                   "total_train": sum(r.get("n_train", 0) for r in res),
                   "total_val": sum(r.get("n_val", 0) for r in res),
                   "defect_px_still_valid": sum(r.get("n_defect_px_valid", 0) for r in res)}
    top = {f: sha(NEW / SUB / f) == sha(FIXA / SUB / f) for f in ("train_labels.csv", "val_labels.csv")}
    bn = np.load(NEW / SUB / "bg_prior_1.npy", allow_pickle=True).item()
    bc = np.load(CORR / SUB / "bg_prior_1.npy", allow_pickle=True).item()
    top["bg_prior_values_equal_corrected"] = all(np.array_equal(bn[k], bc[k]) for k in bc)
    top["bg_prior_new"] = {k: float(v) for k, v in bn.items()}
    wn = np.load(NEW / SUB / "wilson_bg_running_sums.npy", allow_pickle=True).item()
    wa = np.load(FIXA / SUB / "wilson_bg_running_sums.npy", allow_pickle=True).item()
    top["wilson"] = {"n_images": int(wn["n_images"]), "len_B": len(wn["B_array"]),
                     "finite": bool(np.isfinite(wn["B_array"]).all() and np.isfinite(wn["G_array"]).all()),
                     "n_fallback_B20_G1000": int(((wn["B_array"] == 20) & (wn["G_array"] == 1000)).sum()),
                     "B_equal_fixA": bool(np.array_equal(wn["B_array"], wa["B_array"])),
                     "G_equal_fixA": bool(np.array_equal(wn["G_array"], wa["G_array"]))}
    R["toplevel"] = top
    c, m, w = R["chunks"], R["manifest"], top["wilson"]
    R["ok"] = bool(
        m["all_equal"] and m["source_data_dir_ok"] and m["n_chunks"] == N_CHUNKS and m["n_images"] == N_IMAGES
        and m["n_valid_rows"] == N_ROWS and m["n_train"] == N_TRAIN and m["n_val"] == N_VAL
        and m["transform"] == "sqrt_squareplus" and m["n_bins"] == 1 and m["chunk_size"] == 50000
        and c["n_checked"] == N_CHUNKS and c["n_with_errors"] == 0 and c["defect_px_still_valid"] == 0
        and c["total_rows"] == N_ROWS and c["total_train"] == N_TRAIN and c["total_val"] == N_VAL
        and top["train_labels.csv"] and top["val_labels.csv"] and top["bg_prior_values_equal_corrected"]
        and w["n_images"] == N_IMAGES and w["finite"] and w["n_fallback_B20_G1000"] == 0
        and w["B_equal_fixA"] and w["G_equal_fixA"])
    return R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--nproc", type=int, default=24)
    ap.add_argument("--parts", default="tasks,merged,chunks")
    a = ap.parse_args()
    if a.out.exists():
        sys.exit(f"refusing to overwrite {a.out}")
    parts = a.parts.split(",")
    R = {}
    if "tasks" in parts:
        R["R1_tasks"] = r1_tasks()
        log("R1", R["R1_tasks"]["ok"])
    if "merged" in parts:
        R["R2_merged"] = r2_merged()
        log("R2", R["R2_merged"]["ok"])
    if "chunks" in parts:
        R["R3_chunks"] = r3_chunks(a.nproc)
        log("R3", R["R3_chunks"]["ok"])
    R["PASS"] = all(v["ok"] for v in R.values() if isinstance(v, dict))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(R, indent=1, default=str))
    print(json.dumps(R, indent=1, default=str))
    sys.exit(0 if R["PASS"] else 1)


if __name__ == "__main__":
    main()
