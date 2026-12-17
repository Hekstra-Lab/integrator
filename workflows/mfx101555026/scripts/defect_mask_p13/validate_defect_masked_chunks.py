#!/usr/bin/env python
"""Validate the defect-masked chunks against the ORIGINAL corrected chunks. READ-ONLY.

NEW = $BASE/mfx_shoebox_allruns_269_289_no275_024_rg101_corrected_imageid_p13defect8/chunks_sqrt_squareplus
OLD = $BASE/mfx_shoebox_allruns_269_289_no275_024_rg101_corrected_imageid/chunks_sqrt_squareplus

Checks
  V1 manifest: version, transform, chunk_size, n_bins, split, n_images,
     n_chunks, n_valid/n_train/n_val, per-chunk rows/train/val/images,
     numeric/string columns -- equal to OLD; source_data_dir == NEW data dir
  V2 every chunk (all 2303):
       row counts consistent (counts, shoebox, mask, metadata.npz, strings)
       metadata.npz: every key byte-equal to OLD (row_id, image_id, is_train,
         is_val, d, panel, bbox, ...); strings.parquet equal
       counts.npy byte-equal to OLD
       mask: differs from OLD ONLY at defect positions (old True -> new False)
       shoebox: equal to OLD except exactly where the mask changed (-> 0)
       defect absent: no valid (mask True) pixel maps to the 8 detector pixels
       transform: shoebox == sqrt_squareplus(counts) * mask recomputed
         (independent copy of the formula), max abs diff
  V3 image_id <-> source_refl: one-to-one over all chunks, == image_id_map
  V4 split: train_labels.csv / val_labels.csv byte-equal to OLD
  V5 bg_prior_1.npy equal to OLD; wilson_bg_running_sums.npy: n_images,
     finite, B/G equal to OLD (DIALS intensities unchanged)
  V6 loader: ChunkedDataModule setup + one train batch (2048) and one val batch
  V7 one real batch through Test 8-Claude and Test 9 models (fresh init,
     configs with chunk_dir overridden IN MEMORY only): loss finite, grads finite
Writes only --out-dir.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from copy import deepcopy
from multiprocessing import get_context
from pathlib import Path

import numpy as np

BASE = Path("/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx")
# Optional overrides (env vars so that spawned worker processes see them too);
# defaults = the mask-only (fix A) dataset, unchanged behaviour.
#   P13_VAL_NEW_DATA_DIR  data dir whose chunks_sqrt_squareplus is validated
#   P13_VAL_IMAGE_ID_MAP  image_id_map.parquet used by V3 (default NEWD/image_id_map.parquet)
NEWD = Path(os.environ.get(
    "P13_VAL_NEW_DATA_DIR",
    str(BASE / "mfx_shoebox_allruns_269_289_no275_024_rg101_corrected_imageid_p13defect8")))
NEW = NEWD / "chunks_sqrt_squareplus"
IMAGE_ID_MAP = Path(os.environ.get("P13_VAL_IMAGE_ID_MAP", str(NEWD / "image_id_map.parquet")))
OLD = BASE / "mfx_shoebox_allruns_269_289_no275_024_rg101_corrected_imageid/chunks_sqrt_squareplus"
DEFECT = [(13, 160, 135), (13, 158, 134), (13, 159, 134), (13, 160, 134),
          (13, 159, 135), (13, 161, 135), (13, 162, 136), (13, 163, 136)]
W = H = 25
REPO = Path("/sdf/home/t/thaoh/s3df_practice/integrator")
CFG_DIR = REPO / "workflows/mfx101555026/configs"
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def defect_positions(panel, x0, y0):
    rr, cc = [], []
    for p, x, y in DEFECT:
        s = np.flatnonzero((panel == p) & (x0 <= x) & (x < x0 + W) & (y0 <= y) & (y < y0 + H))
        rr.append(s)
        cc.append((y - y0[s]) * W + (x - x0[s]))
    return np.concatenate(rr).astype(np.int64), np.concatenate(cc).astype(np.int64)


def check_chunk(name):
    import polars as pl

    n, o = NEW / name, OLD / name
    r = {"chunk": name, "errors": []}
    try:
        cN, cO = np.load(n / "counts.npy"), np.load(o / "counts.npy", mmap_mode="r")
        sN, sO = np.load(n / "shoebox.npy"), np.load(o / "shoebox.npy", mmap_mode="r")
        mN, mO = np.load(n / "mask.npy"), np.load(o / "mask.npy")
        with np.load(n / "metadata.npz") as a, np.load(o / "metadata.npz") as b:
            if sorted(a.files) != sorted(b.files):
                r["errors"].append("metadata keys differ")
            mdN = {k: a[k] for k in a.files}
            diffk = [k for k in a.files if k in b.files and not np.array_equal(a[k], b[k], equal_nan=a[k].dtype.kind == "f")]
            if diffk:
                r["errors"].append(f"metadata differs: {diffk}")
        stN = pl.read_parquet(n / "strings.parquet")
        stO = pl.read_parquet(o / "strings.parquet")
        if not stN.equals(stO):
            r["errors"].append("strings.parquet differs")
        rows = len(cN)
        r["n_rows"] = rows
        lens = {len(sN), len(mN), len(stN)} | {len(v) for v in mdN.values()}
        if lens != {rows}:
            r["errors"].append(f"row count mismatch {lens}")
        if not np.array_equal(cN, np.asarray(cO)):
            r["errors"].append("counts differ")
        # mask diff
        d = mN != mO
        if (mN & ~mO).any():
            r["errors"].append("new mask True where old False")
        dr, dc = defect_positions(mdN["panel"].astype(np.int64), mdN["bbox.0"].astype(np.int64), mdN["bbox.2"].astype(np.int64))
        exp = np.zeros_like(d)
        exp[dr, dc] = mO[dr, dc]  # only old-True positions can flip
        if not np.array_equal(d, exp):
            r["errors"].append("mask differs outside defect positions")
        r["n_mask_flipped"] = int(d.sum())
        r["n_rows_with_defect_px"] = int(len(np.unique(dr)))
        r["n_defect_px_valid_after"] = int(mN[dr, dc].sum())
        # shoebox
        sdiff = sN != np.asarray(sO)
        if not np.array_equal(sdiff & ~d, np.zeros_like(d)):
            r["errors"].append("shoebox differs where mask unchanged")
        if (sN[d] != 0).any():
            r["errors"].append("shoebox not 0 at newly masked px")
        # transform (independent formula)
        x = cN.astype(np.float32)
        t = np.sqrt(0.5 * (x + np.sqrt(x * x + 4.0)) + 1e-8) * mN.astype(np.float32)
        r["transform_max_abs_diff"] = float(np.abs(t - sN).max())
        # image_id / source_refl pairs
        pairs = pl.DataFrame({"image_id": mdN["image_id"], "source_refl": stN["source_refl"]}).unique()
        pairs.write_parquet(VAL_TMP / f"{name}_pairs.parquet")
        r["n_valid_px_min"] = int(mN.sum(1).min())
        r["n_train"], r["n_val"] = int(mdN["is_train"].sum()), int(mdN["is_val"].sum())
    except Exception as e:  # noqa: BLE001
        r["errors"].append(repr(e)[:300])
    return r


VAL_TMP = None


def _init(tmp):
    global VAL_TMP
    VAL_TMP = Path(tmp)


def main():
    global VAL_TMP
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--nproc", type=int, default=24)
    ap.add_argument("--max-chunks", type=int, default=0)
    ap.add_argument("--skip-models", action="store_true")
    a = ap.parse_args()
    import polars as pl
    import yaml

    out = Path(a.out_dir)
    if not str(out.resolve()).startswith(str(BASE / "defectmask_p13_work")):
        sys.exit("out-dir must be under defectmask_p13_work")
    out.mkdir(parents=True, exist_ok=True)
    VAL_TMP = out / "tmp_pairs"
    VAL_TMP.mkdir(exist_ok=True)
    R = {}

    # ---- V1 manifest
    mN = yaml.safe_load(open(NEW / "manifest.yaml"))
    mO = yaml.safe_load(open(OLD / "manifest.yaml"))
    v1 = {k: {"new": mN.get(k), "old": mO.get(k), "equal": mN.get(k) == mO.get(k)}
          for k in ("version", "chunk_size", "n_chunks", "n_valid_rows", "n_train", "n_val", "n_images",
                    "transform", "n_bins", "split", "numeric_columns", "string_columns")}
    v1["chunks_list_equal"] = mN["chunks"] == mO["chunks"]
    v1["source_data_dir"] = mN["source_data_dir"]
    v1["source_data_dir_is_new"] = mN["source_data_dir"] == str(NEWD)
    R["V1_manifest"] = v1
    log("V1", {k: (v["equal"] if isinstance(v, dict) else v) for k, v in v1.items()})

    # ---- V2 chunks
    names = [c["dir"] for c in mN["chunks"]]
    if a.max_chunks:
        names = names[: a.max_chunks]
    with get_context("spawn").Pool(a.nproc, initializer=_init, initargs=(str(VAL_TMP),)) as pool:
        res = []
        for i, r in enumerate(pool.imap(check_chunk, names, chunksize=4)):
            res.append(r)
            if i % 250 == 0:
                log(f"  V2 {i + 1}/{len(names)}")
    bad = [r for r in res if r["errors"]]
    R["V2_chunks"] = {
        "n_chunks_checked": len(res), "n_chunks_with_errors": len(bad), "errors_sample": bad[:10],
        "total_rows": int(sum(r.get("n_rows", 0) for r in res)),
        "total_train": int(sum(r.get("n_train", 0) for r in res)),
        "total_val": int(sum(r.get("n_val", 0) for r in res)),
        "total_mask_entries_flipped": int(sum(r.get("n_mask_flipped", 0) for r in res)),
        "total_rows_with_defect_px": int(sum(r.get("n_rows_with_defect_px", 0) for r in res)),
        "total_defect_px_still_valid": int(sum(r.get("n_defect_px_valid_after", 0) for r in res)),
        "transform_max_abs_diff": float(max(r.get("transform_max_abs_diff", 0.0) for r in res)),
        "min_valid_px_per_row": int(min(r.get("n_valid_px_min", 10**9) for r in res)),
        "chunks_with_flips": sum(1 for r in res if r.get("n_mask_flipped", 0)),
    }
    log("V2", {k: v for k, v in R["V2_chunks"].items() if k != "errors_sample"})

    # ---- V3 image_id <-> source_refl
    pairs = pl.concat([pl.read_parquet(p) for p in sorted(VAL_TMP.glob("*_pairs.parquet"))]).unique()
    imap = pl.read_parquet(IMAGE_ID_MAP, columns=["image_id", "source_refl"])
    j = pairs.join(imap, on="image_id", how="left", suffix="_map")
    R["V3_image_id"] = {
        "n_unique_image_id": pairs["image_id"].n_unique(), "n_unique_source_refl": pairs["source_refl"].n_unique(),
        "n_pairs": pairs.height,
        "one_to_one": pairs.height == pairs["image_id"].n_unique() == pairs["source_refl"].n_unique(),
        "image_id_range": [int(pairs["image_id"].min()), int(pairs["image_id"].max())],
        "matches_image_id_map": bool((j["source_refl"] == j["source_refl_map"]).all()),
        "n_images_manifest": mN["n_images"],
    }
    log("V3", R["V3_image_id"])

    # ---- V4 / V5 top-level files
    top = {}
    for f in ("train_labels.csv", "val_labels.csv", "bg_prior_1.npy"):
        top[f] = {"sha_new": sha(NEW / f), "sha_old": sha(OLD / f)}
        top[f]["equal"] = top[f]["sha_new"] == top[f]["sha_old"]
    wn = np.load(NEW / "wilson_bg_running_sums.npy", allow_pickle=True).item()
    wo = np.load(OLD / "wilson_bg_running_sums.npy", allow_pickle=True).item()
    top["wilson_bg_running_sums.npy"] = {
        "sha_new": sha(NEW / "wilson_bg_running_sums.npy"), "n_images": int(wn["n_images"]),
        "len_B": int(len(wn["B_array"])), "finite": bool(np.isfinite(wn["B_array"]).all() and np.isfinite(wn["G_array"]).all()),
        "n_global_fallback(B=20,G=1000)": int(((wn["B_array"] == 20) & (wn["G_array"] == 1000)).sum()),
        "B_equal_old": bool(np.array_equal(wn["B_array"], wo["B_array"])),
        "G_equal_old": bool(np.array_equal(wn["G_array"], wo["G_array"])),
    }
    R["V4_V5_toplevel"] = top
    log("V4/V5", {k: v.get("equal", v) for k, v in top.items()})

    # ---- V6 / V7 loader + models
    if not a.skip_models:
        sys.path[:0] = [str(REPO / "workflows/mfx101555026/scripts/wilson_bg_experiment/test9_normal_qi"),
                        str(REPO / "workflows/mfx101555026/scripts/wilson_bg_experiment/test8_photon_space")]
        import torch

        import run_test8
        import run_test9
        from integrator.utils import (apply_dataset_defaults, construct_data_loader, construct_integrator,
                                      inject_binning_labels, load_config, prepare_per_bin_priors, resolve_config)

        run_test9.inject_test9_into_registry()
        run_test8._inject_test8_loss_into_registry()
        V = {}
        cfgs = {}
        for tag, f in (("test8_claude", "mfx_chunked_sqrt_squareplus_full_test8_claude_minvar1.yaml"),
                       ("test9_normal_qi", "mfx_chunked_sqrt_squareplus_full_test9_normal_qi.yaml")):
            c = load_config(str(CFG_DIR / f))
            c["data_loader"]["args"]["chunk_dir"] = str(NEW)  # IN MEMORY ONLY
            c["data_loader"]["args"]["num_workers"] = 2
            cfgs[tag] = resolve_config(apply_dataset_defaults(c))
        prepare_per_bin_priors(cfgs["test9_normal_qi"])
        dl = construct_data_loader(cfgs["test9_normal_qi"])
        dl.setup()
        for c in cfgs.values():
            inject_binning_labels(dl, c)
            c["loss"]["args"]["n_images"] = dl.n_images
        tb = next(iter(dl.train_dataloader()))
        vb = next(iter(dl.val_dataloader()))
        # The chunked loader filters rows by is_train / is_val but does not put
        # those flags in the batch metadata (2026-11-11 fix: the earlier version
        # read tb[3]["is_train"] -> KeyError). Check split membership via row_id
        # against the is_train / is_val columns of the chunks themselves.
        tr_ids = tb[3]["row_id"].tolist()
        va_ids = vb[3]["row_id"].tolist()
        want = np.asarray(tr_ids + va_ids, dtype=np.int64)
        split_by_row = {}
        for cdir in sorted(NEW.glob("chunk_*")):
            with np.load(cdir / "metadata.npz") as mz:
                rid = np.asarray(mz["row_id"], dtype=np.int64)
                hit = np.flatnonzero(np.isin(rid, want))
                if hit.size:
                    it, iv = mz["is_train"], mz["is_val"]
                    for j in hit:
                        split_by_row[int(rid[j])] = (bool(it[j]), bool(iv[j]))
        missing = [r for r in tr_ids + va_ids if r not in split_by_row]
        if missing:
            raise RuntimeError(f"{len(missing)} batch row_ids not found in chunks")
        V["loader"] = {"n_images": int(dl.n_images), "batch_size": int(tb[0].shape[0]),
                       "train_batch_shapes": [list(t.shape) for t in tb[:3]],
                       "val_batch_rows": int(vb[0].shape[0]),
                       "batch_meta_keys": sorted(tb[3].keys()),
                       "train_is_train_all": all(split_by_row[r][0] for r in tr_ids),
                       "val_is_val_all": all(split_by_row[r][1] for r in va_ids),
                       "train_batch_image_id_max": int(tb[3]["image_id"].max()),
                       "image_id_in_range": bool(int(tb[3]["image_id"].max()) < int(dl.n_images))}
        log("V6", V["loader"])
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        b = (tb[0].to(dev), tb[1].to(dev), tb[2].to(dev), {k: (v.to(dev) if hasattr(v, "to") else v) for k, v in tb[3].items()})
        for tag, c in cfgs.items():
            torch.manual_seed(0)
            m = construct_integrator(deepcopy(c)).to(dev)
            o = m(*b)
            fo = o["forward_out"]
            ld = m.loss(rate=fo["rates"], counts=fo["counts"], qp=o["qp"], qi=o["qi"], qbg=o["qbg"],
                        mask=fo["mask"], group_labels=b[3]["group_label"].long(), metadata=b[3])
            ld["loss"].backward()
            gfin = all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
            gn = float(torch.linalg.vector_norm(torch.stack([p.grad.norm() for p in m.parameters() if p.grad is not None])))
            V[tag] = {"loss_name": c["loss"]["name"], "qi": c["surrogates"]["qi"]["name"],
                      "loss": float(ld["loss"]), "nll": float(ld["neg_ll_mean"]), "kl_i": float(ld["kl_i_mean"]),
                      "loss_finite": bool(torch.isfinite(ld["loss"])), "grads_finite": bool(gfin), "grad_norm": gn,
                      "device": str(dev)}
            log("V7", tag, V[tag])
        R["V6_V7_loader_models"] = V

    ok = (all(v["equal"] for k, v in R["V1_manifest"].items() if isinstance(v, dict))
          and R["V1_manifest"]["chunks_list_equal"] and R["V1_manifest"]["source_data_dir_is_new"]
          and R["V2_chunks"]["n_chunks_with_errors"] == 0 and R["V2_chunks"]["total_defect_px_still_valid"] == 0
          and R["V2_chunks"]["transform_max_abs_diff"] == 0.0
          and R["V3_image_id"]["one_to_one"] and R["V3_image_id"]["matches_image_id_map"]
          and all(R["V4_V5_toplevel"][f]["equal"] for f in ("train_labels.csv", "val_labels.csv", "bg_prior_1.npy"))
          and R["V4_V5_toplevel"]["wilson_bg_running_sums.npy"]["finite"])
    if "V6_V7_loader_models" in R:
        ok = ok and all(R["V6_V7_loader_models"][t]["loss_finite"] and R["V6_V7_loader_models"][t]["grads_finite"]
                        for t in ("test8_claude", "test9_normal_qi"))
    R["PASS"] = bool(ok)
    (out / "validation_report.json").write_text(json.dumps(R, indent=1, default=str))
    log("PASS" if ok else "FAIL", out / "validation_report.json")


if __name__ == "__main__":
    main()
