#!/usr/bin/env python
"""Build the panel-13 defect-masked data dir WITHOUT psana (approved option C).

The extraction mask (make_shoeboxes._crop_mfx_fixed_shoebox) is
    finite(pixel) & detector_mask_good & inside_panel
and counts do not depend on the detector mask. Re-extracting with
r0269_pam_stddev_border2_combined_plus_p13defect8.mask therefore gives
    counts_new = counts_old            (bit-identical)
    masks_new  = masks_old & ~D        (D = the 8 detector pixels, located per
                                        row via panel, bbox.0 = x0, bbox.2 = y0)
    metadata   = unchanged except the provenance column 'detector_mask'.
This script builds exactly that, starting from the corrected-image_id dir
(whose metadata already holds the corrected image_id).

READ-ONLY inputs (never written):
  OLDC = $BASE/mfx_shoebox_allruns_269_289_no275_024_rg101_corrected_imageid
         metadata.npy, dataset.yaml, image_id_map.parquet, and via symlinks
         the merged dir's counts.npy / masks.npy / concentration.npy /
         group_labels_1.npy
  NEW_MASK (detector mask file, for verification only)
Output (refuses if it exists):
  NEW  = $BASE/mfx_shoebox_allruns_269_289_no275_024_rg101_corrected_imageid_p13defect8
    masks.npy           NEW array (old masks with the 8 detector pixels -> False)
    counts.npy          SYMLINK to the merged dir counts.npy (bit-identical by construction)
    metadata.npy        copy of OLDC metadata; detector_mask column -> new mask path
    concentration.npy   recomputed (sum of counts over valid pixels), merge formula
    dataset.yaml        OLDC dataset.yaml with stats.raw recomputed over valid
                        pixels (merge formula; unused by sqrt_squareplus)
    group_labels_1.npy  copy (depends on d only)
    image_id_map.parquet copy
    defect_mask_derivation_report.json, sha256sums.txt
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import yaml
from numpy.lib.format import open_memmap

BASE = Path("/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx")
OLDC = BASE / "mfx_shoebox_allruns_269_289_no275_024_rg101_corrected_imageid"
NEW = BASE / "mfx_shoebox_allruns_269_289_no275_024_rg101_corrected_imageid_p13defect8"
OLD_MASK_FILE = BASE / "masks/r0269_pam_stddev_border2_combined.mask"
NEW_MASK_FILE = BASE / "masks/r0269_pam_stddev_border2_combined_plus_p13defect8.mask"
NEW_MASK_NPZ = BASE / "defectmask_p13_work/mask_validation/r0269_pam_stddev_border2_combined_plus_p13defect8.npz"
DEFECT = [(13, 160, 135), (13, 158, 134), (13, 159, 134), (13, 160, 134),
          (13, 159, 135), (13, 161, 135), (13, 162, 136), (13, 163, 136)]  # (panel, x, y)
W = H = 25
NPIX = W * H
EXPECTED_ROWS = 115146952
BLOCK = 1_000_000
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)


def sha256(p, bs=1 << 24):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(bs), b""):
            h.update(b)
    return h.hexdigest()


def main():
    if NEW.exists():
        sys.exit(f"REFUSING: {NEW} exists")
    # mask file must contain exactly the 8 added pixels (validated earlier; re-check)
    nm = np.load(NEW_MASK_NPZ)["mask"]
    for p, x, y in DEFECT:
        assert not nm[p, y, x], (p, x, y)

    src_counts = Path(os.path.realpath(OLDC / "counts.npy"))
    src_masks = Path(os.path.realpath(OLDC / "masks.npy"))
    src_conc = Path(os.path.realpath(OLDC / "concentration.npy"))
    src_gl = Path(os.path.realpath(OLDC / "group_labels_1.npy"))
    old_sizes = {str(p): p.stat().st_size for p in (src_counts, src_masks, src_conc, src_gl, OLDC / "metadata.npy")}
    old_mtimes = {str(p): p.stat().st_mtime for p in (src_counts, src_masks, src_conc, src_gl, OLDC / "metadata.npy")}
    log("old masks", src_masks, "old counts", src_counts)
    sha_old_md_before = sha256(OLDC / "metadata.npy")
    sha_old_masks_before = sha256(src_masks)
    log("old metadata sha256", sha_old_md_before, " old masks sha256", sha_old_masks_before)

    md = np.load(OLDC / "metadata.npy", allow_pickle=True).item()
    keys = list(md.keys())
    n = len(md["refl_ids"])
    assert n == EXPECTED_ROWS, n
    panel = np.asarray(md["panel"]).astype(np.int64)
    x0 = np.asarray(md["bbox.0"]).astype(np.int64)
    y0 = np.asarray(md["bbox.2"]).astype(np.int64)
    assert np.array_equal(np.asarray(md["bbox.1"]).astype(np.int64) - x0, np.full(n, W))
    assert np.array_equal(np.asarray(md["bbox.3"]).astype(np.int64) - y0, np.full(n, H))

    # ------------- rows/pixels covered by the defect
    rows_l, pix_l, which_l = [], [], []
    for k, (p, x, y) in enumerate(DEFECT):
        sel = np.flatnonzero((panel == p) & (x0 <= x) & (x < x0 + W) & (y0 <= y) & (y < y0 + H))
        rows_l.append(sel)
        pix_l.append(((y - y0[sel]) * W + (x - x0[sel])).astype(np.int64))
        which_l.append(np.full(len(sel), k))
        log(f"defect px {DEFECT[k]}: covered by {len(sel):,} rows")
    rows = np.concatenate(rows_l)
    pix = np.concatenate(pix_l)
    which = np.concatenate(which_l)
    order = np.lexsort((pix, rows))
    rows, pix, which = rows[order], pix[order], which[order]

    # ------------- write new masks; concentration + stats in the same pass
    NEW.mkdir(parents=True)
    counts = np.load(src_counts, mmap_mode="r")
    masks = np.load(src_masks, mmap_mode="r")
    assert counts.shape == masks.shape == (n, NPIX), (counts.shape, masks.shape)
    old_conc = np.load(src_conc, mmap_mode="r")
    out = open_memmap(NEW / "masks.npy", mode="w+", dtype=np.bool_, shape=(n, NPIX))
    conc = np.zeros(n, np.float32)
    s1 = s2 = 0.0
    nel = 0
    flipped = np.zeros(len(rows), bool)
    conc_mismatch_unaffected = 0
    affected_row = np.zeros(n, bool)
    affected_row[rows] = True
    for b0 in range(0, n, BLOCK):
        b1 = min(n, b0 + BLOCK)
        m = np.array(masks[b0:b1], dtype=bool)
        lo, hi = np.searchsorted(rows, [b0, b1])
        if hi > lo:
            r, c = rows[lo:hi] - b0, pix[lo:hi]
            flipped[lo:hi] = m[r, c]
            m[r, c] = False
        out[b0:b1] = m
        cblk = np.asarray(counts[b0:b1])
        # concentration exactly as the merge script: float32 (c * m).sum(1)
        conc[b0:b1] = (cblk.astype(np.float32) * m).sum(axis=1)
        v = cblk[m].astype(np.float64)
        s1 += v.sum(); s2 += (v * v).sum(); nel += v.size
        ua = ~affected_row[b0:b1]
        conc_mismatch_unaffected += int((conc[b0:b1][ua] != np.asarray(old_conc[b0:b1])[ua]).sum())
        if (b0 // BLOCK) % 10 == 0:
            log(f"  masks/conc {b1:,}/{n:,}")
    out.flush()
    del out
    np.save(NEW / "concentration.npy", conc)
    mean = s1 / nel
    var = s2 / nel - mean * mean
    log(f"stats raw new: mean {mean} var {var}; unaffected-row concentration mismatches: {conc_mismatch_unaffected}")

    # ------------- verify masks: full pass, diff only at the defect positions
    new_masks = np.load(NEW / "masks.npy", mmap_mode="r")
    n_diff = 0
    diff_rows, diff_pix = [], []
    for b0 in range(0, n, BLOCK):
        b1 = min(n, b0 + BLOCK)
        d = np.asarray(masks[b0:b1]) != np.asarray(new_masks[b0:b1])
        rr, cc = np.nonzero(d)
        n_diff += len(rr)
        diff_rows.append(rr + b0); diff_pix.append(cc)
        # any new-True where old-False?
        assert not (np.asarray(new_masks[b0:b1]) & ~np.asarray(masks[b0:b1])).any()
    diff_rows = np.concatenate(diff_rows); diff_pix = np.concatenate(diff_pix)
    o2 = np.lexsort((diff_pix, diff_rows))
    exp_r, exp_c = rows[flipped], pix[flipped]
    masks_ok = (np.array_equal(diff_rows[o2], exp_r) and np.array_equal(diff_pix[o2], exp_c))
    log(f"mask diff entries {n_diff:,} == flipped {int(flipped.sum()):,}: {masks_ok}")
    assert masks_ok

    # ------------- metadata (provenance column only)
    dm = md["detector_mask"]
    dm_vals = np.unique(np.asarray(dm).astype(str))
    new_dm_val = str(NEW_MASK_FILE)
    out_md = {}
    for k in keys:
        if k == "detector_mask":
            arr = np.asarray(dm)
            if arr.dtype.kind == "U":
                out_md[k] = np.full(n, new_dm_val, dtype=f"<U{max(len(new_dm_val), arr.dtype.itemsize // 4)}")
            else:
                out_md[k] = np.full(n, new_dm_val, dtype=object)
        else:
            out_md[k] = md[k]
    np.save(NEW / "metadata.npy", out_md)
    del out_md
    log("metadata written; reloading for verification")
    re = np.load(NEW / "metadata.npy", allow_pickle=True).item()
    assert list(re.keys()) == keys
    changed = []
    for k in keys:
        if k == "detector_mask":
            continue
        a, b = re[k], md[k]
        same = (a.dtype == b.dtype) and (np.array_equal(a, b) if a.dtype == object
                                         else np.array_equal(a, b, equal_nan=a.dtype.kind == "f"))
        if not same:
            changed.append(k)
    assert not changed, changed
    assert (np.asarray(re["detector_mask"]).astype(str) == new_dm_val).all()
    del re

    # ------------- small files
    spec = yaml.safe_load(open(OLDC / "dataset.yaml"))
    old_stats = list(spec["stats"]["raw"])
    spec["stats"]["raw"] = [float(mean), float(var)]
    with open(NEW / "dataset.yaml", "w") as f:
        yaml.safe_dump(spec, f, sort_keys=False)
    shutil.copy2(src_gl, NEW / "group_labels_1.npy")
    shutil.copy2(OLDC / "image_id_map.parquet", NEW / "image_id_map.parquet")
    os.symlink(src_counts, NEW / "counts.npy")

    # ------------- per-defect-pixel summary
    per_px = []
    for k, (p, x, y) in enumerate(DEFECT):
        s = which == k
        per_px.append({"panel": p, "x": x, "y": y, "rows_covering": int(s.sum()),
                       "mask_true_before(flipped)": int(flipped[s].sum()),
                       "already_false_before": int((~flipped[s]).sum())})
    aff = np.unique(rows)
    sha_old_md_after = sha256(OLDC / "metadata.npy")
    sha_old_masks_after = sha256(src_masks)
    files_new = ["masks.npy", "metadata.npy", "concentration.npy", "dataset.yaml",
                 "group_labels_1.npy", "image_id_map.parquet"]
    shas = {f: sha256(NEW / f) for f in files_new}
    rep = {
        "created": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "method": "derived (no psana): masks_new = masks_old & ~defect; counts identical",
        "new_dir": str(NEW), "source_corrected_dir": str(OLDC),
        "old_masks": str(src_masks), "old_counts": str(src_counts),
        "detector_mask_old_values": dm_vals.tolist(), "detector_mask_new_value": new_dm_val,
        "new_mask_file": str(NEW_MASK_FILE), "new_mask_sha256": sha256(NEW_MASK_FILE),
        "old_mask_file_sha256": sha256(OLD_MASK_FILE),
        "n_rows": n, "defect_pixels_(panel,x,y)": DEFECT, "per_defect_pixel": per_px,
        "n_rows_affected": int(len(aff)), "n_mask_entries_flipped": int(flipped.sum()),
        "mask_diff_entries": int(n_diff), "mask_diff_exactly_defect": bool(masks_ok),
        "min_valid_pixels_in_affected_rows": int(np.load(NEW / "masks.npy", mmap_mode="r")[aff].sum(1).min()) if len(aff) else None,
        "concentration_unaffected_rows_bit_identical": conc_mismatch_unaffected == 0,
        "stats_raw_old": old_stats, "stats_raw_new": [float(mean), float(var)],
        "metadata_columns_unchanged": [k for k in keys if k != "detector_mask"],
        "metadata_columns_changed": ["detector_mask"],
        "counts_symlink": os.readlink(NEW / "counts.npy"),
        "old_metadata_sha256_before": sha_old_md_before, "old_metadata_sha256_after": sha_old_md_after,
        "old_masks_sha256_before": sha_old_masks_before, "old_masks_sha256_after": sha_old_masks_after,
        "old_files_size_unchanged": all(Path(p).stat().st_size == s for p, s in old_sizes.items()),
        "old_files_mtime_unchanged": all(Path(p).stat().st_mtime == t for p, t in old_mtimes.items()),
        "sha256_new": shas,
    }
    assert sha_old_md_before == sha_old_md_after and sha_old_masks_before == sha_old_masks_after
    (NEW / "defect_mask_derivation_report.json").write_text(json.dumps(rep, indent=1, default=str))
    with open(NEW / "sha256sums.txt", "w") as f:
        for k, v in shas.items():
            f.write(f"{v}  {k}\n")
    np.save(BASE / "defectmask_p13_work/defect_affected_rows.npy", aff)
    log(json.dumps({k: v for k, v in rep.items() if k not in ("metadata_columns_unchanged",)}, indent=1, default=str))
    log("DONE")


if __name__ == "__main__":
    main()
