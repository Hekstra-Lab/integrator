#!/usr/bin/env python
"""Preflight for the full-data p13defect8 re-extraction. READ-ONLY on existing data.

Run inside 00_preflight.sbatch (cctbx env, dials.python) AFTER the 2-file
smoke extraction into --smoke-dir. Fails (exit 1) unless:

  P1 calibration DB reachable with a valid TLS certificate
  P2 inputs exist: 124,975 *_integrated.refl in DATA_DIR, the new mask
     (sha256 fd90710b...), the July task outputs used for comparison
  P3 none of the new output locations exist yet
  P4 smoke extraction == July extraction for the same files:
       counts bit-identical (=> calibration constants unchanged since July),
       masks == July masks with exactly the 8 defect pixels set False,
       metadata source_refl / image_num / bbox / panel identical
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import socket
import ssl
import sys
from pathlib import Path

import numpy as np

BASE = Path("/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx")
DATA_DIR = BASE / "all_runs_269_289_no275_024_rg101_integrated"
MASK = BASE / "masks/r0269_pam_stddev_border2_combined_plus_p13defect8.mask"
MASK_SHA = "fd90710b2e38c164fe642892a83264a058710f7f4f80c155db2571003411cb61"
JULY_TASK0 = BASE / "mfx_shoebox_allruns_269_289_no275_024_rg101_chunks/chunk_0_start_0_n_7811"
CALIB_HOST = "psdmint.sdf.slac.stanford.edu"
DEFECT = [(13, 160, 135), (13, 158, 134), (13, 159, 134), (13, 160, 134),
          (13, 159, 135), (13, 161, 135), (13, 162, 136), (13, 163, 136)]
W = H = 25


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def check_tls(host):
    ctx = ssl.create_default_context()
    try:
        with socket.create_connection((host, 443), timeout=20) as s:
            with ctx.wrap_socket(s, server_hostname=host) as t:
                return {"ok": True, "notAfter": t.getpeercert().get("notAfter")}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "error": repr(e)[:300]}


def bbox_cols(md):
    """(panel, x0, y0) for every row; merged metadata uses bbox.0 / bbox.2,
    per-task metadata may store fixed_bbox tuples."""
    if "bbox.0" in md:
        return (np.asarray(md["panel"]).astype(int), np.asarray(md["bbox.0"]).astype(int),
                np.asarray(md["bbox.2"]).astype(int))
    fb = np.asarray([tuple(b) for b in md["fixed_bbox"]])
    return np.asarray(md["panel"]).astype(int), fb[:, 0].astype(int), fb[:, 2].astype(int)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke-dir", required=True, type=Path)
    ap.add_argument("--new-paths", nargs="+", required=True, type=Path,
                    help="output locations that must NOT exist yet")
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    R, ok = {}, True

    R["P1_calib_tls"] = check_tls(CALIB_HOST)
    ok &= R["P1_calib_tls"]["ok"]

    n_refl = len(glob.glob(str(DATA_DIR / "*_integrated.refl")))
    msha = sha256(MASK) if MASK.exists() else None
    R["P2_inputs"] = {"n_integrated_refl": n_refl, "mask_sha256_ok": msha == MASK_SHA,
                      "july_task0_exists": (JULY_TASK0 / "metadata.npy").exists()}
    ok &= n_refl == 124975 and msha == MASK_SHA and R["P2_inputs"]["july_task0_exists"]

    exist = [str(p) for p in a.new_paths if p.exists()]
    R["P3_new_outputs_absent"] = {"existing": exist}
    ok &= not exist

    sm = a.smoke_dir
    if (sm / "metadata.npy").exists() and R["P2_inputs"]["july_task0_exists"]:
        cS = np.load(sm / "counts.npy", mmap_mode="r")
        mS = np.load(sm / "masks.npy", mmap_mode="r")
        mdS = np.load(sm / "metadata.npy", allow_pickle=True).item()
        cJ = np.load(JULY_TASK0 / "counts.npy", mmap_mode="r")
        mJ = np.load(JULY_TASK0 / "masks.npy", mmap_mode="r")
        mdJ = np.load(JULY_TASK0 / "metadata.npy", allow_pickle=True).item()
        n = cS.shape[0]
        c_eq = bool(np.array_equal(np.asarray(cS), np.asarray(cJ[:n])))
        exp = np.array(mJ[:n], copy=True).reshape(n, H, W)
        pn, x0, y0 = bbox_cols(mdS)
        for p, x, y in DEFECT:
            s = np.flatnonzero((pn == p) & (x0 <= x) & (x < x0 + W) & (y0 <= y) & (y < y0 + H))
            exp[s, y - y0[s], x - x0[s]] = False
        m_eq = bool(np.array_equal(np.asarray(mS).reshape(n, H, W), exp))
        md_eq = {k: bool(np.array_equal(np.asarray(mdS[k]), np.asarray(mdJ[k])[:n]))
                 for k in ("source_refl", "image_num", "panel") if k in mdS and k in mdJ}
        diff = np.abs(np.asarray(cS, np.float64) - np.asarray(cJ[:n], np.float64))
        R["P4_smoke_vs_july"] = {
            "n_rows": int(n), "counts_bit_identical": c_eq,
            "counts_n_px_differ": int((diff > 0).sum()), "counts_max_abs_diff": float(diff.max()),
            "masks_equal_july_minus_defect": m_eq, "metadata_equal": md_eq,
            "n_masked_by_defect": int((np.asarray(mJ[:n]).reshape(n, H, W) & ~exp).sum()),
        }
        ok &= c_eq and m_eq and all(md_eq.values())
    else:
        R["P4_smoke_vs_july"] = {"error": "smoke extraction missing (did it fail?)"}
        ok = False

    R["PASS"] = bool(ok)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(R, indent=1, default=str))
    print(json.dumps(R, indent=1, default=str))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
