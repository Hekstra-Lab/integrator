#!/usr/bin/env python
"""Independent check of r0269_pam_stddev_border2_combined_plus_p13defect8.mask. READ-ONLY.

Env: source /sdf/group/lcls/ds/tools/cctbx/psana2_setup.sh  (libtbx + psana)

M1 load both masks EXACTLY as make_shoeboxes.py does
   (easy_pickle.load; detector_masks[i].as_numpy_array().astype(bool));
   type, n panels, flex type, shapes equal to the source.
M2 diff: exactly the 8 panel-13 pixels, good -> bad; nothing else.
M3 source unchanged: sha256 == value recorded at creation (6aab6e08...).
M4 .npz copy (used by derive_defect_masked_dataset.py) == the .mask file.
M5 reasonableness on raw data (psana, skip_calib_load='all', all 32 panels):
   pixels stuck in gain stage 3 in every event, or with zero ADC variance,
   per run; how many are unmasked in the OLD and in the NEW mask; state of
   the 3x3/5x5 ring around the cluster.
Writes only --out (json).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

BASE = Path("/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx")
SRC = BASE / "masks/r0269_pam_stddev_border2_combined.mask"
NEW = BASE / "masks/r0269_pam_stddev_border2_combined_plus_p13defect8.mask"
NPZ = BASE / "defectmask_p13_work/mask_validation/r0269_pam_stddev_border2_combined_plus_p13defect8.npz"
SRC_SHA_RECORDED = "6aab6e0823a9c3885023253a3a58ece7b701c005608d065f9d5bc14fa6b3737f"
NEW_SHA_RECORDED = "fd90710b2e38c164fe642892a83264a058710f7f4f80c155db2571003411cb61"
CLUSTER = {(160, 135), (158, 134), (159, 134), (160, 134), (159, 135), (161, 135), (162, 136), (163, 136)}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def load_like_make_shoeboxes(p):
    from libtbx import easy_pickle
    m = easy_pickle.load(str(p))
    info = {"type": type(m).__name__, "n_panels": len(m),
            "elem_types": sorted({type(x).__name__ for x in m}),
            "shapes": sorted({tuple(x.focus()) for x in m})}
    arr = np.stack([x.as_numpy_array().astype(bool) for x in m])
    return arr, info


def psana_to_dxtbx_rc(r, c):
    return r + 2 * (r // 256), c + 2 * (c // 256)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--runs", default="269,280,289")
    ap.add_argument("--n-events", type=int, default=50)
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")
    R = {}

    # M1
    old, i_old = load_like_make_shoeboxes(SRC)
    new, i_new = load_like_make_shoeboxes(NEW)
    R["M1_format"] = {"old": {k: str(v) for k, v in i_old.items()},
                      "new": {k: str(v) for k, v in i_new.items()},
                      "same_format": i_old == i_new}

    # M2
    d = old != new
    idx = [(int(p), int(x), int(y)) for p, y, x in np.argwhere(d)]
    R["M2_diff"] = {
        "n_changed": int(d.sum()), "changed_(panel,x,y)": idx,
        "exactly_cluster": sorted(idx) == sorted((13, x, y) for x, y in CLUSTER),
        "all_good_to_bad": bool(old[d].all() and (~new[d]).all()),
        "n_bad_old": int((~old).sum()), "n_bad_new": int((~new).sum()),
        "bad_frac_per_panel_old_p13": float((~old[13]).mean()),
    }

    # M3
    s_src, s_new = sha(SRC), sha(NEW)
    R["M3_sha"] = {"src": s_src, "src_matches_recorded": s_src == SRC_SHA_RECORDED,
                   "new": s_new, "new_matches_recorded": s_new == NEW_SHA_RECORDED,
                   "src_mtime": SRC.stat().st_mtime, "new_mtime": NEW.stat().st_mtime}

    # M4
    npz = np.load(NPZ)["mask"]
    R["M4_npz_equals_mask_file"] = bool(npz.shape == new.shape and np.array_equal(npz, new))

    # neighbourhood of the cluster in the new mask (y 131..139, x 155..167)
    win_new = new[13, 131:140, 155:168]
    win_old = old[13, 131:140, 155:168]
    R["neighbourhood_y131_139_x155_167"] = {
        "old_bad": int((~win_old).sum()), "new_bad": int((~win_new).sum()),
        "new_bad_xy": [(int(x) + 155, int(y) + 131) for y, x in np.argwhere(~win_new)],
    }

    # M5 raw data, all panels
    from psana import DataSource
    M5 = {}
    for run in [int(r) for r in a.runs.split(",")]:
        ds = DataSource(exp="mfx101555026", run=run, max_events=a.n_events, skip_calib_load="all")
        rr = next(ds.runs())
        det = rr.Detector("jungfrau")
        g3_all = None
        s = s2 = None
        n = 0
        for evt in rr.events():
            raw = det.raw.raw(evt)
            if raw is None:
                continue
            raw = np.asarray(raw).astype(np.int64)
            adc = (raw & 0x3FFF).astype(np.float64)
            g3 = (raw >> 14) == 3
            if g3_all is None:
                g3_all = g3.copy()
                s, s2 = adc.copy(), adc * adc
            else:
                g3_all &= g3
                s += adc
                s2 += adc * adc
            n += 1
        std = np.sqrt(np.maximum(s2 / n - (s / n) ** 2, 0))
        stuck = g3_all | (std == 0)
        P, r, c = np.nonzero(stuck)
        y, x = psana_to_dxtbx_rc(r, c)
        m_old = old[P, y, x]
        m_new = new[P, y, x]
        un_old = [(int(p), int(xx), int(yy)) for p, xx, yy, g in zip(P, x, y, m_old) if g]
        un_new = [(int(p), int(xx), int(yy)) for p, xx, yy, g in zip(P, x, y, m_new) if g]
        M5[str(run)] = {
            "n_events": n,
            "n_stuck_total": int(stuck.sum()),
            "n_stuck_gain3_all_events": int(g3_all.sum()),
            "n_zero_variance": int((std == 0).sum()),
            "n_stuck_unmasked_OLD": len(un_old),
            "n_stuck_unmasked_NEW": len(un_new),
            "unmasked_OLD_(panel,x,y)_first50": un_old[:50],
            "unmasked_NEW_(panel,x,y)_first50": un_new[:50],
            "unmasked_OLD_per_panel": {str(p): sum(1 for q in un_old if q[0] == p)
                                       for p in sorted({q[0] for q in un_old})},
        }
        print(run, json.dumps({k: v for k, v in M5[str(run)].items() if "first50" not in k}), flush=True)
    R["M5_raw_stuck_pixels"] = M5
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(R, indent=1))
    print(json.dumps({k: v for k, v in R.items() if k != "M5_raw_stuck_pixels"}, indent=1))


if __name__ == "__main__":
    main()
