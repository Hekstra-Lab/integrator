#!/usr/bin/env python
"""Create a NEW detector mask = extraction mask + the panel-13 8-pixel defect.

Env: source /sdf/group/lcls/ds/tools/cctbx/psana2_setup.sh  (libtbx/scitbx)

  source : $BASE/masks/r0269_pam_stddev_border2_combined.mask   (READ ONLY)
  output : $BASE/masks/r0269_pam_stddev_border2_combined_plus_p13defect8.mask
           (refuses to overwrite)
Mask convention (make_shoeboxes._crop_mfx_fixed_shoebox): True = good pixel.
Only these 8 pixels of panel 13 are set to False (x = fast/column, y = slow/row):
  (160,135) (158,134) (159,134) (160,134) (159,135) (161,135) (162,136) (163,136)

Validation written to --report-dir: sha256 of source (before/after) and new
file, per-panel diff, exactly-8-added check, all-original-pixels-unchanged check.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

BASE = Path("/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx")
SRC = BASE / "masks/r0269_pam_stddev_border2_combined.mask"
DST = BASE / "masks/r0269_pam_stddev_border2_combined_plus_p13defect8.mask"
PANEL = 13
CLUSTER_XY = [(160, 135), (158, 134), (159, 134), (160, 134), (159, 135), (161, 135), (162, 136), (163, 136)]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def as_np(m):
    return np.stack([np.asarray(x.as_numpy_array(), dtype=bool) for x in m])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--report-dir", required=True)
    a = ap.parse_args()
    from libtbx import easy_pickle
    from scitbx.array_family import flex

    rep = Path(a.report_dir)
    rep.mkdir(parents=True, exist_ok=True)
    if DST.exists():
        sys.exit(f"REFUSING: {DST} exists")
    sha_src_before = sha(SRC)
    src = easy_pickle.load(str(SRC))
    src_np = as_np(src)
    assert isinstance(src, tuple) and len(src) == 32, (type(src), len(src))
    new = []
    for i, panel in enumerate(src):
        arr = np.asarray(panel.as_numpy_array(), dtype=bool).copy()
        if i == PANEL:
            for x, y in CLUSTER_XY:
                assert arr[y, x], f"pixel (x={x},y={y}) already bad in source"
                arr[y, x] = False
        fb = flex.bool(arr.ravel().tolist())
        fb.reshape(flex.grid(panel.focus()))
        assert tuple(fb.focus()) == tuple(panel.focus())
        new.append(fb)
    new = tuple(new)
    easy_pickle.dump(str(DST), new)

    # ---------------- validation (reload both from disk)
    sha_src_after = sha(SRC)
    re_src = as_np(easy_pickle.load(str(SRC)))
    re_new = as_np(easy_pickle.load(str(DST)))
    assert type(easy_pickle.load(str(DST))) is tuple
    diff = re_src != re_new
    idx = np.argwhere(diff)  # (panel, y, x)
    added = sorted((int(p), int(x), int(y)) for p, y, x in idx)
    expected = sorted((PANEL, x, y) for x, y in CLUSTER_XY)
    checks = {
        "source_sha256_unchanged": sha_src_before == sha_src_after,
        "source_reload_equals_initial_load": bool(np.array_equal(re_src, src_np)),
        "same_n_panels_and_shapes": re_src.shape == re_new.shape,
        "n_pixels_changed": int(diff.sum()),
        "changed_pixels_exactly_the_8": added == expected,
        "all_changed_were_good_in_source": bool(re_src[diff].all()),
        "all_changed_are_bad_in_new": bool((~re_new[diff]).all()),
        "all_other_pixels_identical": bool(np.array_equal(re_src[~diff], re_new[~diff])),
        "n_bad_source": int((~re_src).sum()),
        "n_bad_new": int((~re_new).sum()),
        "per_panel_changed": {int(p): int(diff[p].sum()) for p in range(diff.shape[0]) if diff[p].any()},
    }
    ok = (checks["source_sha256_unchanged"] and checks["source_reload_equals_initial_load"]
          and checks["same_n_panels_and_shapes"] and checks["n_pixels_changed"] == 8
          and checks["changed_pixels_exactly_the_8"] and checks["all_changed_were_good_in_source"]
          and checks["all_changed_are_bad_in_new"] and checks["all_other_pixels_identical"]
          and checks["n_bad_new"] == checks["n_bad_source"] + 8)
    R = {
        "created": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "source": str(SRC), "source_sha256_before": sha_src_before, "source_sha256_after": sha_src_after,
        "new": str(DST), "new_sha256": sha(DST), "new_size": DST.stat().st_size,
        "convention": "True = good; changed pixels set False",
        "added_pixels_(panel,x,y)": added, "shape": list(re_new.shape),
        "checks": checks, "PASS": bool(ok),
    }
    (rep / "defect_mask_validation.json").write_text(json.dumps(R, indent=1))
    np.savez_compressed(rep / Path(DST.name).with_suffix(".npz"), mask=re_new)
    with open(rep / "defect_mask_sha256sums.txt", "w") as fh:
        fh.write(f"{sha_src_after}  {SRC}\n{R['new_sha256']}  {DST}\n")
    print(json.dumps(R, indent=1))
    if not ok:
        sys.exit("MASK VALIDATION FAILED")


if __name__ == "__main__":
    main()
