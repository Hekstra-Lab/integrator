#!/usr/bin/env python
"""PHASE B (hot-pixel audit) -- cctbx/DIALS side. READ-ONLY.

Run with the cctbx env:  source /sdf/group/lcls/ds/tools/cctbx/psana2_setup.sh
Writes only under --out-dir ($BASE/smoke/test9_nan_diag/...).

  mask   convert detector .mask files (libtbx easy_pickle tuple of 32 flex.bool,
         True = good pixel) to <name>.npz  (bool array (n_panel, ny, nx))
  expt   for every source_refl listed in --refl-list (csv with columns
         source_refl, reflection_id, panel [, row_key]) read:
           - the matching *_integrated.expt: panel trusted_range, gain, pixel size,
             image path / format class (no image data is read)
           - the *_integrated.refl row `reflection_id`: DIALS flags
             (overloaded, integrated_sum, bad/dead...), intensity.sum.value,
             xyzcal.px, panel, miller_index  (to verify the row mapping)
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

BASE = Path("/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx")
MASK_DIR = BASE / "masks"
DATA_DIR = BASE / "all_runs_269_289_no275_024_rg101_integrated"


def do_mask(out: Path, names):
    import numpy as np
    from libtbx import easy_pickle

    res = {}
    for n in names:
        p = MASK_DIR / n
        m = easy_pickle.load(str(p))
        arr = np.stack([np.asarray(x.as_numpy_array(), dtype=bool) for x in m])
        np.savez_compressed(out / (p.stem + ".npz"), mask=arr)
        res[n] = {"shape": list(arr.shape), "n_bad": int((~arr).sum()),
                  "frac_bad": float((~arr).mean()),
                  "n_bad_per_panel": [int((~a).sum()) for a in arr]}
        print(n, res[n]["shape"], "bad px", res[n]["n_bad"], flush=True)
    (out / "detector_masks_summary.json").write_text(json.dumps(res, indent=1))


def do_expt(out: Path, refl_list: Path, nproc: int):
    rows = list(csv.DictReader(open(refl_list)))
    by_file = {}
    for r in rows:
        by_file.setdefault(r["source_refl"], []).append(r)
    files = sorted(by_file)
    print(f"{len(rows)} rows in {len(files)} refl files", flush=True)
    from multiprocessing import Pool
    with Pool(nproc) as pool:
        parts = pool.map(_one_file, [(f, by_file[f]) for f in files], chunksize=4)
    recs = [x for p in parts for x in p]
    keys = sorted({k for r in recs for k in r})
    with open(out / "dials_refl_flags_and_trusted_range.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(recs)
    print(f"wrote {len(recs)} rows", flush=True)


def _one_file(args):
    fname, rows = args
    from dials.array_family import flex
    from dxtbx.model.experiment_list import ExperimentListFactory

    refl_path = DATA_DIR / fname
    expt_path = DATA_DIR / fname.replace("_integrated.refl", "_integrated.expt")
    out = []
    try:
        el = ExperimentListFactory.from_json_file(str(expt_path), check_format=False)
        det = el[0].detector
        refl = flex.reflection_table.from_file(str(refl_path))
        F = flex.reflection_table.flags
        flag_names = ["overloaded", "integrated_sum", "integrated_prf", "bad_reference",
                      "dont_integrate", "foreground_includes_bad_pixels",
                      "background_includes_bad_pixels", "bad_shoebox", "in_powder_ring"]
        flag_arrs = {}
        for fn in flag_names:
            if hasattr(F, fn):
                flag_arrs[fn] = refl.get_flags(getattr(F, fn))
        try:
            imgpath = el[0].imageset.paths()[0]
        except Exception:  # noqa: BLE001
            imgpath = ""
        for r in rows:
            i = int(float(r["reflection_id"]))
            pnl = int(float(r["panel"]))
            p = det[pnl]
            tr = p.get_trusted_range()
            rec = dict(r)
            rec.update({
                "expt": expt_path.name, "n_refl_in_file": len(refl),
                "trusted_min": tr[0], "trusted_max": tr[1],
                "panel_gain": p.get_gain(), "pixel_size": p.get_pixel_size()[0],
                "image_path": str(imgpath), "format_class": el[0].imageset.get_format_class().__name__
                if el[0].imageset is not None and el[0].imageset.get_format_class() is not None else "",
            })
            if 0 <= i < len(refl):
                rec["dials_panel"] = int(refl["panel"][i])
                rec["dials_I_sum"] = float(refl["intensity.sum.value"][i])
                xyz = refl["xyzcal.px"][i]
                rec["dials_xcal"], rec["dials_ycal"] = float(xyz[0]), float(xyz[1])
                rec["dials_hkl"] = "%d,%d,%d" % tuple(refl["miller_index"][i])
                for fn, a in flag_arrs.items():
                    rec[f"flag_{fn}"] = bool(a[i])
                rec["n_overloaded_in_file"] = int(flag_arrs["overloaded"].count(True)) if "overloaded" in flag_arrs else -1
            else:
                rec["error"] = f"reflection_id {i} out of range"
            out.append(rec)
    except Exception as e:  # noqa: BLE001
        for r in rows:
            rec = dict(r)
            rec["error"] = repr(e)[:300]
            out.append(rec)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--mode", choices=["mask", "expt"], required=True)
    ap.add_argument("--masks", nargs="*", default=[
        "r0269_pam_stddev_border2_combined.mask",  # the mask used for extraction
        "pam_hot_lines_combined5.mask", "r0269_stddev_dead_pixels.mask"])
    ap.add_argument("--refl-list", default=None)
    ap.add_argument("--nproc", type=int, default=16)
    a = ap.parse_args()
    out = Path(a.out_dir)
    if not str(out.resolve()).startswith(str(BASE / "smoke/test9_nan_diag")):
        sys.exit("out-dir must be under $BASE/smoke/test9_nan_diag")
    out.mkdir(parents=True, exist_ok=True)
    if a.mode == "mask":
        do_mask(out, a.masks)
    else:
        do_expt(out, Path(a.refl_list), a.nproc)


if __name__ == "__main__":
    main()
