#!/usr/bin/env python
"""Confirm the panel-13 8-pixel defect on RAW MFX images. READ-ONLY.

Env: source /sdf/group/lcls/ds/tools/cctbx/psana2_setup.sh

Two independent reads:
  A. dxtbx FormatXTCJungfrau (exactly what make_shoeboxes.py --mfx uses):
     ExperimentListFactory(check_format=False) + forced FormatXTCJungfrau
     -> imageset.get_raw_data(0) = psana det.raw.calib + jungfrau.correct_panel
     (big-pixel expansion 512x1024 -> 514x1030), panel 13.
  B. psana2 directly: DataSource(exp=mfx101555026, run=R), det 'jungfrau',
     det.raw.calib(evt)[13] (and det.raw.raw if available) for the first
     --n-events events. The cluster sits in the first ASIC (x<256, y<256)
     where the big-pixel expansion does not shift coordinates, so
     psana (row=y, col=x) == dxtbx (y, x); this is checked against A.

Writes only --out-dir.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import random
import re
from pathlib import Path

import numpy as np

BASE = Path("/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx")
DATA = BASE / "all_runs_269_289_no275_024_rg101_integrated"
CLUSTER = [(160, 135), (158, 134), (159, 134), (160, 134), (159, 135), (161, 135), (162, 136), (163, 136)]
PANEL = 13
Y0, Y1, X0, X1 = 131, 140, 155, 168  # neighbourhood window (y, x)


def dxtbx_panel(expt):
    from dxtbx.format.FormatXTCJungfrau import FormatXTCJungfrau
    from dxtbx.model.experiment_list import ExperimentListFactory

    el = ExperimentListFactory.from_json_file(str(expt), check_format=False)
    for iset in el.imagesets():
        iset.reader().format_class = FormatXTCJungfrau
    raw = el[0].imageset.get_raw_data(0)
    p = raw[PANEL].as_numpy_array()
    el[0].imageset.clear_cache() if hasattr(el[0].imageset, "clear_cache") else None
    return p, float(el[0].beam.get_wavelength())


def stats_for(p, mask=None):
    out = {"cluster": {f"{x},{y}": float(p[y, x]) for x, y in CLUSTER}}
    cl = np.zeros(p.shape, bool)
    for x, y in CLUSTER:
        cl[y, x] = True
    ring = np.zeros(p.shape, bool)
    ring[Y0:Y1, X0:X1] = True
    ring &= ~cl
    out["window_others_median"] = float(np.median(p[ring]))
    out["window_others_minmax"] = [float(p[ring].min()), float(p[ring].max())]
    out["panel_median"] = float(np.median(p))
    out["panel_p99_9"] = float(np.quantile(p, 0.999))
    out["n_panel_px_eq_128530"] = int((np.abs(p - 128530.2421875) < 0.5).sum())
    out["n_panel_px_lt_-1000"] = int((p < -1000).sum())
    out["window"] = np.round(p[Y0:Y1, X0:X1], 1).tolist()
    if mask is not None:
        out["old_mask_good_at_cluster"] = [bool(mask[y, x]) for x, y in CLUSTER]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--runs", default="269,274,280,285,289")
    ap.add_argument("--per-run", type=int, default=3)
    ap.add_argument("--psana-run", type=int, default=269)
    ap.add_argument("--n-events", type=int, default=120)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(a.seed)
    from libtbx import easy_pickle

    m = easy_pickle.load(str(BASE / "masks/r0269_pam_stddev_border2_combined.mask"))
    mask13 = m[PANEL].as_numpy_array().astype(bool)

    # ---------------- A. dxtbx
    R = {"A_dxtbx": [], "B_psana": {}}
    for r in [int(x) for x in a.runs.split(",")]:
        files = sorted(glob.glob(str(DATA / f"r{r:04d}_idx-data_*_integrated.expt")))
        pick = rng.sample(files, min(a.per_run, len(files)))
        for f in pick:
            p, wl = dxtbx_panel(f)
            s = stats_for(p, mask13)
            s.update(expt=os.path.basename(f), run=r, shape=list(p.shape), wavelength=wl)
            R["A_dxtbx"].append(s)
            print(f"[A] {s['expt']}: cluster {[round(v) for v in s['cluster'].values()]}  "
                  f"window median {s['window_others_median']:.1f}  panel median {s['panel_median']:.1f}", flush=True)

    # ---------------- B. psana2 direct
    from psana import DataSource

    run_no = a.psana_run
    ds = DataSource(exp="mfx101555026", run=run_no, max_events=a.n_events)
    run = next(ds.runs())
    det = run.Detector("jungfrau")
    vals, rawv, frames = [], [], []
    st = None
    for name in ("_mask_from_status", "_mask"):
        try:
            mm = getattr(det.raw, name)()
            if mm is not None:
                st = (name, np.asarray(mm))
                break
        except Exception as e:  # noqa: BLE001
            R["B_psana"][f"{name}_error"] = repr(e)[:200]
    for i, evt in enumerate(run.events()):
        c = det.raw.calib(evt)
        if c is None:
            continue
        c13 = np.asarray(c[PANEL], np.float64)
        vals.append([c13[y, x] for x, y in CLUSTER])
        frames.append(c13[Y0:Y1, X0:X1])
        try:
            rr = det.raw.raw(evt)
            rawv.append([int(rr[PANEL][y, x]) for x, y in CLUSTER])
        except Exception:  # noqa: BLE001
            pass
        if i == 0:
            R["B_psana"]["calib_shape"] = list(np.asarray(c).shape)
    vals = np.array(vals)
    frames = np.array(frames)
    R["B_psana"].update({
        "run": run_no, "n_events": int(len(vals)),
        "cluster_coords_xy": CLUSTER,
        "cluster_mean": vals.mean(0).round(2).tolist(),
        "cluster_std_over_events": vals.std(0).round(3).tolist(),
        "cluster_min": vals.min(0).round(2).tolist(), "cluster_max": vals.max(0).round(2).tolist(),
        "window_other_px_median_of_means": float(np.median(np.delete(frames.mean(0).ravel(),
            [(y - Y0) * (X1 - X0) + (x - X0) for x, y in CLUSTER]))),
        "window_mean_over_events": frames.mean(0).round(1).tolist(),
        "window_std_over_events": frames.std(0).round(2).tolist(),
    })
    if rawv:
        rawv = np.array(rawv)
        R["B_psana"]["raw_adc_cluster_min_max"] = [rawv.min(0).tolist(), rawv.max(0).tolist()]
        R["B_psana"]["raw_adc_gain_bits"] = sorted(set((rawv >> 14).ravel().tolist()))
    if st is not None:
        s13 = st[1].reshape(-1, *st[1].shape[-2:])[PANEL] if st[1].ndim >= 3 else None
        if s13 is not None:
            R["B_psana"]["psana_status_mask_name"] = st[0]
            R["B_psana"]["psana_status_mask_at_cluster(1=good)"] = [int(s13[y, x]) for x, y in CLUSTER]
    print("[B]", json.dumps({k: v for k, v in R["B_psana"].items() if "window" not in k}, indent=1), flush=True)

    # A vs B on the same event: r0269 images with small image_num
    cmp = []
    for f in sorted(glob.glob(str(DATA / f"r{run_no:04d}_idx-data_*_integrated.expt"))):
        n = int(re.search(r"idx-data_(\d+)_", f).group(1))
        if n < len(vals):
            p, _ = dxtbx_panel(f)
            cmp.append({"expt": os.path.basename(f), "event": n,
                        "dxtbx": [float(p[y, x]) for x, y in CLUSTER], "psana": vals[n].tolist(),
                        "max_abs_diff": float(np.max(np.abs(np.array([p[y, x] for x, y in CLUSTER]) - vals[n])))})
        if len(cmp) >= 3:
            break
    R["A_vs_B_same_event"] = cmp
    for c in cmp:
        print("[A vs B]", c["expt"], "max |dxtbx - psana| =", c["max_abs_diff"], flush=True)

    allA = np.array([[s["cluster"][f"{x},{y}"] for x, y in CLUSTER] for s in R["A_dxtbx"]])
    R["summary"] = {
        "n_images_dxtbx": len(R["A_dxtbx"]), "runs": a.runs,
        "stuck_160_135_values": sorted({round(v, 3) for v in allA[:, 0]}),
        "neighbours_range": [float(allA[:, 1:].min()), float(allA[:, 1:].max())],
        "all_images_show_defect": bool((np.abs(allA[:, 0] - 128530.24) < 1).all() and (allA[:, 1:] < -10000).all()),
        "old_mask_good_at_cluster_all": bool(all(all(s["old_mask_good_at_cluster"]) for s in R["A_dxtbx"])),
    }
    print("[SUMMARY]", json.dumps(R["summary"], indent=1), flush=True)
    (out / "psana_confirm_defect.json").write_text(json.dumps(R, indent=1, default=str))


if __name__ == "__main__":
    main()
