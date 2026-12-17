#!/usr/bin/env python
"""Raw-ADC look at the panel-13 cluster WITHOUT calibration constants. READ-ONLY.

Workaround for the calibration DB (psdmint.sdf.slac.stanford.edu) TLS
certificate that expired 2026-11-01: psana2 DataSource(skip_calib_load='all')
does not contact the DB. det.raw.raw(evt) is the uncalibrated 16-bit word
(bits 14-15 = Jungfrau gain stage, bits 0-13 = ADC). No pedestal/gain applied,
so these are NOT the calibrated values used by extraction.

Env: source /sdf/group/lcls/ds/tools/cctbx/psana2_setup.sh
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

CLUSTER = [(160, 135), (158, 134), (159, 134), (160, 134), (159, 135), (161, 135), (162, 136), (163, 136)]
PANEL = 13
Y0, Y1, X0, X1 = 131, 140, 155, 168


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--runs", default="269,280,289")
    ap.add_argument("--n-events", type=int, default=100)
    a = ap.parse_args()
    from psana import DataSource

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    R = {}
    for r in [int(x) for x in a.runs.split(",")]:
        ds = DataSource(exp="mfx101555026", run=r, max_events=a.n_events, skip_calib_load="all")
        run = next(ds.runs())
        det = run.Detector("jungfrau")
        cl, win = [], []
        shape = None
        for evt in run.events():
            raw = det.raw.raw(evt)
            if raw is None:
                continue
            raw = np.asarray(raw)
            shape = raw.shape
            p = raw[PANEL].astype(np.int64)
            cl.append([int(p[y, x]) for x, y in CLUSTER])
            win.append(p[Y0:Y1, X0:X1])
        cl = np.array(cl)
        win = np.array(win)
        adc, gain = cl & 0x3FFF, cl >> 14
        wadc, wgain = win & 0x3FFF, win >> 14
        mask_cl = np.zeros(win.shape[1:], bool)
        for x, y in CLUSTER:
            mask_cl[y - Y0, x - X0] = True
        R[str(r)] = {
            "n_events": int(len(cl)), "raw_shape": list(shape) if shape else None,
            "cluster_xy": CLUSTER,
            "cluster_adc_mean": adc.mean(0).round(1).tolist(),
            "cluster_adc_std": adc.std(0).round(2).tolist(),
            "cluster_gain_stages_seen": [sorted(set(gain[:, i].tolist())) for i in range(len(CLUSTER))],
            "other_window_adc_mean_median": float(np.median(wadc.mean(0)[~mask_cl])),
            "other_window_adc_std_median": float(np.median(wadc.std(0)[~mask_cl])),
            "other_window_gain_stages_seen": sorted(set(wgain[:, ~mask_cl].ravel().tolist())),
            "window_adc_mean": wadc.mean(0).round(0).astype(int).tolist(),
            "window_adc_std": wadc.std(0).round(1).tolist(),
            "window_gain_mode": np.apply_along_axis(lambda v: np.bincount(v, minlength=4).argmax(), 0, wgain).tolist(),
        }
        print(f"run {r}:", json.dumps({k: v for k, v in R[str(r)].items() if not k.startswith("window")}), flush=True)
    (out / "psana_raw_adc_check.json").write_text(json.dumps(R, indent=1))


if __name__ == "__main__":
    main()
