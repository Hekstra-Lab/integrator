#!/usr/bin/env python
"""Dump UNCALIBRATED panel-13 raw ADC + gain stage for the defect figure. READ-ONLY.

psana2 DataSource(skip_calib_load='all') -> det.raw.raw(evt)[13]
(16-bit word: bits 14-15 = Jungfrau gain stage, bits 0-13 = ADC).
No pedestal/gain applied (calib DB TLS cert expired 2026-11-01).
psana layout 512 x 1024 (row, col); NOT the dxtbx 514 x 1030 layout.

Env: source /sdf/group/lcls/ds/tools/cctbx/psana2_setup.sh
Writes only --out (refuses to overwrite).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

PANEL = 13


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--run", type=int, default=269)
    ap.add_argument("--n-events", type=int, default=100)
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")
    out.parent.mkdir(parents=True, exist_ok=True)

    from psana import DataSource

    ds = DataSource(exp="mfx101555026", run=a.run, max_events=a.n_events, skip_calib_load="all")
    run = next(ds.runs())
    det = run.Detector("jungfrau")
    s_adc = s2_adc = None
    gcount = None
    n = 0
    for evt in run.events():
        raw = det.raw.raw(evt)
        if raw is None:
            continue
        p = np.asarray(raw)[PANEL].astype(np.int64)
        adc = (p & 0x3FFF).astype(np.float64)
        g = p >> 14
        if s_adc is None:
            s_adc = np.zeros_like(adc)
            s2_adc = np.zeros_like(adc)
            gcount = np.zeros((4,) + adc.shape, np.int32)
        s_adc += adc
        s2_adc += adc * adc
        for k in range(4):
            gcount[k] += g == k
        n += 1
    mean = s_adc / n
    std = np.sqrt(np.maximum(s2_adc / n - mean * mean, 0))
    np.savez_compressed(
        out,
        adc_mean=mean.astype(np.float32),
        adc_std=std.astype(np.float32),
        gain_count=gcount,
        n_events=n,
        run=a.run,
        panel=PANEL,
        note="uncalibrated det.raw.raw; psana (row, col) layout 512x1024",
    )
    print(f"run {a.run}: {n} events, panel {PANEL}, shape {mean.shape} -> {out}")
    for x, y in [(160, 135), (158, 134), (163, 136), (170, 140)]:
        print(f"  (x={x}, y={y}) adc mean {mean[y, x]:.1f} std {std[y, x]:.2f} "
              f"gain counts {gcount[:, y, x].tolist()}")


if __name__ == "__main__":
    main()
