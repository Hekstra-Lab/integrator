#!/usr/bin/env python
"""Two-panel figure of the Jungfrau panel-13 8-pixel defect. READ-ONLY on all inputs.

(a) full panel 13: UNCALIBRATED raw ADC mean (psana det.raw.raw, run 269,
    100 events) drawn in dxtbx (x, y) layout, original-mask bad pixels,
    pixels stuck in gain stage 3, defect location.
(b) zoom around (160, 135): per-pixel median CALIBRATED shoebox value
    converted to photons (value / (12.398419843/lambda[A])), over every
    shoebox in the original corrected-imageid chunks that covers the pixel
    and has it valid; cluster outlined; original-mask validity.

Inputs (read only)
  FIG_NPZ   $BASE/defectmask_p13_work/fig/psana_raw_panel13_r269_n100.npz
            (fig_dump_psana_raw_panel13.py, psana2 env)
  MASK_NPZ  $BASE/smoke/test9_nan_diag/hot_pixel_audit/r0269_pam_stddev_border2_combined.npz
            (export of the extraction mask, True = good, 32 x 514 x 1030)
  COVER     $BASE/smoke/test9_nan_diag/hot_pixel_audit/pixel_13_160_135_all_covering_rows.parquet
  OLD/NEW chunks_sqrt_squareplus (original and p13defect8)
Outputs (refuses to overwrite): --out-prefix .png/.pdf/.json
Env: integrator-cuda-dev-v2
"""

from __future__ import annotations

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np

BASE = Path("/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx")
FIG_NPZ = BASE / "defectmask_p13_work/fig/psana_raw_panel13_r269_n100.npz"
MASK_NPZ = BASE / "smoke/test9_nan_diag/hot_pixel_audit/r0269_pam_stddev_border2_combined.npz"
COVER = BASE / "smoke/test9_nan_diag/hot_pixel_audit/pixel_13_160_135_all_covering_rows.parquet"
OLD = BASE / "mfx_shoebox_allruns_269_289_no275_024_rg101_corrected_imageid/chunks_sqrt_squareplus"
NEW = BASE / "mfx_shoebox_allruns_269_289_no275_024_rg101_corrected_imageid_p13defect8/chunks_sqrt_squareplus"
HC = 12.398419843320026
PANEL = 13
CENTER = (160, 135)
NEIGH = [(158, 134), (159, 134), (160, 134), (159, 135), (161, 135), (162, 136), (163, 136)]
CLUSTER = [CENTER] + NEIGH
WX0, WX1, WY0, WY1 = 155, 167, 131, 140  # zoom window, x in [WX0, WX1), y in [WY0, WY1)
W = 25


def psana_to_dxtbx(a, fill=np.nan):
    """512x1024 psana panel -> 514x1030 dxtbx layout for DISPLAY.
    ASIC (256x256) blocks shifted by 2 px per ASIC boundary; the 2-px
    big-pixel strips are left as `fill`. Exact inside ASIC 0 (x, y < 256),
    where the defect is; elsewhere only approximate at the strips."""
    out = np.full((514, 1030), fill, dtype=np.float32)
    for br in range(2):
        for bc in range(4):
            out[br * 258:br * 258 + 256, bc * 258:bc * 258 + 256] = \
                a[br * 256:(br + 1) * 256, bc * 256:(bc + 1) * 256]
    return out


def one_chunk(args):
    chunk, rows = args
    rows = np.asarray(rows)
    with np.load(OLD / chunk / "metadata.npz") as m:
        x0 = m["bbox.0"][rows].astype(int)
        y0 = m["bbox.2"][rows].astype(int)
        wl = m["wavelength"][rows].astype(np.float64)
        pn = m["panel"][rows]
    cnt = np.load(OLD / chunk / "counts.npy", mmap_mode="r")
    mk = np.load(OLD / chunk / "mask.npy", mmap_mode="r")
    mk_new = np.load(NEW / chunk / "mask.npy", mmap_mode="r")
    res = []
    for i, r in enumerate(rows):
        assert pn[i] == PANEL
        c = np.asarray(cnt[r], np.float64).reshape(W, W)
        mo = np.asarray(mk[r]).reshape(W, W)
        mn = np.asarray(mk_new[r]).reshape(W, W)
        res.append((int(x0[i]), int(y0[i]), HC / wl[i], c, mo, mn))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-prefix", required=True)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    pre = Path(a.out_prefix)
    outs = [pre.with_suffix(s) for s in (".png", ".pdf", ".json")]
    for o in outs:
        if o.exists():
            raise SystemExit(f"refusing to overwrite {o}")

    import polars as pl

    # ---------------- inputs ----------------
    raw = np.load(FIG_NPZ)
    adc_mean, adc_std, gcount, n_ev = raw["adc_mean"], raw["adc_std"], raw["gain_count"], int(raw["n_events"])
    mask = np.load(MASK_NPZ)["mask"][PANEL]  # 514 x 1030, True = good
    assert mask.shape == (514, 1030)

    cov = pl.read_parquet(COVER)
    groups = cov.group_by("chunk").agg(pl.col("row")).sort("chunk")
    jobs = [(c, r) for c, r in zip(groups["chunk"].to_list(), groups["row"].to_list())]
    with Pool(a.workers) as p:
        parts = p.map(one_chunk, jobs)
    recs = [x for part in parts for x in part]

    # ---------------- per-pixel stats over covering shoeboxes ----------------
    nyw, nxw = WY1 - WY0, WX1 - WX0
    vals_ph = [[[] for _ in range(nxw)] for _ in range(nyw)]
    vals_cal = [[[] for _ in range(nxw)] for _ in range(nyw)]
    n_cov = np.zeros((nyw, nxw), int)
    n_valid_old = np.zeros((nyw, nxw), int)
    n_valid_new = np.zeros((nyw, nxw), int)
    gains = []
    for x0, y0, gain, c, mo, mn in recs:
        gains.append(gain)
        for jy in range(nyw):
            y = WY0 + jy
            if not (y0 <= y < y0 + W):
                continue
            for jx in range(nxw):
                x = WX0 + jx
                if not (x0 <= x < x0 + W):
                    continue
                iy, ix = y - y0, x - x0
                n_cov[jy, jx] += 1
                if mo[iy, ix]:
                    n_valid_old[jy, jx] += 1
                    vals_cal[jy][jx].append(c[iy, ix])
                    vals_ph[jy][jx].append(c[iy, ix] / gain)
                if mn[iy, ix]:
                    n_valid_new[jy, jx] += 1
    med_ph = np.full((nyw, nxw), np.nan)
    med_cal = np.full((nyw, nxw), np.nan)
    for jy in range(nyw):
        for jx in range(nxw):
            if vals_ph[jy][jx]:
                med_ph[jy, jx] = np.median(vals_ph[jy][jx])
                med_cal[jy, jx] = np.median(vals_cal[jy][jx])
    gains = np.array(gains)

    def cell(x, y):
        return y - WY0, x - WX0

    table = []
    for x, y in CLUSTER:
        jy, jx = cell(x, y)
        v = np.array(vals_cal[jy][jx])
        table.append({
            "x": x, "y": y, "role": "centre (stuck +)" if (x, y) == CENTER else "neighbour (stuck -)",
            "n_shoeboxes_covering": int(n_cov[jy, jx]),
            "frac_valid_in_original_chunk_mask": float(n_valid_old[jy, jx] / max(n_cov[jy, jx], 1)),
            "frac_valid_in_p13defect8_chunk_mask": float(n_valid_new[jy, jx] / max(n_cov[jy, jx], 1)),
            "original_detector_mask_good": bool(mask[y, x]),
            "median_photons": float(med_ph[jy, jx]),
            "median_calibrated_value": float(med_cal[jy, jx]),
            "calibrated_value_min_max": [float(v.min()), float(v.max())] if v.size else None,
            "raw_adc_mean": float(adc_mean[y, x]), "raw_adc_std": float(adc_std[y, x]),
            "raw_gain_stage_counts_0to3": gcount[:, y, x].tolist(),
        })

    # stuck-gain-3 pixels on the whole panel (psana layout)
    g3_all = gcount[3] == n_ev
    g3_r, g3_c = np.nonzero(g3_all)
    g3_x = g3_c + 2 * (g3_c // 256)  # dxtbx display coords (exact in ASIC 0)
    g3_y = g3_r + 2 * (g3_r // 256)
    g3_masked = ~mask[g3_y, g3_x]
    in_cluster = np.array([(int(x), int(y)) in CLUSTER for x, y in zip(g3_x, g3_y)])

    # ---------------- figure ----------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import SymLogNorm
    from matplotlib.patches import Rectangle

    from mpl_toolkits.axes_grid1 import make_axes_locatable
    fig = plt.figure(figsize=(16, 15.5))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.15], width_ratios=[1.3, 1.0],
                          hspace=0.22, wspace=0.14, left=0.05, right=0.98, top=0.94, bottom=0.04)

    # (a) full panel
    axa = fig.add_subplot(gs[0, :])
    disp = psana_to_dxtbx(adc_mean)
    vlo, vhi = np.nanpercentile(disp, [1, 99])
    im = axa.imshow(disp, cmap="gray", vmin=vlo, vmax=vhi, origin="upper",
                    interpolation="nearest", aspect="equal")
    bad = np.ma.masked_where(mask, np.ones_like(mask, float))
    axa.imshow(bad, cmap=matplotlib.colors.ListedColormap(["#4da6ff"]), alpha=0.55,
               origin="upper", interpolation="nearest", aspect="equal")
    oth = ~in_cluster
    if oth.any():
        axa.scatter(g3_x[oth & g3_masked], g3_y[oth & g3_masked], s=14, marker="s",
                    facecolors="none", edgecolors="#4da6ff", lw=0.8,
                    label=f"other stuck-gain-3 px, masked ({int((oth & g3_masked).sum())})")
        axa.scatter(g3_x[oth & ~g3_masked], g3_y[oth & ~g3_masked], s=14, marker="s",
                    facecolors="none", edgecolors="orange", lw=0.8,
                    label=f"other stuck-gain-3 px, NOT masked ({int((oth & ~g3_masked).sum())})")
    axa.scatter([CENTER[0]], [CENTER[1]], s=30, c="red", marker="s", zorder=5,
                label="8-px defect cluster (stuck gain 3, NOT in original mask)")
    axa.add_patch(Rectangle((WX0 - 0.5, WY0 - 0.5), WX1 - WX0, WY1 - WY0, fill=False,
                            ec="red", lw=1.8, zorder=6))
    axa.annotate("defect: x 158-163, y 134-136\ncentre (160, 135)  -> zoom (b)",
                 xy=(WX1, (WY0 + WY1) / 2), xytext=(300, 40), color="red", fontsize=11,
                 fontweight="bold", bbox=dict(boxstyle="round", fc="white", ec="red", alpha=0.95),
                 arrowprops=dict(arrowstyle="->", color="red", lw=1.6))
    axa.set_xlim(-0.5, 1029.5)
    axa.set_ylim(513.5, -0.5)
    axa.set_xlabel("x  (fast axis, pixels; dxtbx panel coordinates)")
    axa.set_ylabel("y  (slow axis, pixels)")
    axa.set_title(f"(a) Jungfrau panel 13 (dxtbx panel index 13): mean UNCALIBRATED raw ADC, "
                  f"run 269, {n_ev} events\n"
                  "light blue = bad in original mask r0269_pam_stddev_border2_combined.mask",
                  fontsize=11.5)
    cb = fig.colorbar(im, cax=make_axes_locatable(axa).append_axes("right", size="1.5%", pad=0.08))
    cb.set_label("raw ADC (14-bit, no pedestal/gain), 1-99th pct")
    axa.legend(loc="lower right", fontsize=9, framealpha=0.9)

    # (b) zoom
    axb = fig.add_subplot(gs[1, 0])
    norm = SymLogNorm(linthresh=10, vmin=-2.5e3, vmax=1.5e4, base=10)
    ext = (WX0 - 0.5, WX1 - 0.5, WY1 - 0.5, WY0 - 0.5)
    imb = axb.imshow(med_ph, cmap="RdBu_r", norm=norm, extent=ext, origin="upper",
                     interpolation="nearest", aspect="equal")
    for jy in range(nyw):
        for jx in range(nxw):
            x, y = WX0 + jx, WY0 + jy
            v = med_ph[jy, jx]
            if np.isnan(v):
                continue
            isc = (x, y) in CLUSTER
            txt = f"{v:.0f}" if abs(v) >= 10 else f"{v:.1f}"
            axb.text(x, y, txt, ha="center", va="center",
                     fontsize=8 if isc else 7.5, fontweight="bold" if isc else "normal",
                     color="white" if abs(v) > 300 else "black")
            if not mask[y, x]:
                axb.add_patch(Rectangle((x - 0.5, y - 0.5), 1, 1, fill=False, hatch="///",
                                        ec="gray", lw=0))
    for x, y in NEIGH:
        axb.add_patch(Rectangle((x - 0.5, y - 0.5), 1, 1, fill=False, ec="black", lw=1.6))
    axb.add_patch(Rectangle((CENTER[0] - 0.5, CENTER[1] - 0.5), 1, 1, fill=False, ec="lime",
                            lw=3.2))
    axb.set_xticks(range(WX0, WX1))
    axb.set_yticks(range(WY0, WY1))
    axb.tick_params(labelsize=8)
    axb.set_xlabel("x (pixels, panel 13)")
    axb.set_ylabel("y (pixels, panel 13)")
    axb.set_title(f"(b) zoom x {WX0}-{WX1 - 1}, y {WY0}-{WY1 - 1}: median CALIBRATED value in PHOTONS\n"
                  f"over the {len(recs):,} shoeboxes covering (160,135) (each pixel: shoeboxes covering it)\n"
                  "green = stuck centre (160,135); black = 7 stuck neighbours; all pixels shown valid in original mask",
                  fontsize=10.5)
    cbb = fig.colorbar(imb, cax=make_axes_locatable(axb).append_axes("right", size="4%", pad=0.08))
    cbb.set_label("photons (symlog scale)")

    # table
    axt = fig.add_subplot(gs[1, 1])
    axt.axis("off")
    hdr = f"{'(x, y)':<11}{'photons':>9}{'calib.':>10}{'raw':>7}{'gain':>5}{'orig':>6}{'fixed':>8}"
    lines = [hdr, "-" * len(hdr)]
    for t in table:
        stg = [k for k, c in enumerate(t["raw_gain_stage_counts_0to3"]) if c][0] \
            if sum(1 for c in t["raw_gain_stage_counts_0to3"] if c) == 1 else "mix"
        lines.append(f"({t['x']},{t['y']})".ljust(11)
                     + f"{t['median_photons']:>9,.0f}{t['median_calibrated_value']:>10,.0f}"
                     f"{t['raw_adc_mean']:>7.0f}{stg!s:>5}"
                     f"{'valid' if t['original_detector_mask_good'] else 'BAD':>6}"
                     f"{'masked' if t['frac_valid_in_p13defect8_chunk_mask'] == 0 else 'VALID':>8}")
    g_lo, g_hi = gains.min(), gains.max()
    notes = [
        "",
        "Columns",
        " photons : median calibrated shoebox value / gain",
        f"           (gain = 12.398/wavelength[A] = {g_lo:.3f}-{g_hi:.3f})",
        " calib.  : median calibrated detector value BEFORE",
        "           photon conversion (units as written by",
        "           dxtbx/psana calibration; not re-verified)",
        f" raw     : mean uncalibrated ADC, run 269, {n_ev} events",
        "           (std 0 for all 8 px)",
        " gain    : Jungfrau gain stage in every event",
        " orig    : r0269_pam_stddev_border2_combined.mask",
        " fixed   : p13defect8 chunk mask (built 2026-11-08)",
        "",
        "Raw detector readings: centre ADC 0, the 7",
        "neighbours ADC 16,383 (14-bit max), all in gain 3,",
        "in every event checked (runs 269/280/289).",
        "",
        f"Centre pixel valid in {table[0]['frac_valid_in_original_chunk_mask']:.0%} of "
        f"{table[0]['n_shoeboxes_covering']:,} original",
        "shoeboxes covering it; identical calibrated value",
        f"{table[0]['calibrated_value_min_max'][0]:,.2f} in every one.",
    ]
    axt.text(0.0, 1.0, "\n".join(lines + notes), family="monospace", fontsize=9.6,
             va="top", ha="left", transform=axt.transAxes)
    axt.set_title("Defect pixels (panel 13)", fontsize=11, loc="left")

    fig.suptitle("MFX mfx101555026: stuck 8-pixel cluster on Jungfrau panel 13, "
                 "missing from the extraction mask", fontsize=14, fontweight="bold", y=0.995)
    fig.text(0.01, 0.003,
             "Panel (a) maps psana 512x1024 to the dxtbx 514x1030 layout by shifting ASIC blocks "
             "(big-pixel strips blank); exact in ASIC 0 where the defect lies.  "
             "Read-only; inputs: psana det.raw.raw, original chunks, mask export.",
             fontsize=8, color="dimgray")
    fig.savefig(outs[0], dpi=170, bbox_inches="tight")
    fig.savefig(outs[1], bbox_inches="tight")

    summ = {
        "inputs": {"psana_npz": str(FIG_NPZ), "mask_npz": str(MASK_NPZ), "cover": str(COVER),
                   "old_chunks": str(OLD), "new_chunks": str(NEW)},
        "n_shoeboxes": len(recs), "gain_range": [float(g_lo), float(g_hi)],
        "cluster_table": table,
        "panel13_stuck_gain3_all_events": {
            "n_total": int(g3_all.sum()), "n_in_cluster": int(in_cluster.sum()),
            "n_other_masked": int((~in_cluster & g3_masked).sum()),
            "n_other_not_masked": int((~in_cluster & ~g3_masked).sum()),
            "other_not_masked_xy_dxtbx": [[int(x), int(y)] for x, y, m, ic in
                                          zip(g3_x, g3_y, g3_masked, in_cluster) if not m and not ic][:50],
        },
        "reference_pixels_photon_quantiles_p5_p50_p95": {
            f"{x},{y}": np.quantile(vals_ph[y - WY0][x - WX0], [0.05, 0.5, 0.95]).round(2).tolist()
            for x, y in [(WX0, WY0), (157, 135), (165, 138)]},
        "zoom_window_original_mask_all_good": bool(mask[WY0:WY1, WX0:WX1].all()),
        "zoom_median_photons": np.round(med_ph, 2).tolist(),
        "zoom_n_valid_old": n_valid_old.tolist(),
    }
    outs[2].write_text(json.dumps(summ, indent=1))
    print(json.dumps({k: v for k, v in summ.items() if k not in ("zoom_median_photons", "zoom_n_valid_old")},
                     indent=1))


if __name__ == "__main__":
    main()
