#!/usr/bin/env python
"""PHASE B -- hot / near-saturated pixel audit. READ-ONLY.

Reads the corrected-image_id sqrt_squareplus chunks, the Test 9 / Test 8-Claude
epoch-8 checkpoints (selected by STORED epoch) and detector-mask .npz files
converted by hot_pixel_cctbx_inputs.py. Writes ONLY under --out-dir
($BASE/smoke/test9_nan_diag/...). Never trains, never steps an optimizer,
never modifies chunks, masks, configs, checkpoints or src/.

Detector coordinates (src/integrator/cli/make_shoeboxes.py, MFX path):
  metadata bbox.{0..5} = fixed_bbox (x0, x1, y0, y1, 0, 1) of the 25x25 crop;
  flat pixel p -> iy = p // 25, ix = p % 25 -> detector (panel, y0+iy, x0+ix).
  The shoebox mask is (finite & detector-mask-good & inside-panel), so a
  pixel with mask True was NOT excluded by the extraction detector mask.

Modes
  scan            all chunks, numpy only, multiprocess:
                    per-row max valid pixel (photons = counts / (12.3984/lambda)),
                    candidate table (max > --cand-ph), every valid pixel >
                    --hot-ph with detector coords, histograms of row maxima and
                    of raw pixel values (to find a saturation plateau)
  qi              GPU, every row of every chunk: T9 and T8 qi mean/scale from the
                    epoch-8 weights (encoders + qi surrogate only, deterministic)
  analyze         recurrence at fixed detector coords, detector-mask coverage,
                    trusted range / DIALS flags (if present), isolation,
                    association hot-pixel <-> T9 qi_mean << 0
  counterfactual  GPU: original vs ONLY-the-extreme-pixel masked (in memory),
                    plus a control that masks one ordinary pixel instead;
                    T9 and T8 per-reflection outputs and batch gradient norms
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

BASE = Path("/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx")
CHUNK_DIR = BASE / "mfx_shoebox_allruns_269_289_no275_024_rg101_corrected_imageid/chunks_sqrt_squareplus"
HC = 12.398419843320026
W = H = 25
T0 = time.time()
DEFECT: list = []
TRUSTED = (-10.0, 2.0e6)

META_COLS = ["row_id", "image_id", "panel", "bbox.0", "bbox.2", "d", "wavelength",
             "intensity.sum.value", "intensity.sum.variance", "background.mean",
             "xyzcal.px.0", "xyzcal.px.1", "xyzobs.px.value.0", "xyzobs.px.value.1",
             "is_train", "is_val", "reflection_id", "refl_ids"]


def log(*a):
    print(f"[{time.time() - T0:8.1f}s]", *a, flush=True)


def chunk_dirs():
    return sorted(p for p in CHUNK_DIR.iterdir() if p.is_dir() and p.name.startswith("chunk_"))


# =================================================================== scan
RAW_EDGES = None  # set in worker


def _scan_chunk(args):
    import numpy as np
    import polars as pl

    ci, path, cand_ph, hot_ph, raw_lo, raw_hi, raw_step = args
    path = Path(path)
    counts = np.load(path / "counts.npy", mmap_mode="r")
    mask = np.load(path / "mask.npy", mmap_mode="r")
    with np.load(path / "metadata.npz", allow_pickle=False) as m:
        meta = {k: m[k].copy() for k in META_COLS if k in m.files}
    n = counts.shape[0]
    gain = (HC / meta["wavelength"]).astype(np.float32)
    row_max = np.empty(n, np.float32)
    row_arg = np.empty(n, np.int32)
    row_max_any = np.empty(n, np.float32)
    n_hot = np.zeros(n, np.int16)
    n_gt1000 = np.zeros(n, np.int16)
    raw_edges = np.arange(raw_lo, raw_hi + raw_step, raw_step, dtype=np.float64)
    raw_hist = np.zeros(len(raw_edges) + 1, np.int64)  # [<lo], bins, [>=hi]
    raw_hist_masked = np.zeros_like(raw_hist)
    hot_px = []
    step = 5000
    for s in range(0, n, step):
        c = np.asarray(counts[s:s + step], dtype=np.float32)
        mk = np.asarray(mask[s:s + step], dtype=bool)
        g = gain[s:s + step, None]
        cv = np.where(mk, c, -np.inf)
        a = cv.argmax(1)
        row_arg[s:s + step] = a
        row_max[s:s + step] = cv[np.arange(len(c)), a] / g[:, 0]
        row_max_any[s:s + step] = c.max(1) / g[:, 0]
        ph = c / g
        hv = mk & (ph > hot_ph)
        n_hot[s:s + step] = hv.sum(1)
        n_gt1000[s:s + step] = (mk & (ph > 1000)).sum(1)
        for arr, hist in ((c[mk], raw_hist), (c[~mk], raw_hist_masked)):
            big = arr[arr >= raw_lo]
            hist[0] += arr.size - big.size
            idx = np.searchsorted(raw_edges, big, side="right")
            hist += np.bincount(idx, minlength=len(hist))[: len(hist)]
        rr, pp = np.nonzero(hv)
        for r, p in zip(rr, pp):
            hot_px.append((ci, s + int(r), int(p), float(c[r, p]), float(ph[r, p])))
    sel = np.flatnonzero(row_max > cand_ph)
    cand = None
    if sel.size:
        cn = np.asarray(counts[sel], dtype=np.float32)
        mk = np.asarray(mask[sel], dtype=bool)
        g = gain[sel, None]
        ph = cn / g
        a = row_arg[sel]
        iy, ix = a // W, a % W
        img = ph.reshape(-1, H, W)
        mk2 = mk.reshape(-1, H, W)
        nb_mean, nb_max, sec = [], [], []
        for k in range(len(sel)):
            y, x = int(iy[k]), int(ix[k])
            y0, y1, x0, x1 = max(0, y - 1), min(H, y + 2), max(0, x - 1), min(W, x + 2)
            win = img[k, y0:y1, x0:x1].copy()
            wm = mk2[k, y0:y1, x0:x1].copy()
            wm[y - y0, x - x0] = False
            v = win[wm]
            nb_mean.append(float(v.mean()) if v.size else float("nan"))
            nb_max.append(float(v.max()) if v.size else float("nan"))
            flat = np.where(mk[k], ph[k], -np.inf)
            flat[a[k]] = -np.inf
            sec.append(float(flat.max()))
        strings = pl.read_parquet(path / "strings.parquet", columns=["source_refl"])["source_refl"]
        cand = {
            "chunk_idx": np.full(len(sel), ci, np.int32), "chunk": [path.name] * len(sel),
            "row": sel.astype(np.int64),
            "max_ph": row_max[sel], "max_raw": row_max[sel] * gain[sel],
            "max_any_ph": row_max_any[sel], "argmax": a, "iy": iy, "ix": ix,
            "det_x": (meta["bbox.0"][sel] + ix).astype(np.int32),
            "det_y": (meta["bbox.2"][sel] + iy).astype(np.int32),
            "second_ph": np.array(sec, np.float32),
            "nb3_mean_ph": np.array(nb_mean, np.float32), "nb3_max_ph": np.array(nb_max, np.float32),
            "sum_ph": np.where(mk, ph, 0).sum(1).astype(np.float32),
            "n_mask": mk.sum(1).astype(np.int16), "n_hot": n_hot[sel], "n_gt1000": n_gt1000[sel],
            "gain": gain[sel],
            "source_refl": [strings[int(i)] for i in sel],
        }
        for k in META_COLS:
            if k in meta:
                cand[k] = meta[k][sel]
        cand = pl.DataFrame(cand)
    hist_edges = np.arange(-2, 5.01, 0.02)
    with np.errstate(divide="ignore", invalid="ignore"):
        lh = np.log10(np.where(row_max > 0, row_max, 1e-3))
    is_train = meta["is_train"].astype(bool)
    return {
        "ci": ci, "n": n, "n_train": int(is_train.sum()),
        "cand": cand, "hot_px": hot_px,
        "row_max_hist_all": np.histogram(lh, hist_edges)[0],
        "row_max_hist_train": np.histogram(lh[is_train], hist_edges)[0],
        "raw_hist": raw_hist, "raw_hist_masked": raw_hist_masked,
        "n_rows_gt": {t: int((row_max > t).sum()) for t in (100, 1000, 2000, 5000, 10000)},
        "n_rows_gt_train": {t: int((row_max[is_train] > t).sum()) for t in (100, 1000, 2000, 5000, 10000)},
        "row_max": row_max,
    }


def do_scan(a, out):
    import multiprocessing as mp

    import numpy as np
    import polars as pl

    dirs = chunk_dirs()
    if a.max_chunks:
        dirs = dirs[: a.max_chunks]
    log(f"scan {len(dirs)} chunks with {a.nproc} procs; cand > {a.cand_ph} ph, hot > {a.hot_ph} ph")
    jobs = [(i, str(p), a.cand_ph, a.hot_ph, a.raw_lo, a.raw_hi, a.raw_step) for i, p in enumerate(dirs)]
    cands, hot, tot = [], [], None
    row_max_all = [None] * len(dirs)
    n_rows = np.zeros(len(dirs), np.int64)
    with mp.get_context("spawn").Pool(a.nproc) as pool:
        for k, r in enumerate(pool.imap_unordered(_scan_chunk, jobs, chunksize=2)):
            if r["cand"] is not None:
                cands.append(r["cand"])
            hot.extend(r["hot_px"])
            row_max_all[r["ci"]] = r["row_max"]
            n_rows[r["ci"]] = r["n"]
            if tot is None:
                tot = {k2: (v.copy() if hasattr(v, "copy") else v) for k2, v in r.items()
                       if k2 not in ("cand", "hot_px", "row_max", "ci")}
                tot["n_rows_gt"] = dict(r["n_rows_gt"]); tot["n_rows_gt_train"] = dict(r["n_rows_gt_train"])
            else:
                for k2 in ("n", "n_train"):
                    tot[k2] += r[k2]
                for k2 in ("row_max_hist_all", "row_max_hist_train", "raw_hist", "raw_hist_masked"):
                    tot[k2] += r[k2]
                for k2 in ("n_rows_gt", "n_rows_gt_train"):
                    for t, v in r[k2].items():
                        tot[k2][t] += v
            if k % 100 == 0:
                log(f"  {k + 1}/{len(dirs)} chunks")
    cand = pl.concat(cands).sort(["chunk_idx", "row"])
    cand.write_parquet(out / "scan_candidates.parquet")
    hp = pl.DataFrame(hot, schema=["chunk_idx", "row", "pix", "raw", "ph"], orient="row")
    hp.write_parquet(out / "scan_hot_pixels.parquet")
    np.save(out / "scan_row_max_ph.npy", np.concatenate(row_max_all).astype(np.float32))
    np.save(out / "scan_chunk_n_rows.npy", n_rows)
    raw_edges = np.arange(a.raw_lo, a.raw_hi + a.raw_step, a.raw_step)
    S = {"n_rows": int(tot["n"]), "n_train": int(tot["n_train"]), "n_chunks": len(dirs),
         "n_rows_max_gt_ph": tot["n_rows_gt"], "n_train_rows_max_gt_ph": tot["n_rows_gt_train"],
         "n_candidates": cand.height, "n_hot_pixels": hp.height,
         "row_max_log10_edges": np.arange(-2, 5.01, 0.02).round(3).tolist(),
         "row_max_hist_all": tot["row_max_hist_all"].tolist(),
         "row_max_hist_train": tot["row_max_hist_train"].tolist(),
         "raw_edges": raw_edges.tolist(),
         "raw_hist_valid": tot["raw_hist"].tolist(), "raw_hist_masked": tot["raw_hist_masked"].tolist(),
         "args": vars(a)}
    (out / "scan_summary.json").write_text(json.dumps(S, indent=1, default=str))
    log(f"scan done: {S['n_rows']:,} rows, candidates {cand.height:,}, hot pixels {hp.height:,}; "
        f"rows max>5000ph {S['n_rows_max_gt_ph'][5000]:,}")


# =================================================================== models
def build_models(device):
    import ckpt_nonfinite_diag as cd

    cd.install_shm_manager_shim()
    import numpy as np

    cfg9, cfg8, dl = cd.build_env(device)
    art = np.load(Path(cfg9["data_loader"]["args"]["chunk_dir"]) / "wilson_bg_running_sums.npy",
                  allow_pickle=True).item()
    ck9 = cd.ckpt_checks(cd.RUN9, art, "T9")
    ck8 = cd.ckpt_checks(cd.RUN8, art, "T8")
    c9, c8 = cd.ckpt_for_stored_epoch(ck9, 8), cd.ckpt_for_stored_epoch(ck8, 8)
    m9, i9 = cd.load_model(cfg9, c9, device)
    m8, i8 = cd.load_model(cfg8, c8, device)
    m9.eval(); m8.eval()  # no dropout/BN in these models; eval == train
    log(f"T9 {i9}\nT8 {i8}")
    return cd, dl, {"t9": m9, "t8": m8}, {"t9": i9, "t8": i8}


def qi_only(model, shoebox, mask):
    import torch

    b = shoebox.shape[0]
    sb = (shoebox * mask).reshape(b, 1, *model.shoebox_shape)
    qi = model.surrogates["qi"](model.encoders["k_i"](sb), model.encoders["r_i"](sb))
    qbg = model.surrogates["qbg"](model.encoders["k_bg"](sb), model.encoders["r_bg"](sb))
    return qi.mean, qi.scale, qbg.mean


def do_qi(a, out):
    import numpy as np
    import torch

    device = torch.device("cuda")
    cd, dl, models, info = build_models(device)
    dirs = chunk_dirs()
    if a.max_chunks:
        dirs = dirs[: a.max_chunks]
    n_rows = np.load(out / "scan_chunk_n_rows.npy") if (out / "scan_chunk_n_rows.npy").exists() else None
    res = {k: [] for k in ("t9_qi_mean", "t9_qi_scale", "t9_qbg_mean", "t8_qi_mean", "t8_qi_scale", "t8_qbg_mean")}
    import threading
    import queue

    q = queue.Queue(maxsize=3)

    def reader():
        for p in dirs:
            sb = np.load(p / "shoebox.npy")
            mk = np.load(p / "mask.npy")
            q.put((p, sb, mk))
        q.put(None)

    threading.Thread(target=reader, daemon=True).start()
    k = 0
    with torch.no_grad():
        while True:
            item = q.get()
            if item is None:
                break
            p, sb, mk = item
            if n_rows is not None and len(sb) != n_rows[k]:
                raise SystemExit(f"row count mismatch {p}")
            parts = {kk: [] for kk in res}
            for s in range(0, len(sb), a.bs):
                x = torch.from_numpy(sb[s:s + a.bs]).to(device, non_blocking=True).float()
                m = torch.from_numpy(mk[s:s + a.bs]).to(device, non_blocking=True).float()
                for kind, mdl in models.items():
                    qm, qs, bm = qi_only(mdl, x, m)
                    parts[f"{kind}_qi_mean"].append(qm.float().cpu())
                    parts[f"{kind}_qi_scale"].append(qs.float().cpu())
                    parts[f"{kind}_qbg_mean"].append(bm.float().cpu())
            for kk in res:
                res[kk].append(torch.cat(parts[kk]).numpy())
            k += 1
            if k % 100 == 0:
                log(f"  qi {k}/{len(dirs)} chunks")
    for kk, v in res.items():
        np.save(out / f"qi_{kk}.npy", np.concatenate(v).astype(np.float32))
    (out / "qi_models.json").write_text(json.dumps(info, indent=1))
    t9 = np.concatenate(res["t9_qi_mean"])
    log(f"qi done: {len(t9):,} rows; T9 qi_mean < 0: {(t9 < 0).mean():.2e}, < -1000: {(t9 < -1000).sum():,}")


# =================================================================== analyze
def do_analyze(a, out):
    import numpy as np
    import polars as pl

    cand = pl.read_parquet(out / "scan_candidates.parquet")
    hp = pl.read_parquet(out / "scan_hot_pixels.parquet")
    n_rows = np.load(out / "scan_chunk_n_rows.npy")
    offs = np.concatenate([[0], np.cumsum(n_rows)[:-1]])
    row_max = np.load(out / "scan_row_max_ph.npy")
    R = {}
    # attach detector coords + image to every hot pixel
    key = cand.select(["chunk_idx", "row", "image_id", "panel", "bbox.0", "bbox.2", "source_refl",
                       "intensity.sum.value", "d", "is_train", "gain"])
    hp = hp.join(key, on=["chunk_idx", "row"], how="left").with_columns(
        (pl.col("bbox.0") + pl.col("pix") % W).cast(pl.Int32).alias("det_x"),
        (pl.col("bbox.2") + pl.col("pix") // W).cast(pl.Int32).alias("det_y"),
        pl.col("panel").cast(pl.Int32),
        pl.col("source_refl").str.slice(0, 5).alias("run"),
    )
    # one event per (image, detector pixel): the same physical pixel can sit in
    # several overlapping shoeboxes of one image
    ev = hp.unique(subset=["image_id", "panel", "det_x", "det_y"])
    R["n_hot_pixel_entries"] = hp.height
    R["n_hot_pixel_events_unique_image_pixel"] = ev.height
    R["n_images_with_hot_pixel"] = ev["image_id"].n_unique()
    R["n_distinct_detector_pixels"] = ev.select(["panel", "det_x", "det_y"]).unique().height

    # ---------- recurrence at fixed detector coordinates
    rec = (ev.group_by(["panel", "det_x", "det_y"])
           .agg(pl.len().alias("n_images"), pl.col("run").n_unique().alias("n_runs"),
                pl.col("ph").median().alias("ph_median"), pl.col("ph").max().alias("ph_max"),
                pl.col("raw").median().alias("raw_median"),
                pl.col("intensity.sum.value").median().alias("dials_I_median"),
                pl.col("d").median().alias("d_median"))
           .sort("n_images", descending=True))
    rec.write_csv(out / "an_recurrence_by_detector_pixel.csv")
    n_img = rec["n_images"].to_numpy()
    R["recurrence"] = {
        "n_pixels_seen_in_1_image": int((n_img == 1).sum()),
        "n_pixels_seen_in_2_9_images": int(((n_img >= 2) & (n_img < 10)).sum()),
        "n_pixels_seen_in_10plus_images": int((n_img >= 10).sum()),
        "n_pixels_seen_in_100plus_images": int((n_img >= 100).sum()),
        "frac_events_at_pixels_with_10plus_images": float(n_img[n_img >= 10].sum() / max(1, n_img.sum())),
        "frac_events_at_pixels_with_100plus_images": float(n_img[n_img >= 100].sum() / max(1, n_img.sum())),
        "top20": rec.head(20).to_dicts(),
    }
    # chance expectation for random (Bragg) positions, per image
    n_px_det = 32 * 514 * 1030
    R["recurrence"]["chance_expected_pairs_same_pixel"] = float(ev.height ** 2 / (2 * n_px_det))
    # +-1 px neighbourhood clustering of recurring pixels
    top = rec.filter(pl.col("n_images") >= 10)
    R["recurrence"]["n_recurring_pixels_(>=10img)"] = top.height

    # ---------- detector-mask coverage
    cov = {}
    for npz in sorted(out.glob("*.npz")):
        dm = np.load(npz)["mask"]  # True = good
        p = ev["panel"].to_numpy(); x = ev["det_x"].to_numpy(); y = ev["det_y"].to_numpy()
        ok = (p >= 0) & (p < dm.shape[0]) & (y >= 0) & (y < dm.shape[1]) & (x >= 0) & (x < dm.shape[2])
        good = np.zeros(len(p), bool)
        good[ok] = dm[p[ok], y[ok], x[ok]]
        nb_bad = np.zeros(len(p), bool)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                yy, xx = np.clip(y + dy, 0, dm.shape[1] - 1), np.clip(x + dx, 0, dm.shape[2] - 1)
                nb_bad |= ok & ~dm[np.clip(p, 0, 31), yy, xx]
        rp = rec["panel"].to_numpy(); rx = rec["det_x"].to_numpy(); ry = rec["det_y"].to_numpy()
        rgood = dm[rp, ry, rx]
        cov[npz.stem] = {"frac_events_pixel_masked_bad": float((~good[ok]).mean()),
                         "frac_events_with_masked_3x3_neighbour": float(nb_bad[ok].mean()),
                         "n_recurring_10plus_pixels_masked_bad": int((~rgood[n_img >= 10]).sum()),
                         "n_recurring_10plus_pixels": int((n_img >= 10).sum())}
    R["detector_mask_coverage"] = cov

    # ---------- isolation / shape of the extreme pixel (candidates: row max > hot_ph)
    hot_rows = cand.filter(pl.col("max_ph") > a.hot_ph).with_columns(
        (pl.col("nb3_mean_ph") / pl.col("max_ph")).alias("nb_ratio"),
        (pl.col("second_ph") / pl.col("max_ph")).alias("second_ratio"),
        (((pl.col("ix") - 12) ** 2 + (pl.col("iy") - 12) ** 2) ** 0.5).alias("dist_center_px"),
        (pl.col("intensity.sum.value") / pl.col("gain")).alias("dials_I_ph"),
    )
    hot_rows = hot_rows.with_columns(
        (pl.col("nb_ratio") < 0.02).alias("isolated_spike"),
        (pl.col("dials_I_ph") < 0.1 * pl.col("max_ph")).alias("dials_I_lt_10pct_of_pixel"),
    )
    R["hot_rows"] = {
        "n": hot_rows.height,
        "frac_isolated_spike(nb3 mean < 2% of peak)": float(hot_rows["isolated_spike"].mean()),
        "frac_dials_I_lt_10pct_of_pixel": float(hot_rows["dials_I_lt_10pct_of_pixel"].mean()),
        "frac_argmax_at_center(dist<=2)": float((hot_rows["dist_center_px"] <= 2).mean()),
        "max_raw_quantiles": {str(q): float(hot_rows["max_raw"].quantile(q)) for q in (0, 0.01, 0.1, 0.5, 0.9, 0.99, 1)},
        "max_ph_quantiles": {str(q): float(hot_rows["max_ph"].quantile(q)) for q in (0, 0.01, 0.1, 0.5, 0.9, 0.99, 1)},
        "d_quantiles": {str(q): float(hot_rows["d"].quantile(q)) for q in (0, 0.1, 0.5, 0.9, 1)},
    }
    # cross-tab isolated x dials
    R["hot_rows"]["crosstab_isolated_vs_dialsI"] = (
        hot_rows.group_by(["isolated_spike", "dials_I_lt_10pct_of_pixel"]).len().sort("len", descending=True).to_dicts())

    # ---------- trusted range / DIALS flags (from hot_pixel_cctbx_inputs.py --mode expt)
    fl = out / "dials_refl_flags_and_trusted_range.csv"
    if fl.exists():
        f = pl.read_csv(fl, infer_schema_length=100000)
        R["dials"] = {"n": f.height}
        if "trusted_max" in f.columns:
            R["dials"]["trusted_range_values"] = f.select(["trusted_min", "trusted_max"]).unique().to_dicts()[:20]
            f = f.with_columns((pl.col("max_raw") >= pl.col("trusted_max")).alias("max_raw_ge_trusted_max"))
            R["dials"]["frac_max_raw_ge_trusted_max"] = float(f["max_raw_ge_trusted_max"].mean())
        for c in [c for c in f.columns if c.startswith("flag_")]:
            R["dials"][f"frac_{c}"] = float(f[c].cast(pl.Float64).mean())
        if "dials_I_sum" in f.columns:
            dI = (f["dials_I_sum"] - f["intensity.sum.value"]).abs()
            R["dials"]["row_mapping_check_max_abs_dI"] = float(dI.max())
            R["dials"]["row_mapping_frac_exact"] = float((dI < 1e-3 * (1 + f["intensity.sum.value"].abs())).mean())
        if "error" in f.columns:
            R["dials"]["n_errors"] = int(f["error"].is_not_null().sum())
        f.write_csv(out / "an_dials_joined.csv")

    # ---------- association with T9 qi << 0
    if (out / "qi_t9_qi_mean.npy").exists():
        t9 = np.load(out / "qi_t9_qi_mean.npy")
        t8 = np.load(out / "qi_t8_qi_mean.npy")
        assert len(t9) == len(row_max)
        hot = row_max > a.hot_ph
        neg = t9 < -1000
        R["association"] = {
            "n_rows": int(len(t9)),
            "n_t9_qi_mean_lt_0": int((t9 < 0).sum()), "n_t9_qi_mean_lt_-100": int((t9 < -100).sum()),
            "n_t9_qi_mean_lt_-1000": int(neg.sum()),
            "n_hot_rows": int(hot.sum()),
            "P(hot | t9<-1000)": float(hot[neg].mean()) if neg.any() else None,
            "P(t9<-1000 | hot)": float(neg[hot].mean()) if hot.any() else None,
            "P(t9<-1000 | not hot)": float(neg[~hot].mean()),
            "row_max_ph_quantiles_given_t9<-1000": {str(q): float(np.quantile(row_max[neg], q)) for q in (0, 0.01, 0.1, 0.5, 0.9, 1)} if neg.any() else None,
            "t9_qi_mean_quantiles_given_hot": {str(q): float(np.quantile(t9[hot], q)) for q in (0, 0.01, 0.1, 0.5, 0.9, 0.99, 1)} if hot.any() else None,
            "t8_qi_mean_quantiles_given_hot": {str(q): float(np.quantile(t8[hot], q)) for q in (0, 0.01, 0.1, 0.5, 0.9, 0.99, 1)} if hot.any() else None,
        }
        # by row max bin
        bins = [0, 100, 1000, 2000, 5000, 10000, 13000, 1e9]
        rows = []
        for lo, hi in zip(bins[:-1], bins[1:]):
            s = (row_max > lo) & (row_max <= hi)
            rows.append({"row_max_ph": f"({lo},{hi}]", "n": int(s.sum()),
                         "frac_t9_lt_-1000": float(neg[s].mean()) if s.any() else None,
                         "frac_t9_lt_0": float((t9[s] < 0).mean()) if s.any() else None,
                         "t9_median": float(np.median(t9[s])) if s.any() else None,
                         "t8_median": float(np.median(t8[s])) if s.any() else None})
        R["association"]["by_row_max_bin"] = rows
        # attach to candidates
        gidx = offs[cand["chunk_idx"].to_numpy()] + cand["row"].to_numpy()
        cand = cand.with_columns(pl.Series("t9_qi_mean", t9[gidx]), pl.Series("t8_qi_mean", t8[gidx]),
                                 pl.Series("global_row", gidx))
        cand.write_parquet(out / "an_candidates_with_qi.parquet")
        # what are the t9<-1000 rows that are NOT hot?
        nh = np.flatnonzero(neg & ~hot)
        R["association"]["n_t9_lt_-1000_not_hot"] = int(len(nh))
        R["association"]["row_max_ph_of_t9_lt_-1000_not_hot_quantiles"] = (
            {str(q): float(np.quantile(row_max[nh], q)) for q in (0, 0.1, 0.5, 0.9, 1)} if len(nh) else None)
        np.save(out / "an_t9_lt_-1000_global_rows.npy", np.flatnonzero(neg))
    (out / "analyze_summary.json").write_text(json.dumps(R, indent=1, default=str))
    log("analyze done")
    print(json.dumps({k: v for k, v in R.items() if k not in ("recurrence",)}, indent=1, default=str)[:6000])
    print(json.dumps({k: v for k, v in R["recurrence"].items() if k != "top20"}, indent=1))
    for r in R["recurrence"]["top20"][:20]:
        print("  ", r)


# =================================================================== counterfactual
def load_rows(dirs, numeric_columns, chunk_idx, rows):
    """Exact ChunkedDataset batch format for arbitrary (chunk, row) pairs."""
    import numpy as np
    import torch

    order = np.lexsort((rows, chunk_idx))
    C, S, M, meta = [], [], [], {k: [] for k in (*numeric_columns, "row_id")}
    for ci in np.unique(chunk_idx):
        sel = order[chunk_idx[order] == ci]
        rr = rows[sel]
        p = dirs[int(ci)]
        C.append(np.asarray(np.load(p / "counts.npy", mmap_mode="r")[rr]))
        S.append(np.asarray(np.load(p / "shoebox.npy", mmap_mode="r")[rr]))
        M.append(np.asarray(np.load(p / "mask.npy", mmap_mode="r")[rr]))
        with np.load(p / "metadata.npz", allow_pickle=False) as m:
            for k in meta:
                meta[k].append(m[k][rr])
    inv = np.empty_like(order)
    inv[order] = np.arange(len(order))
    c = np.concatenate(C)[inv]; s = np.concatenate(S)[inv]; mk = np.concatenate(M)[inv]
    md = {k: torch.as_tensor(np.concatenate(v)[inv]) for k, v in meta.items()}
    return torch.from_numpy(c).float(), torch.from_numpy(s).float(), torch.from_numpy(mk).bool(), md


def per_refl(cd, model, batch, kind, seed):
    """Forward with fixed MC seed; per-reflection outputs (no grad)."""
    import torch
    from torch.distributions import Gamma, Normal, kl_divergence

    from integrator.model.loss.wilson_loss import _kl_divergence_with_mc_fallback

    counts, shoebox, mask, meta = batch
    with torch.no_grad():
        torch.manual_seed(seed)
        out = model(counts, shoebox, mask, meta)
        fo = out["forward_out"]; L = model.loss; qi = out["qi"]
        gain = L.get_gain(meta, counts.shape[0], fo["rates"])
        cph = fo["counts"] / gain[:, None]
        ll = L.observation_model(fo["rates"], cph)
        nll = -(ll.mean(1) * fo["mask"].squeeze(-1)).sum(1)
        d = meta["d"]
        tau = L._get_tau(meta, 1.0 / (4.0 * d.clamp(min=1e-6).pow(2)), d.device)
        mu = 1.0 / tau.clamp(min=L.eps)
        if kind == "t9":
            kli = kl_divergence(qi, Normal(mu, mu))
        else:
            kli = _kl_divergence_with_mc_fallback(qi, Gamma(torch.ones_like(tau), tau.clamp(min=L.eps)), eps=L.eps)
        return {"qi_mean": qi.mean, "qi_scale": qi.scale, "qbg_mean": out["qbg"].mean,
                "nll": nll, "kl_i": kli, "rate_absmax": fo["rates"].abs().amax(dim=(1, 2))}


def batch_grad(model, batch, seed):
    import torch

    names, params = zip(*[(n, p) for n, p in model.named_parameters() if p.requires_grad])
    counts, shoebox, mask, meta = batch
    torch.manual_seed(seed)
    out = model(counts, shoebox, mask, meta)
    fo = out["forward_out"]
    ld = model.loss(rate=fo["rates"], counts=fo["counts"], qp=out["qp"], qi=out["qi"], qbg=out["qbg"],
                    mask=fo["mask"], group_labels=meta["group_label"].long(), metadata=meta)
    pen, _ = model._profile_basis_penalty()
    res = {}
    for t, v in (("total", ld["loss"] + pen), ("nll", ld["neg_ll_mean"]), ("kl_i", ld["kl_i_mean"])):
        gs = torch.autograd.grad(v, params, retain_graph=True, allow_unused=True)
        gs = [torch.zeros_like(p) if g is None else g for g, p in zip(gs, params)]
        res[f"{t}_gnorm"] = float(torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(g) for g in gs])))
        res[f"{t}_finite"] = bool(all(torch.isfinite(g).all() for g in gs))
        res[f"{t}_value"] = float(v.detach())
        if t == "total":
            grp = {}
            for n, g in zip(names, gs):
                k = ".".join(n.split(".")[:2])
                grp.setdefault(k, []).append(torch.linalg.vector_norm(g))
            for k, v2 in grp.items():
                res[f"gnorm[{k}]"] = float(torch.linalg.vector_norm(torch.stack(v2)))
    return res


def do_counterfactual(a, out):
    import numpy as np
    import polars as pl
    import torch

    device = torch.device("cuda")
    cd, dl, models, info = build_models(device)
    dirs = chunk_dirs()
    numeric_columns = list(dl.numeric_columns)
    cand = pl.read_parquet(out / "an_candidates_with_qi.parquet")
    hot = cand.filter(pl.col("max_ph") > a.hot_ph)
    rng = np.random.default_rng(a.seed)
    global DEFECT
    hot_rec = pl.read_csv(out / "an_recurrence_by_detector_pixel.csv").filter(pl.col("n_images") >= 1000)
    neg_rec = pl.read_csv(out / "neg_recurrence_by_detector_pixel.csv").filter(pl.col("n_images") >= 100)
    DEFECT = sorted({(int(r["panel"]), int(r["det_x"]), int(r["det_y"]))
                     for df_ in (hot_rec, neg_rec) for r in df_.iter_rows(named=True)})
    log(f"defect cluster ({len(DEFECT)} px): {DEFECT}")

    # ------------- sets
    sets = {}
    patho = hot.filter(pl.col("t9_qi_mean") < -1000).sort("t9_qi_mean")
    sets["hot_t9_neg"] = patho.head(a.n_set)
    sets["hot_t9_ok"] = hot.filter(pl.col("t9_qi_mean") >= 0).sample(min(a.n_set, hot.filter(pl.col("t9_qi_mean") >= 0).height), seed=a.seed)
    # T9-negative rows that are NOT hot (if any)
    t9neg = np.load(out / "an_t9_lt_-1000_global_rows.npy")
    n_rows = np.load(out / "scan_chunk_n_rows.npy")
    offs = np.concatenate([[0], np.cumsum(n_rows)[:-1]])
    hot_g = set(hot["global_row"].to_list())
    nh = np.array([g for g in t9neg if g not in hot_g], np.int64)
    if len(nh):
        nh = rng.choice(nh, min(a.n_set, len(nh)), replace=False)
        ci = np.searchsorted(offs, nh, side="right") - 1
        sets["notHot_t9_neg"] = pl.DataFrame({"chunk_idx": ci.astype(np.int32), "row": (nh - offs[ci]).astype(np.int64),
                                              "argmax": np.full(len(nh), -1, np.int32)})
    # ordinary reference rows (row max < hot_ph), random over all chunks
    rm_all = np.load(out / "scan_row_max_ph.npy")
    g = rng.choice(len(rm_all), 4 * a.n_set, replace=False)
    g = g[rm_all[g] < a.hot_ph][: a.n_set]
    ci = np.searchsorted(offs, g, side="right") - 1
    sets["ordinary"] = pl.DataFrame({"chunk_idx": ci.astype(np.int32), "row": (g - offs[ci]).astype(np.int64),
                                     "argmax": np.full(len(g), -1, np.int32)})
    log({k: v.height for k, v in sets.items()})

    def masked_variants(batch, argmax):
        c, s, m, md = batch
        m_hot = m.clone(); m_ctrl = m.clone()
        # extreme pixel = argmax of the VALID counts (recomputed; must equal the
        # scan's argmax wherever that is known)
        idx = torch.where(m, c, torch.full_like(c, -float("inf"))).argmax(1)
        known = torch.as_tensor(argmax, dtype=torch.long)
        ok = known >= 0
        if not torch.equal(idx[ok], known[ok]):
            raise SystemExit("argmax mismatch between scan and loaded rows")
        m_hot[torch.arange(len(idx)), idx] = False
        # control: mask ONE ordinary valid pixel (a corner-region pixel far from the
        # peak: the valid pixel with the smallest count in rows 0-4)
        cv = torch.where(m[:, : 5 * W], c[:, : 5 * W], torch.full_like(c[:, : 5 * W], float("inf")))
        ctrl = cv.argmin(1)
        m_ctrl[torch.arange(len(c)), ctrl] = False
        # static defect cluster: every detector pixel that is extreme (hot >= 1000
        # images, or negative < -100 ph in >= 100 images) at FIXED coordinates
        m_def = m.clone()
        pn = md["panel"].long(); bx = md["bbox.0"].long(); by = md["bbox.2"].long()
        pix = torch.arange(W * H)
        for (dp, dx, dy) in DEFECT:
            iy = dy - by; ix = dx - bx
            inside = (pn == dp) & (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
            r = torch.nonzero(inside).flatten()
            m_def[r, (iy[r] * W + ix[r])] = False
        # DIALS/dxtbx trusted range of these experiments ([-10, 2e6] raw units,
        # read from every *_integrated.expt of the hot rows): pixels outside it
        m_tr = m & (c >= TRUSTED[0]) & (c <= TRUSTED[1])
        return {"orig": (c, s, m, md), "mask_extreme_px": (c, s, m_hot, md),
                "mask_control_px": (c, s, m_ctrl, md), "mask_defect_cluster": (c, s, m_def, md),
                "mask_trusted_range": (c, s, m_tr, md)}

    def to_dev(b):
        c, s, m, md = b
        return c.to(device), s.to(device), m.to(device), {k: v.to(device) for k, v in md.items()}

    # ------------- per-reflection comparison
    rows_out = []
    for sname, df in sets.items():
        ci = df["chunk_idx"].to_numpy(); rr = df["row"].to_numpy(); am = df["argmax"].to_numpy()
        batch = load_rows(dirs, numeric_columns, ci, rr)
        var = masked_variants(batch, am)
        res = {}
        for vname, b in var.items():
            b = to_dev(b)
            for kind, mdl in models.items():
                o = per_refl(cd, mdl, b, kind, a.seed)
                for k, v in o.items():
                    res[(vname, kind, k)] = v.float().cpu().numpy()
        for i in range(len(df)):
            r = {"set": sname, "chunk_idx": int(ci[i]), "row": int(rr[i]), "argmax": int(am[i])}
            for c in ("max_ph", "image_id", "panel", "det_x", "det_y", "d", "intensity.sum.value", "gain"):
                if c in df.columns:
                    r[c] = float(df[c][i])
            for (vname, kind, k), v in res.items():
                r[f"{kind}_{k}_{vname}"] = float(v[i])
            rows_out.append(r)
    pr = pl.DataFrame(rows_out)
    pr.write_csv(out / "cf_per_reflection.csv")
    S = {"sets": {k: v.height for k, v in sets.items()}, "per_set": {}}
    for sname in sets:
        s = pr.filter(pl.col("set") == sname)
        d = {}
        for kind in ("t9", "t8"):
            for k in ("qi_mean", "nll", "kl_i", "rate_absmax"):
                for vname in ("orig", "mask_extreme_px", "mask_control_px", "mask_defect_cluster", "mask_trusted_range"):
                    col = f"{kind}_{k}_{vname}"
                    d[f"{col}_median"] = float(s[col].median())
                    d[f"{col}_min"] = float(s[col].min())
                    d[f"{col}_max"] = float(s[col].max())
        d["t9_frac_qi_mean_lt_-1000_orig"] = float((s["t9_qi_mean_orig"] < -1000).mean())
        d["t9_frac_qi_mean_lt_-1000_mask_extreme_px"] = float((s["t9_qi_mean_mask_extreme_px"] < -1000).mean())
        d["t9_frac_qi_mean_lt_-1000_mask_control_px"] = float((s["t9_qi_mean_mask_control_px"] < -1000).mean())
        d["t9_frac_qi_mean_lt_-1000_mask_defect_cluster"] = float((s["t9_qi_mean_mask_defect_cluster"] < -1000).mean())
        d["t9_frac_qi_mean_lt_-1000_mask_trusted_range"] = float((s["t9_qi_mean_mask_trusted_range"] < -1000).mean())
        if "intensity.sum.value" in s.columns:
            dI = (s["intensity.sum.value"] / s["gain"]).to_numpy()
            for kind in ("t9", "t8"):
                for vname in ("orig", "mask_extreme_px", "mask_defect_cluster", "mask_trusted_range"):
                    d[f"{kind}_median_abs(qi-dialsI)_{vname}"] = float(np.median(np.abs(s[f"{kind}_qi_mean_{vname}"].to_numpy() - dI)))
        S["per_set"][sname] = d
        log(sname, {k: round(v, 3) for k, v in d.items() if "median" in k and ("qi_mean" in k or "nll" in k)})

    # ------------- batch gradients: one test reflection + 2047 ordinary train rows
    ctrl_rows = []
    pick = rng.choice(len(dirs), 8, replace=False)
    for ci in pick:
        with np.load(dirs[ci] / "metadata.npz") as m:
            tr = np.flatnonzero(m["is_train"].astype(bool))
        ctrl_rows += [(ci, int(r)) for r in rng.choice(tr, 400, replace=False)]
    ctrl = np.array(ctrl_rows)
    ctrl_ci, ctrl_rr = ctrl[:, 0], ctrl[:, 1]
    # exclude any hot row from the background set
    rm = np.load(out / "scan_row_max_ph.npy")
    keep = rm[offs[ctrl_ci] + ctrl_rr] < a.hot_ph
    ctrl_ci, ctrl_rr = ctrl_ci[keep][: 2047], ctrl_rr[keep][: 2047]
    bg_batch = load_rows(dirs, numeric_columns, ctrl_ci, ctrl_rr)
    G = []
    for sname, df in sets.items():
        df = df.head(a.n_grad)
        for i in range(df.height):
            one = load_rows(dirs, numeric_columns, df["chunk_idx"].to_numpy()[i:i + 1], df["row"].to_numpy()[i:i + 1])
            var = masked_variants(one, df["argmax"].to_numpy()[i:i + 1])
            for vname, b in var.items():
                full = tuple(torch.cat([x, y]) for x, y in zip(b[:3], bg_batch[:3])) + (
                    {k: torch.cat([b[3][k], bg_batch[3][k]]) for k in b[3]},)
                full = to_dev(full)
                for kind, mdl in models.items():
                    g = batch_grad(mdl, full, a.seed)
                    G.append({"set": sname, "i": i, "variant": vname, "model": kind, **g})
        log(f"  grads {sname} done")
    # baseline: the 2047 ordinary rows + 1 more ordinary row
    extra = load_rows(dirs, numeric_columns, ctrl_ci[:1], ctrl_rr[:1])
    full = to_dev(tuple(torch.cat([x, y]) for x, y in zip(extra[:3], bg_batch[:3])) + (
        {k: torch.cat([extra[3][k], bg_batch[3][k]]) for k in extra[3]},))
    for kind, mdl in models.items():
        G.append({"set": "baseline_ordinary_2048", "i": 0, "variant": "orig", "model": kind, **batch_grad(mdl, full, a.seed)})
    gd = pl.DataFrame(G)
    gd.write_csv(out / "cf_batch_gradients.csv")
    agg = (gd.group_by(["set", "variant", "model"])
           .agg(pl.len().alias("n"), pl.col("total_gnorm").median().alias("gnorm_median"),
                pl.col("total_gnorm").max().alias("gnorm_max"),
                pl.col("nll_gnorm").median().alias("nll_gnorm_median"),
                pl.col("kl_i_gnorm").median().alias("kl_i_gnorm_median"),
                pl.col("total_finite").all().alias("all_finite"))
           .sort(["set", "model", "variant"]))
    S["grad_summary"] = agg.to_dicts()
    S["models"] = info
    (out / "counterfactual_summary.json").write_text(json.dumps(S, indent=1, default=str))
    with pl.Config(tbl_rows=60, tbl_cols=12, tbl_width_chars=200):
        print(agg)
    log("counterfactual done")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--mode", choices=["scan", "qi", "analyze", "counterfactual"], required=True)
    ap.add_argument("--nproc", type=int, default=24)
    ap.add_argument("--max-chunks", type=int, default=0)
    ap.add_argument("--cand-ph", type=float, default=1000.0)
    ap.add_argument("--hot-ph", type=float, default=5000.0)
    ap.add_argument("--raw-lo", type=float, default=20000.0)
    ap.add_argument("--raw-hi", type=float, default=200000.0)
    ap.add_argument("--raw-step", type=float, default=250.0)
    ap.add_argument("--bs", type=int, default=8192)
    ap.add_argument("--n-set", type=int, default=512)
    ap.add_argument("--n-grad", type=int, default=32)
    ap.add_argument("--seed", type=int, default=20261107)
    a = ap.parse_args()
    out = Path(a.out_dir)
    if not str(out.resolve()).startswith(str(BASE / "smoke/test9_nan_diag")):
        sys.exit("out-dir must be under $BASE/smoke/test9_nan_diag")
    out.mkdir(parents=True, exist_ok=True)
    {"scan": do_scan, "qi": do_qi, "analyze": do_analyze, "counterfactual": do_counterfactual}[a.mode](a, out)


if __name__ == "__main__":
    main()
