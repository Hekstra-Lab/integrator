#!/usr/bin/env python
"""PHASE B add-on -- strongly NEGATIVE valid pixels. READ-ONLY.

Found while checking the counterfactual: the shoeboxes around the stuck pixel
(panel 13, x 160, y 135) also hold valid pixels near -2000 photons, which
dominate the photon Normal NLL (sigma = sqrt(max(y, 1)) = 1 for y < 1).

Full scan of all chunks (numpy, multiprocess):
  - every VALID pixel with counts_ph < --neg-ph, with detector coords
    (panel, bbox.0 + ix, bbox.2 + iy), image_id, value
  - per-row min valid pixel (photons) -> npy (global row order)
  - histogram of negative valid pixel values
Writes only under --out-dir.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from hot_pixel_audit import BASE, HC, W, chunk_dirs, log  # noqa: E402


def _one(args):
    import numpy as np

    ci, path, neg_ph = args
    path = Path(path)
    counts = np.load(path / "counts.npy", mmap_mode="r")
    mask = np.load(path / "mask.npy", mmap_mode="r")
    with np.load(path / "metadata.npz") as m:
        pn, x0, y0, img, wl = m["panel"], m["bbox.0"], m["bbox.2"], m["image_id"], m["wavelength"]
    gain = (HC / wl).astype(np.float32)
    n = counts.shape[0]
    rmin = np.empty(n, np.float32)
    edges = np.array([-1e9, -1e4, -5000, -2000, -1000, -500, -200, -100, -50, -20, -10, -5, -2, -1, 0])
    hist = np.zeros(len(edges) - 1, np.int64)
    recs = []
    for s in range(0, n, 5000):
        c = np.asarray(counts[s:s + 5000], np.float32) / gain[s:s + 5000, None]
        mk = np.asarray(mask[s:s + 5000], bool)
        cv = np.where(mk, c, np.inf)
        rmin[s:s + 5000] = cv.min(1)
        v = c[mk]
        hist += np.histogram(v[v < 0], edges)[0]
        rr, pp = np.nonzero(mk & (c < neg_ph))
        for r, p in zip(rr, pp):
            g = s + int(r)
            recs.append((ci, g, int(p), int(pn[g]), int(x0[g] + p % W), int(y0[g] + p // W),
                         int(img[g]), float(c[r, p])))
    return ci, rmin, hist, recs


def main():
    import multiprocessing as mp

    import numpy as np
    import polars as pl

    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--neg-ph", type=float, default=-100.0)
    ap.add_argument("--nproc", type=int, default=30)
    a = ap.parse_args()
    out = Path(a.out_dir)
    if not str(out.resolve()).startswith(str(BASE / "smoke/test9_nan_diag")):
        sys.exit("out-dir must be under $BASE/smoke/test9_nan_diag")
    dirs = chunk_dirs()
    rmins = [None] * len(dirs)
    hist = None
    recs = []
    with mp.get_context("spawn").Pool(a.nproc) as pool:
        for k, (ci, rmin, h, r) in enumerate(pool.imap_unordered(
                _one, [(i, str(p), a.neg_ph) for i, p in enumerate(dirs)], chunksize=2)):
            rmins[ci] = rmin
            hist = h if hist is None else hist + h
            recs.extend(r)
            if k % 500 == 0:
                log(f"  {k + 1}/{len(dirs)}")
    rmin = np.concatenate(rmins)
    np.save(out / "neg_row_min_ph.npy", rmin)
    df = pl.DataFrame(recs, schema=["chunk_idx", "row", "pix", "panel", "det_x", "det_y", "image_id", "ph"],
                      orient="row")
    df.write_parquet(out / "neg_pixels.parquet")
    ev = df.unique(subset=["image_id", "panel", "det_x", "det_y"])
    rec = (ev.group_by(["panel", "det_x", "det_y"])
           .agg(pl.len().alias("n_images"), pl.col("ph").median().alias("ph_median"),
                pl.col("ph").min().alias("ph_min"))
           .sort("n_images", descending=True))
    rec.write_csv(out / "neg_recurrence_by_detector_pixel.csv")
    n_img = rec["n_images"].to_numpy()
    S = {"neg_ph_threshold": a.neg_ph, "n_rows": int(len(rmin)),
         "n_rows_with_valid_px_below": {str(t): int((rmin < t).sum()) for t in (-10, -100, -500, -1000)},
         "n_neg_pixel_entries": df.height, "n_neg_pixel_events": ev.height,
         "n_distinct_detector_pixels": rec.height,
         "n_pixels_in_10plus_images": int((n_img >= 10).sum()),
         "n_pixels_in_100plus_images": int((n_img >= 100).sum()),
         "frac_events_at_pixels_10plus_images": float(n_img[n_img >= 10].sum() / max(1, n_img.sum())),
         "hist_edges_ph": [-1e9, -1e4, -5000, -2000, -1000, -500, -200, -100, -50, -20, -10, -5, -2, -1, 0],
         "hist_negative_valid_pixels": hist.tolist(),
         "top30": rec.head(30).to_dicts()}
    (out / "neg_scan_summary.json").write_text(json.dumps(S, indent=1, default=str))
    print(json.dumps({k: v for k, v in S.items() if k != "top30"}, indent=1))
    for r in S["top30"]:
        print("  ", r)


if __name__ == "__main__":
    main()
