"""Measure every strong spot once and list each reflection's nearest strong spots on its image.

The neighbour-pooled profile surrogates (`streak_pose_*_context` in
`integrator.model.distributions.streak_pose_context`) read this file: the
pooled information is what laue.integrate takes from the k nearest strong
spots of a reflection, made available to a learned model.

Strong spots are the reflections with an observed centroid (`xyzobs.px.value`
non-zero), which is the spot-finding set laue.integrate pools from. For each,
from the background-subtracted counts e = c - b of its shoebox (b the median
of the valid pixels farther than `--bg-radius` px from the prediction):

    S              sum of e over the valid pixels within `--radius` px of the prediction
    snr            S / sqrt(sum of c over the same pixels)
    du, dv         the centroid of e on that disc minus the prediction, in the frame of the
                   radial direction (u away from the beam centre, v across it), px
    suu, svv, suv  the second central moments of max(e, 0) on that disc, same frame, px^2
    patch          max(e, 0) on the central 9 x 9 pixels, divided by its sum (detector frame)

The centroid uses e unclipped (a clipped centroid is pulled toward the box
centre); the moments use max(e, 0) so they stay positive.

For every reflection, `nbr` holds the rows (into the strong arrays) of its
`--k` nearest strong spots on the same image by predicted detector position,
itself excluded, padded with -1.

Usage:
    python scripts/poly/make_profile_context.py --data-dir <shoebox dir> [--k 16]

Writes `<data-dir>/profile_context_k<k>.npz` unless `--out` is given.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial import cKDTree


def parse_args():
    p = argparse.ArgumentParser(description="strong-spot moments and k nearest strong neighbours per reflection")
    p.add_argument("--data-dir", required=True, type=Path)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--k", type=int, default=16)
    p.add_argument("--radius", type=float, default=5.0, help="disc for S, centroid and moments, px")
    p.add_argument("--bg-radius", type=float, default=8.0, help="background from pixels beyond this, px")
    p.add_argument("--chunk", type=int, default=20000)
    return p.parse_args()


def measure(counts, masks, meta, rows, side, beam, radius, bg_radius):
    """S, snr, du, dv, suu, svv, suv (each (n,)) and 9 x 9 patches (n, 81) for the given rows."""
    c = counts[rows].astype(np.float64)
    m = masks[rows].astype(bool)
    xc, yc = meta["xyzcal.px.0"][rows], meta["xyzcal.px.1"][rows]
    col = np.arange(side * side) % side
    row = np.arange(side * side) // side
    # pixel centres on the detector, DIALS convention (pixel i spans [i, i + 1))
    dx = meta["bbox.0"][rows][:, None] + col[None] + 0.5 - xc[:, None]
    dy = meta["bbox.2"][rows][:, None] + row[None] + 0.5 - yc[:, None]
    r2 = dx * dx + dy * dy
    bgm = m & (r2 > bg_radius**2)
    cb = np.where(bgm, c, np.nan)
    b = np.nanmedian(cb, axis=1)
    b = np.where(np.isfinite(b), b, 0.0)
    e = c - b[:, None]
    disc = m & (r2 <= radius**2)
    S = np.where(disc, e, 0).sum(1)
    tot = np.where(disc, c, 0).sum(1)
    snr = S / np.sqrt(np.maximum(tot, 1.0))
    phi = np.arctan2(yc - beam[1], xc - beam[0])
    cs, sn = np.cos(phi)[:, None], np.sin(phi)[:, None]
    u = cs * dx + sn * dy
    v = -sn * dx + cs * dy
    w = np.where(disc, e, 0)
    ws = np.where(np.abs(S) > 1e-9, S, np.nan)
    du = (w * u).sum(1) / ws
    dv = (w * v).sum(1) / ws
    wp = np.where(disc, np.maximum(e, 0), 0)
    wps = np.maximum(wp.sum(1), 1e-9)
    mu = (wp * u).sum(1) / wps
    mv = (wp * v).sum(1) / wps
    uu, vv = u - mu[:, None], v - mv[:, None]
    suu = (wp * uu * uu).sum(1) / wps
    svv = (wp * vv * vv).sum(1) / wps
    suv = (wp * uu * vv).sum(1) / wps
    h = side // 2
    sel = (np.abs(col - h) <= 4) & (np.abs(row - h) <= 4)
    patch = np.where(m, np.maximum(e, 0), 0)[:, sel]
    patch = patch / np.maximum(patch.sum(1, keepdims=True), 1e-9)
    return S, snr, np.nan_to_num(du), np.nan_to_num(dv), suu, svv, suv, patch


def main():
    a = parse_args()
    spec = yaml.safe_load((a.data_dir / "dataset.yaml").read_text())
    side = int(spec["geometry"]["w"])
    beam = [float(v) for v in spec["crystal"]["beam_center_px"]]
    meta = np.load(a.data_dir / "metadata.npy", allow_pickle=True).item()
    meta = {k: np.asarray(v) for k, v in meta.items()}
    n = len(meta["refl_ids"])
    if not np.array_equal(meta["refl_ids"].astype(np.int64), np.arange(n)):
        raise SystemExit("refl_ids is not the row index; the context file is keyed by row")
    counts = np.load(a.data_dir / "counts.npy", mmap_mode="r")
    masks = np.load(a.data_dir / "masks.npy", mmap_mode="r")

    strong = np.flatnonzero((meta["xyzobs.px.value.0"] != 0) | (meta["xyzobs.px.value.1"] != 0))
    print(f"{n} reflections, {len(strong)} strong (non-zero xyzobs.px)")
    out = {k: [] for k in ("S", "snr", "du", "dv", "suu", "svv", "suv", "patch")}
    for i in range(0, len(strong), a.chunk):
        vals = measure(counts, masks, meta, strong[i : i + a.chunk], side, beam, a.radius, a.bg_radius)
        for k, v in zip(out, vals, strict=True):
            out[k].append(v)
    out = {k: np.concatenate(v).astype(np.float32) for k, v in out.items()}

    img = meta["image_num"].astype(np.int64)
    xy = np.stack([meta["xyzcal.px.0"], meta["xyzcal.px.1"]], 1).astype(np.float64)
    nbr = np.full((n, a.k), -1, dtype=np.int32)
    simg = img[strong]
    for im in np.unique(img):
        tgt = np.flatnonzero(img == im)
        pool = np.flatnonzero(simg == im)  # positions in the strong arrays
        if len(pool) == 0:
            continue
        kq = min(a.k + 1, len(pool))
        _, j = cKDTree(xy[strong[pool]]).query(xy[tgt], k=kq)
        j = pool[j.reshape(len(tgt), kq)]
        self_hit = strong[j] == tgt[:, None]
        for t in range(len(tgt)):  # drop the reflection itself, keep the nearest k of the rest
            keep = j[t][~self_hit[t]][: a.k]
            nbr[tgt[t], : len(keep)] = keep
    filled = (nbr >= 0).sum(1)
    print(f"neighbours per reflection: median {np.median(filled):.0f}, min {filled.min()}, "
          f"reflections with fewer than {a.k}: {(filled < a.k).sum()}")
    d = np.sqrt(((xy[strong[np.maximum(nbr, 0)]] - xy[:, None]) ** 2).sum(-1))
    d = np.where(nbr >= 0, d, np.nan)
    print(f"distance to the k-th neighbour, px: median {np.nanmedian(d[:, -1]):.0f}, "
          f"to the nearest: median {np.nanmedian(d[:, 0]):.0f}")
    for name, lo, hi in (("d > 3.5", 3.5, 99), ("2.0-2.2", 2.0, 2.2), ("1.70-1.85", 1.70, 1.85)):
        s = (meta["d"][strong] > lo) & (meta["d"][strong] <= hi)
        print(f"strong {name} A: n {s.sum()}, median du {np.median(out['du'][s]):+.3f} px, "
              f"median sqrt(suu) {np.median(np.sqrt(out['suu'][s])):.2f}, sqrt(svv) {np.median(np.sqrt(out['svv'][s])):.2f}")

    path = a.out or a.data_dir / f"profile_context_k{a.k}.npz"
    np.savez(
        path,
        strong_rows=strong.astype(np.int64),
        strong_image=simg.astype(np.int64),
        strong_xy=xy[strong].astype(np.float32),
        strong_wavelength=meta["wavelength"][strong].astype(np.float32),
        nbr=nbr,
        beam_center=np.asarray(beam, dtype=np.float32),
        radius=np.float32(a.radius),
        **out,
    )
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
