"""Is a model's profile the reason its faint intensities read low? Stacked spots against the profiles it drew for them.

Two steps around a GPU pass of `scripts/figures/dump_profile_maps.py`:

    select    draw up to `--per-bin` rows from each (d, E^2) bin of the per-row
              file `compare_integrations.py --rows-out` writes, and save their
              ids for `REFL_IDS`
    analyse   for each bin, from the shoebox counts c, the pixel-ring background
              b_ring and the profile p the model drew for the row (`named_profile`):

        flat      S5 = sum over r <= 5 px of (c - b_ring), the model-free intensity
        pf_ring   sum p (c - b_ring) / sum p^2 over the valid pixels: the profile fit
                  with the model's profile and the pixel background, so neither the
                  model's background nor its export enters
        pf_own    the same with the model's own per-pixel background (`bg_<label>`)
        blur_s    pf_ring with p blurred by a Gaussian of s px and renormalised
        shift     pf_ring with p moved onto the bin's observed mean centroid

    Each estimator's mean is divided by mean(S5) and then by the same ratio in
    the brightest E^2 bin of that d shell; a profile that reads faint spots low
    shows a ratio below 1 there, and a counterfactual that removes the cause
    brings it back to 1. The export's `i_rb` (and the laue reference) are
    reported the same way for comparison.

    Shape, on the disc r <= 5 px in the radial frame (u away from the beam
    centre, v across it): the centroid (du, dv) and the widths (su, sv) of the
    stacked excess c - b_ring, each row weighted by its signal, against the same
    moments of the model's profiles stacked with the same weights.

Usage:
    python scripts/poly/stacked_profile_check.py select --rows rows.npz --out ids.npy
    REFL_IDS=ids.npy DATASET=... python scripts/figures/dump_profile_maps.py maps.npz <run>
    python scripts/poly/stacked_profile_check.py analyse --rows rows.npz --maps maps.npz \
        --data-dir <shoebox dir> --label <label in rows.npz> --out check.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

D_EDGES = [3.5, 2.5, 2.1, 1.9, 1.7]
E2_EDGES = [0.25, 1.0, 2.0, 1e9]


def parse_args():
    p = argparse.ArgumentParser(description="stacked spots against the profiles a model drew for them")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("select")
    s.add_argument("--rows", required=True, type=Path)
    s.add_argument("--out", required=True, type=Path)
    s.add_argument("--per-bin", type=int, default=2000)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--d-edges", type=float, nargs="+", default=D_EDGES)
    s.add_argument("--e2-edges", type=float, nargs="+", default=E2_EDGES)
    a = sub.add_parser("analyse")
    a.add_argument("--rows", required=True, type=Path)
    a.add_argument("--maps", required=True, type=Path)
    a.add_argument("--arm", default=None, help="arm prefix in the maps npz; default the only one")
    a.add_argument("--data-dir", required=True, type=Path)
    a.add_argument("--label", required=True, help="the model's estimator name in the rows file")
    a.add_argument("--ref-label", default="laue_integrate")
    a.add_argument("--out", required=True, type=Path)
    a.add_argument("--blur", type=float, nargs="+", default=[0.5, 1.0])
    a.add_argument("--d-edges", type=float, nargs="+", default=D_EDGES)
    a.add_argument("--e2-edges", type=float, nargs="+", default=E2_EDGES)
    return p.parse_args()


def bins(d, e2, d_edges, e2_edges):
    """(d_hi, d_lo, e2_lo, e2_hi, mask) for every bin."""
    for hi, lo in zip(d_edges[:-1], d_edges[1:], strict=True):
        for elo, ehi in zip(e2_edges[:-1], e2_edges[1:], strict=True):
            yield hi, lo, elo, ehi, (d < hi) & (d >= lo) & (e2 >= elo) & (e2 < ehi)


def select(a):
    r = np.load(a.rows)
    rng = np.random.default_rng(a.seed)
    ids = []
    for hi, lo, elo, ehi, k in bins(r["d"], r["e2"], a.d_edges, a.e2_edges):
        idx = np.flatnonzero(k & np.isfinite(r["b_ring"]))
        take = rng.choice(idx, size=min(a.per_bin, idx.size), replace=False)
        print(f"d {hi}-{lo}, E^2 {elo}-{ehi:g}: {idx.size} rows, took {take.size}")
        ids.append(take)
    ids = np.sort(np.concatenate(ids)).astype(np.int64)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.save(a.out, ids)
    print(f"wrote {ids.size} ids to {a.out}")


def frame(meta, rows, side, beam):
    """Pixel offsets from the prediction, detector frame (dx, dy) and radial frame (u, v); (n, side*side)."""
    col = np.arange(side * side) % side
    row = np.arange(side * side) // side
    xc, yc = meta["xyzcal.px.0"][rows], meta["xyzcal.px.1"][rows]
    # pixel centres on the detector, DIALS convention, as make_profile_context.py
    dx = meta["bbox.0"][rows][:, None] + col[None] + 0.5 - xc[:, None]
    dy = meta["bbox.2"][rows][:, None] + row[None] + 0.5 - yc[:, None]
    phi = np.arctan2(yc - beam[1], xc - beam[0])
    cs, sn = np.cos(phi)[:, None], np.sin(phi)[:, None]
    return dx, dy, cs * dx + sn * dy, -sn * dx + cs * dy, phi


def profile_fit(p, e, m):
    pm = np.where(m, p, 0.0)
    return (pm * e).sum(1) / np.maximum((pm * pm).sum(1), 1e-12)


def moments(w, u, v, disc):
    """Centroid and widths of the stacked weights w on the disc, radial frame."""
    ww = np.where(disc, w, 0.0)
    tot = ww.sum()
    mu, mv = (ww * u).sum() / tot, (ww * v).sum() / tot
    su = np.sqrt(max((ww * (u - mu) ** 2).sum() / tot, 0.0))
    sv = np.sqrt(max((ww * (v - mv) ** 2).sum() / tot, 0.0))
    return mu, mv, su, sv


def analyse(a):
    from scipy.ndimage import gaussian_filter, shift

    r = np.load(a.rows)
    z = np.load(a.maps)
    arms = sorted({k[: -len("_named_refl_id")] for k in z.files if k.endswith("_named_refl_id")})
    arm = a.arm or (arms[0] if len(arms) == 1 else None)
    if arm is None:
        raise SystemExit(f"several arms in {a.maps}: {arms}; name one with --arm")
    ids = z[f"{arm}_named_refl_id"].astype(np.int64)
    order = np.argsort(ids)
    ids = ids[order]
    if np.unique(ids).size != ids.size:
        raise SystemExit("a reflection id appears twice in the dump")
    spec = yaml.safe_load((a.data_dir / "dataset.yaml").read_text())
    side = int(spec["geometry"]["w"])
    beam = [float(v) for v in spec["crystal"]["beam_center_px"]]
    meta = np.load(a.data_dir / "metadata.npy", allow_pickle=True).item()
    meta = {k: np.asarray(v) for k, v in meta.items()}
    counts = np.load(a.data_dir / "counts.npy", mmap_mode="r")
    masks = np.load(a.data_dir / "masks.npy", mmap_mode="r")

    p = z[f"{arm}_named_profile"][order].reshape(ids.size, -1).astype(np.float64)
    c = counts[ids].reshape(ids.size, -1).astype(np.float64)
    m = masks[ids].reshape(ids.size, -1).astype(bool)
    dumped = z[f"{arm}_named_counts"][order].reshape(ids.size, -1)
    if not np.allclose(dumped, c):
        raise SystemExit("the dumped counts do not match counts.npy at those ids")
    print(f"{ids.size} rows; profile sum over the box: median {np.median(p.sum(1)):.4f}")

    b = r["b_ring"][ids]
    e = c - b[:, None]
    dx, dy, u, v, phi = frame(meta, ids, side, beam)
    r2 = dx * dx + dy * dy
    disc = m & (r2 <= 25.0)
    S5 = np.where(disc, e, 0.0).sum(1)
    est = {"flat_r5": S5, "pf_ring": profile_fit(p, e, m),
           "pf_own": profile_fit(p, c - r[f"bg_{a.label}"][ids][:, None], m),
           a.label: r[a.label][ids], a.ref_label: r[a.ref_label][ids]}
    pimg = p.reshape(-1, side, side)
    for s in a.blur:
        pb = gaussian_filter(pimg, sigma=(0, s, s), mode="constant").reshape(ids.size, -1)
        pb *= p.sum(1, keepdims=True) / np.maximum(pb.sum(1, keepdims=True), 1e-12)
        est[f"blur_{s:g}"] = profile_fit(pb, e, m)

    d, e2 = r["d"][ids], r["e2"][ids]
    groups = list(bins(d, e2, a.d_edges, a.e2_edges))
    # the shift counterfactual needs each bin's observed-minus-model centroid first
    shape_rows, offsets = [], {}
    for hi, lo, elo, ehi, k in groups:
        w = np.clip(S5[k], 0, None)[:, None]  # rows weighted by their signal, the same weights for both
        obs = moments(e[k] * (w > 0), u[k], v[k], disc[k])
        mod = moments(p[k] * w, u[k], v[k], disc[k])
        offsets[(hi, elo)] = (obs[0] - mod[0], obs[1] - mod[1])
        shape_rows.append({"d_max": hi, "d_min": lo, "e2_min": elo, "e2_max": ehi, "n": int(k.sum()),
                           "obs_du": obs[0], "obs_dv": obs[1], "obs_su": obs[2], "obs_sv": obs[3],
                           "model_du": mod[0], "model_dv": mod[1], "model_su": mod[2], "model_sv": mod[3],
                           "model_mass_r5": float(np.where(disc[k], p[k], 0).sum(1).mean())})
    sh = np.empty_like(p)
    for hi, lo, elo, ehi, k in groups:
        ou, ov = offsets[(hi, elo)]
        for i in np.flatnonzero(k):  # radial-frame offset back to the detector frame, per row
            ddx = ou * np.cos(phi[i]) - ov * np.sin(phi[i])
            ddy = ou * np.sin(phi[i]) + ov * np.cos(phi[i])
            sh[i] = shift(pimg[i], (ddy, ddx), order=1, mode="constant").ravel()
    sh *= p.sum(1, keepdims=True) / np.maximum(sh.sum(1, keepdims=True), 1e-12)
    est["shift"] = profile_fit(sh, e, m)

    rows = []
    for hi, lo, elo, ehi, k in groups:
        top = next(g[4] for g in groups if g[0] == hi and g[2] == a.e2_edges[-2])
        for name, x in est.items():
            ratio = x[k].mean() / S5[k].mean()
            rows.append({"method": arm, "d_max": hi, "d_min": lo, "e2_min": elo, "e2_max": ehi,
                         "n": int(k.sum()), "estimator": name, "mean_i": x[k].mean(),
                         "se_mean_i": x[k].std() / np.sqrt(k.sum()), "ratio_to_flat": ratio,
                         "ratio_norm": ratio / (x[top].mean() / S5[top].mean())})
    out = pd.DataFrame(rows)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.out, index=False)
    shape = pd.DataFrame(shape_rows)
    shape.to_csv(a.out.with_name(a.out.stem + "_shape.csv"), index=False)

    pd.set_option("display.width", 250)
    print("mean(I) / mean(S5), divided by the same in the brightest E^2 bin of the shell")
    print(out.pivot_table(index=["d_max", "d_min", "e2_min"], columns="estimator", values="ratio_norm",
                          sort=False).round(3).to_string())
    print("\nmean(I) / mean(S5)")
    print(out.pivot_table(index=["d_max", "d_min", "e2_min"], columns="estimator", values="ratio_to_flat",
                          sort=False).round(3).to_string())
    print("\nstacked shape on r <= 5 px, radial frame (px): observed excess against the model's profiles")
    print(shape.round(3).to_string(index=False))
    print(f"\nwrote {a.out}")


def main():
    a = parse_args()
    select(a) if a.cmd == "select" else analyse(a)


if __name__ == "__main__":
    main()
