"""Fraction of each reflection's true photons inside a square window, per window size.

The true spot of reflection r on a shot is the set of pixels whose datsimx map
names r (`truth_table.load_shot`), with their noiseless Bragg photons B_p, and
I_r = sum_p B_p. For a window of n x n pixels placed as the shoeboxes place it
(centred on floor(xyzcal.px) of the reflection table) the script reports

    capture_pre_n  = sum_{p in window} B_p / I_r
    capture_post_n = sum_{p in window} (K * B^(r))_p / I_r

where K is nanoBragg's PSF kernel as `add_noise` applies it, measured by the
`kernel` subcommand from a single bright pixel. K keeps 0.854 of a pixel's
photons within its 5-px radius and spreads the rest over the whole detector
(docs/sim_truth_protocol.md section 9), so capture_post_n <= sum(K) for every n;
that remainder is lost to every window alike and is reported separately.
The window is not slid inward at the panel edge here; reflections whose window
would leave the panel are dropped and counted.

Two stages, because nanoBragg and the DIALS reflection reader live in
different environments:

    kernel   simtbx env:     the point-source response of add_noise -> kernel.npy
    measure  integrator env: one row per (shot, hkl) of the reflection table ->
             long CSV (method, dataset, shot, h, k, l, i_true, capture_pre_<n>,
             capture_post_<n>), and a summary by i_true bin on stdout

    python window_capture.py kernel  --geom noisy/geom_run1.expt --out kernel.npy
    python window_capture.py measure TRUTH_DIR --refl R.refl --expt R.expt \\
        --kernel kernel.npy --method NAME --dataset NAME --out capture.csv

With --shoebox-metadata (a shoebox set's metadata.npy) in place of --refl/--expt, it
measures inside each shoebox's own bbox: capture_box, the reflection's true photons
inside it over I_r, and foreign_box, other reflections' true photons inside it over I_r;
with --masks also both on the pixels the mask leaves valid.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

EDGES = [0, 1, 3, 10, 30, 100, 300, 1000, 3000, 1e9]


def kernel(a):
    """add_noise on a single bright pixel, every noise term but Poisson off."""
    from dxtbx.model.experiment_list import ExperimentListFactory
    from scitbx.array_family import flex
    from simtbx.nanoBragg import nanoBragg

    el = ExperimentListFactory.from_json_file(a.geom, check_format=False)
    det, beam = el[0].detector, el[0].beam
    n_fast, n_slow = det[0].get_image_size()
    img = np.zeros((n_slow, n_fast))
    s0, f0, total = n_slow // 2, n_fast // 2, 1e10
    img[s0, f0] = total
    S = nanoBragg(detector=det, beam=beam)
    S.adc_offset_adu = 0
    S.detector_psf_kernel_radius_pixels = a.radius
    S.detector_calibration_noise_pct = 0
    S.detector_psf_fwhm_mm = a.psf_mm
    S.quantum_gain = 1
    S.readout_noise_adu = 0
    S.seed = 1
    S.raw_pixels = flex.double(img.ravel())
    S.add_noise()
    out = S.raw_pixels.as_numpy_array().reshape(img.shape) / total
    S.free_all()
    r = a.radius
    k = out[s0 - r:s0 + r + 1, f0 - r:f0 + r + 1].copy()
    np.save(a.out, k)
    print(f"kernel {k.shape}, sum {k.sum():.4f} (local), image total {out.sum():.4f}, "
          f"centre {k[r, r]:.4f}; wrote {a.out}")


def measure_shoeboxes(a):
    """Capture and foreign photons inside each shoebox's own bbox, from its metadata.npy.

    Per shoebox (image_num = shot, H, K, L, bbox.0-3 = x0, x1, y0, y1, ends exclusive):

        capture_box = sum_{p in bbox, p owned by the reflection} B_p / I_r
        foreign_box = sum_{p in bbox, p owned by another reflection} B_p / I_r

    pre-PSF, the window exactly as the shoeboxes cut it (slid inward at panel edges).
    """
    import pandas as pd
    from scipy.spatial import cKDTree

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from truth_table import hkl_key, load_shot

    m = np.load(a.shoebox_metadata, allow_pickle=True).item()
    masks = np.load(a.masks, mmap_mode="r") if a.masks else None
    shot = np.rint(m["image_num"]).astype(np.int64)
    hkl = np.rint(np.stack([m["H"], m["K"], m["L"]], 1)).astype(np.int64)
    bb = np.rint(np.stack([m[f"bbox.{i}"] for i in range(4)], 1)).astype(np.int64)
    shots_file = os.path.join(a.truth_dir, f"shots_{a.run}_rank0.h5")
    rows, n_absent = [], 0
    for sh in np.unique(shot)[:: a.stride]:
        B, key, _, _ = load_shot(shots_file, f"shot_{a.run}_{sh:05d}")
        foot = key >= 0
        keys, inv = np.unique(key[foot], return_inverse=True)
        totals = np.bincount(inv, weights=B[foot])
        rows_here = np.where(shot == sh)[0]
        listed = np.unique(hkl_key(hkl[rows_here, 0], hkl[rows_here, 1], hkl[rows_here, 2]))
        if a.full_list_mask:
            # every true reflection of the shot as a mask owner: the shoeboxes at their predicted
            # centroids, every other reflection at its B-weighted true centroid (pixel centres at +0.5)
            ys, xs = np.nonzero(foot)
            wsum = np.bincount(inv, weights=B[foot])
            cx_t = np.bincount(inv, weights=B[foot] * (xs + 0.5)) / np.where(wsum > 0, wsum, 1)
            cy_t = np.bincount(inv, weights=B[foot] * (ys + 0.5)) / np.where(wsum > 0, wsum, 1)
            other = ~np.isin(keys, listed) & (totals >= a.neighbour_min_photons) & (totals > 0)
            cen = np.concatenate([np.column_stack([m["xyzcal.px.0"][rows_here], m["xyzcal.px.1"][rows_here]]),
                                  np.column_stack([cx_t[other], cy_t[other]])])
            owner_row = np.concatenate([rows_here, np.full(other.sum(), -1)])
            tree = cKDTree(cen)
        for j in rows_here:
            k = hkl_key(*hkl[j])
            x0, x1, y0, y1 = bb[j]
            Bw, kw = B[y0:y1, x0:x1], key[y0:y1, x0:x1]
            pos = np.searchsorted(keys, k)
            i_true = totals[pos] if pos < len(keys) and keys[pos] == k else 0.0
            if i_true <= 0:
                n_absent += 1
                continue
            own = kw == k
            foreign = (kw >= 0) & ~own
            row = dict(method=a.method, dataset=a.dataset, refl_id=int(m["refl_ids"][j]), shot=int(sh),
                       h=hkl[j, 0], k=hkl[j, 1], l=hkl[j, 2], i_true=i_true,
                       capture_box=Bw[own].sum() / i_true, foreign_box=Bw[foreign].sum() / i_true)
            if masks is not None:
                valid = np.asarray(masks[j]).reshape(Bw.shape).astype(bool) if Bw.size == masks.shape[1] else None
                if valid is not None:
                    is_listed = np.isin(kw, listed)
                    row.update(capture_valid=Bw[own & valid].sum() / i_true,
                               foreign_valid=Bw[foreign & valid].sum() / i_true,
                               foreign_valid_listed=Bw[foreign & valid & is_listed].sum() / i_true,
                               foreign_valid_unlisted=Bw[foreign & valid & ~is_listed].sum() / i_true,
                               frac_masked=1.0 - valid.mean())
            if a.full_list_mask:
                # nearest centroid over the full list; a centre q can win a pixel p only if
                # |c_q - c_own| < 2 |p - c_own| <= 1.42 n for a centred box, so query 1.5 n
                c_own = np.array([m["xyzcal.px.0"][j], m["xyzcal.px.1"][j]])
                near = tree.query_ball_point(c_own, r=1.5 * max(x1 - x0, y1 - y0))
                near = [q for q in near if owner_row[q] != j]
                gy, gx = np.mgrid[y0:y1, x0:x1]
                px, py = gx + 0.5, gy + 0.5
                d_own = (px - c_own[0]) ** 2 + (py - c_own[1]) ** 2
                d_min = np.full(Bw.shape, np.inf)
                for q in near:
                    d_min = np.minimum(d_min, (px - cen[q, 0]) ** 2 + (py - cen[q, 1]) ** 2)
                keep = d_own <= d_min
                if masks is not None and valid is not None:
                    keep &= valid
                is_listed = np.isin(kw, listed)
                row.update(d=float(m["d"][j]), n_owners_near=len(near),
                           capture_full=Bw[own & keep].sum() / i_true,
                           foreign_full=Bw[foreign & keep].sum() / i_true,
                           foreign_full_unlisted=Bw[foreign & keep & ~is_listed].sum() / i_true,
                           frac_masked_full=1.0 - keep.mean())
            rows.append(row)
        print(f"shot {sh}: {len(rows):,} rows so far", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(a.out, mode="a", header=not os.path.exists(a.out), index=False)
    print(f"{len(df):,} shoeboxes; {n_absent:,} with no true photons; appended to {a.out}")
    df["bin"] = pd.cut(df.i_true, EDGES, right=False)
    with pd.option_context("display.width", 250):
        cols = [c for c in ("capture_box", "foreign_box", "capture_valid", "foreign_valid",
                            "foreign_valid_listed", "foreign_valid_unlisted", "capture_full", "foreign_full",
                            "foreign_full_unlisted", "frac_masked_full") if c in df]
        print(df.groupby("bin", observed=True)[cols].median().round(4).to_string())
        print("mean, rows with i_true >= 30:")
        print(df.loc[df.i_true >= 30, cols].mean().round(4).to_string())
        print(df.groupby("bin", observed=True)[["capture_box", "foreign_box"]].describe(
            percentiles=[0.05, 0.5, 0.95]).round(4).to_string())


def measure(a):
    os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
    if a.shoebox_metadata:
        return measure_shoeboxes(a)
    if a.refl is None or a.expt is None:
        raise SystemExit("measure needs --refl and --expt, or --shoebox-metadata")
    import pandas as pd
    from dials.array_family import flex
    from dxtbx.model.experiment_list import ExperimentListFactory
    from scipy.signal import fftconvolve

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from truth_table import hkl_key, load_shot

    sizes = sorted(a.sizes)
    K = np.load(a.kernel) if a.kernel else None
    kr = K.shape[0] // 2 if K is not None else 0
    el = ExperimentListFactory.from_json_file(a.expt, check_format=False)
    frame = np.array([e.imageset.indices()[0] for e in el])
    refl = flex.reflection_table.from_file(a.refl)
    ids = refl["id"].as_numpy_array()
    hkl = np.asarray(refl["miller_index"], dtype=np.int64).reshape(-1, 3)
    xy = refl["xyzcal.px"].as_numpy_array()[:, :2]
    shots_file = os.path.join(a.truth_dir, f"shots_{a.run}_rank0.h5")

    rows, n_edge, n_absent = [], 0, 0
    eids = np.unique(ids)[:: a.stride]
    hmax = sizes[-1] // 2
    for eid in eids:
        shot = int(frame[eid]) + 1
        B, key, _, _ = load_shot(shots_file, f"shot_{a.run}_{shot:05d}")
        n_slow, n_fast = B.shape
        for j in np.where(ids == eid)[0]:
            own = key == hkl_key(*hkl[j])
            i_true = B[own].sum()
            if i_true <= 0:
                n_absent += 1
                continue
            x, y = int(np.floor(xy[j, 0])), int(np.floor(xy[j, 1]))
            if x - hmax < 0 or y - hmax < 0 or x + hmax >= n_fast or y + hmax >= n_slow:
                n_edge += 1
                continue
            # pixels farther than the kernel radius from every window cannot reach one
            pad = hmax + kr
            y0, y1, x0, x1 = max(y - pad, 0), min(y + pad + 1, n_slow), max(x - pad, 0), min(x + pad + 1, n_fast)
            crop = np.where(own[y0:y1, x0:x1], B[y0:y1, x0:x1], 0.0)
            post = fftconvolve(crop, K, mode="same") if K is not None else None
            cy, cx = y - y0, x - x0
            row = dict(method=a.method, dataset=a.dataset, shot=shot, h=hkl[j, 0], k=hkl[j, 1], l=hkl[j, 2],
                       i_true=i_true)
            for n in sizes:
                h = n // 2
                win = np.s_[cy - h:cy + h + 1, cx - h:cx + h + 1]
                row[f"capture_pre_{n}"] = crop[win].sum() / i_true
                if post is not None:
                    row[f"capture_post_{n}"] = post[win].sum() / i_true
            rows.append(row)
        print(f"shot {shot}: {len(rows):,} rows so far", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(a.out, mode="a", header=not os.path.exists(a.out), index=False)
    print(f"{len(df):,} reflections on {len(eids)} shots; dropped {n_edge:,} whose {sizes[-1]} px window "
          f"leaves the panel and {n_absent:,} with no true photons; appended to {a.out}")
    if K is not None:
        print(f"PSF kernel keeps {K.sum():.4f} locally; capture_post is bounded by that")
    df["bin"] = pd.cut(df.i_true, EDGES, right=False)
    cols = [f"capture_{s}_{n}" for s in (("pre", "post") if K is not None else ("pre",)) for n in sizes]
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print("median by i_true bin:")
        print(df.groupby("bin", observed=True)[cols].median().round(4).assign(
            n=df.groupby("bin", observed=True).size()).to_string())
        print("5th percentile by i_true bin:")
        print(df.groupby("bin", observed=True)[cols].quantile(0.05).round(4).to_string())


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    k = sub.add_parser("kernel")
    k.add_argument("--geom", required=True)
    k.add_argument("--psf-mm", type=float, default=0.0847)
    k.add_argument("--radius", type=int, default=5)
    k.add_argument("--out", required=True)
    m = sub.add_parser("measure")
    m.add_argument("truth_dir")
    m.add_argument("--refl", default=None)
    m.add_argument("--expt", default=None, help="experiment list of --refl; maps its id to the image-file frame")
    m.add_argument("--shoebox-metadata", default=None,
                   help="a shoebox set's metadata.npy in place of --refl/--expt: capture and foreign photons "
                        "inside each shoebox's own bbox (capture_box, foreign_box), pre-PSF")
    m.add_argument("--masks", default=None,
                   help="with --shoebox-metadata: the set's masks.npy, adding the same on the valid pixels "
                        "(capture_valid, foreign_valid), foreign_valid split by whether the owner is itself "
                        "a shoebox on that image (listed) or not, and frac_masked")
    m.add_argument("--full-list-mask", action="store_true",
                   help="with --shoebox-metadata: also mask each box by nearest centroid over EVERY true "
                        "reflection of the shot (shoeboxes at their predicted centroid, the rest at the true "
                        "centroid), the mask a full prediction would give; adds d, capture_full, foreign_full, "
                        "foreign_full_unlisted, frac_masked_full (default off)")
    m.add_argument("--neighbour-min-photons", type=float, default=0.0,
                   help="with --full-list-mask: only reflections with at least this many true photons own "
                        "pixels besides the shoeboxes (default 0, all)")
    m.add_argument("--kernel", default=None, help="kernel.npy from the kernel subcommand (default: pre-PSF only)")
    m.add_argument("--sizes", type=int, nargs="+", default=[15, 21, 25, 31, 41])
    m.add_argument("--run", type=int, default=1)
    m.add_argument("--stride", type=int, default=1, help="every stride-th experiment (default all)")
    m.add_argument("--method", required=True)
    m.add_argument("--dataset", required=True)
    m.add_argument("--out", required=True)
    a = ap.parse_args()
    kernel(a) if a.cmd == "kernel" else measure(a)


if __name__ == "__main__":
    main()
