"""Two integrations of one Laue reflection list, against the shoebox pixels: background and intensity by resolution and E^2.

Both MTZs must hold the same rows in the same order (H, K, L checked), as
laue.integrate's `integrated.mtz` and an integrator export cut from its
reflection list do. For every row, from the shoebox counts c (valid pixels only):

    b_ring   the mean of c over the pixels farther than `--bg-radius` px from the
             prediction, after dropping pixels above median + 5 sqrt(median + 1)
             (neighbouring spots); the reference background, per pixel
    S_r      the flat sum of c - b_ring over the pixels within r px of the
             prediction, for r in `--radii`; a model-free intensity

and from each MTZ its `I`, `SIGI` and per-pixel `BG`.

Rows are binned by d and by E^2 = |F_calc|^2 / <|F_calc|^2> in thin shells of
1/d^2, from the `--fmodel-mtz` of a refinement. Neither integrator measured E^2,
so a bin selects neither one's noise; binning on one integrator's own I/sigma
moves its noise into the comparison.

Per bin it writes n, the mean background offset of each MTZ from b_ring per
pixel, the mean of each intensity, and for each intensity its ratio to the
flat sum, mean(I) / mean(S_r), divided by the same ratio in the brightest E^2
bin of that d shell. A linear estimator keeps that normalised ratio at 1 in
every E^2 bin, whatever its overall scale or aperture; a ratio below 1 in the
faint bins is a negative intercept.

Usage:
    python scripts/poly/compare_integrations.py --ref-mtz laue/integrated.mtz \
        --mtz export/preds_epoch_0059.mtz --data-dir <shoebox dir> \
        --fmodel-mtz <refine>/refined_2.mtz --out comparison.csv \
        --ref-label laue_integrate --label <run> [--rows-out rows.npz]

`--rows-out` also writes those per-row values (d, E^2, b_ring, every intensity,
SIGI and BG), which `stacked_profile_check.py select` draws its rows from.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import reciprocalspaceship as rs
import yaml


def parse_args():
    p = argparse.ArgumentParser(description="two integrations of one reflection list against the shoebox pixels")
    p.add_argument("--ref-mtz", required=True, type=Path)
    p.add_argument("--mtz", required=True, type=Path)
    p.add_argument("--data-dir", required=True, type=Path)
    p.add_argument("--fmodel-mtz", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--ref-label", default="laue_integrate")
    p.add_argument("--label", default="model")
    p.add_argument("--dataset", default="dhfr_1117")
    p.add_argument("--bg-radius", type=float, default=8.0)
    p.add_argument("--radii", type=float, nargs="+", default=[3.0, 5.0])
    p.add_argument("--d-edges", type=float, nargs="+", default=[99, 3.5, 2.5, 2.1, 1.9, 1.7])
    p.add_argument("--e2-edges", type=float, nargs="+", default=[0, 0.25, 0.5, 1.0, 2.0, 1e9])
    p.add_argument("--chunk", type=int, default=20000)
    p.add_argument("--rows-out", type=Path, default=None,
                   help="also write the per-row values the bins are cut from (npz), for stacked_profile_check.py")
    return p.parse_args()


def pixel_terms(counts, masks, meta, rows, side, bg_radius, radii):
    """b_ring (n,), and for each radius the flat sum of c - b_ring and its pixel count."""
    c = counts[rows].astype(np.float64)
    m = masks[rows].astype(bool)
    col = np.arange(side * side) % side
    row = np.arange(side * side) // side
    # pixel centres on the detector, DIALS convention (pixel i spans [i, i + 1)), as make_profile_context.py
    dx = meta["bbox.0"][rows][:, None] + col[None] + 0.5 - meta["xyzcal.px.0"][rows][:, None]
    dy = meta["bbox.2"][rows][:, None] + row[None] + 0.5 - meta["xyzcal.px.1"][rows][:, None]
    r2 = dx * dx + dy * dy
    ring = np.where(m & (r2 > bg_radius**2), c, np.nan)
    med = np.nanmedian(ring, axis=1)
    ring = np.where(ring <= (med + 5 * np.sqrt(med + 1))[:, None], ring, np.nan)
    b = np.nanmean(ring, axis=1)
    sums, npix = [], []
    for r in radii:
        disc = m & (r2 <= r * r)
        sums.append(np.where(disc, c - b[:, None], 0).sum(1))
        npix.append(disc.sum(1))
    return b, sums, npix


def e_squared(fmodel_mtz, hkl, d):
    """E^2 of each row from the refinement's F-model, in 20 shells of equal count in 1/d^2."""
    from reciprocalspaceship.utils import hkl_to_asu

    fm = rs.read_mtz(str(fmodel_mtz))
    cols = [c for c in fm.columns if c.upper().startswith("F") and "MODEL" in c.upper().replace("-", "")]
    if not cols:
        raise SystemExit(f"no F-model column in {fmodel_mtz}: {list(fm.columns)}")
    fm = fm[[cols[0]]].dropna().reset_index()
    hk, _ = hkl_to_asu(fm[["H", "K", "L"]].to_numpy(), fm.spacegroup)
    f2 = pd.Series(fm[cols[0]].to_numpy(float) ** 2).groupby([hk[:, 0], hk[:, 1], hk[:, 2]]).mean()
    ho, _ = hkl_to_asu(hkl, fm.spacegroup)
    fc2 = f2.reindex(pd.MultiIndex.from_arrays([ho[:, 0], ho[:, 1], ho[:, 2]])).to_numpy()
    s = 1.0 / d**2
    shells = pd.qcut(s, 20, labels=False, duplicates="drop")
    mean = pd.Series(fc2).groupby(shells).transform("mean").to_numpy()
    return fc2 / mean


def main():
    a = parse_args()
    ref = rs.read_mtz(str(a.ref_mtz)).reset_index()
    mod = rs.read_mtz(str(a.mtz)).reset_index()
    if len(ref) != len(mod) or not all(np.array_equal(ref[c].to_numpy(), mod[c].to_numpy()) for c in "HKL"):
        raise SystemExit("the two MTZs do not hold the same rows in the same order")
    spec = yaml.safe_load((a.data_dir / "dataset.yaml").read_text())
    side = int(spec["geometry"]["w"])
    meta = np.load(a.data_dir / "metadata.npy", allow_pickle=True).item()
    meta = {k: np.asarray(v) for k, v in meta.items()}
    n = len(ref)
    if len(meta["refl_ids"]) != n or not np.array_equal(meta["H"], ref["H"].to_numpy()):
        raise SystemExit("the shoebox rows do not match the MTZ rows")
    counts = np.load(a.data_dir / "counts.npy", mmap_mode="r")
    masks = np.load(a.data_dir / "masks.npy", mmap_mode="r")

    b = np.empty(n)
    S = [np.empty(n) for _ in a.radii]
    for i in range(0, n, a.chunk):
        rows = np.arange(i, min(i + a.chunk, n))
        bb, ss, _ = pixel_terms(counts, masks, meta, rows, side, a.bg_radius, a.radii)
        b[rows] = bb
        for t, s in enumerate(ss):
            S[t][rows] = s

    d = meta["d"].astype(np.float64)
    e2 = e_squared(a.fmodel_mtz, ref[["H", "K", "L"]].to_numpy(), d)
    est = {a.ref_label: ref["I"].to_numpy(float), a.label: mod["I"].to_numpy(float)}
    est.update({f"flat_r{r:g}": s for r, s in zip(a.radii, S, strict=True)})
    sig = {a.ref_label: ref["SIGI"].to_numpy(float), a.label: mod["SIGI"].to_numpy(float)}
    bgs = {a.ref_label: ref["BG"].to_numpy(float), a.label: mod["BG"].to_numpy(float)}
    flat = f"flat_r{a.radii[-1]:g}"
    if a.rows_out is not None:
        a.rows_out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(a.rows_out, refl_id=np.arange(n), d=d, e2=e2, b_ring=b,
                 **{k: v for k, v in est.items()},
                 **{f"sigi_{k}": v for k, v in sig.items()}, **{f"bg_{k}": v for k, v in bgs.items()})
        print(f"wrote {a.rows_out}")

    rows_out = []
    de, ee = a.d_edges, a.e2_edges
    for hi, lo in zip(de[:-1], de[1:], strict=True):
        ind = (d < hi) & (d >= lo) & np.isfinite(e2) & np.isfinite(b)
        top = ind & (e2 >= ee[-2])
        top_ratio = {k: v[top].mean() / est[flat][top].mean() for k, v in est.items()}
        for elo, ehi in zip(ee[:-1], ee[1:], strict=True):
            k_ = ind & (e2 >= elo) & (e2 < ehi)
            nk = int(k_.sum())
            if nk == 0:
                continue
            base = {"method": a.label, "dataset": a.dataset, "d_max": hi, "d_min": lo,
                    "e2_min": elo, "e2_max": ehi, "n": nk, "b_ring": b[k_].mean()}
            for name, v in est.items():
                ratio = v[k_].mean() / est[flat][k_].mean()
                row = dict(base, estimator=name, mean_i=v[k_].mean(),
                           se_mean_i=v[k_].std() / np.sqrt(nk),
                           ratio_to_flat=ratio, ratio_norm=ratio / top_ratio[name])
                if name in sig:
                    row["median_sigi"] = float(np.median(sig[name][k_]))
                    row["bg_minus_ring"] = (bgs[name][k_] - b[k_]).mean()
                rows_out.append(row)
            dmod = est[a.label][k_] - est[a.ref_label][k_]
            rows_out.append(dict(base, estimator="difference", mean_i=dmod.mean(),
                                 se_mean_i=dmod.std() / np.sqrt(nk),
                                 sd_diff_over_ref_sigi=dmod.std() / np.median(sig[a.ref_label][k_]),
                                 cc=np.corrcoef(est[a.label][k_], est[a.ref_label][k_])[0, 1]))
    out = pd.DataFrame(rows_out)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.out, index=False)

    pd.set_option("display.width", 250)
    piv = out[out.estimator != "difference"].pivot_table(
        index=["d_max", "d_min", "e2_min"], columns="estimator", values="ratio_norm", sort=False)
    print("mean(I) / mean(flat sum), divided by the same in the brightest E^2 bin of the shell")
    print(piv.round(3).to_string())
    bgp = out[out.estimator.isin([a.ref_label, a.label])].pivot_table(
        index=["d_max", "d_min", "e2_min"], columns="estimator", values="bg_minus_ring", sort=False)
    print("\nmean BG - b_ring, counts per pixel  (b_ring mean "
          f"{np.nanmean(b):.3f})")
    print(bgp.round(4).to_string())
    dif = out[out.estimator == "difference"].set_index(["d_max", "d_min", "e2_min"])
    print("\nI_model - I_ref: mean, its standard error, sd / median SIGI_ref, CC")
    print(dif[["n", "mean_i", "se_mean_i", "sd_diff_over_ref_sigi", "cc"]].round(3).to_string())
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
