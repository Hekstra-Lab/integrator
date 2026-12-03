"""CChalf and CCanom of a merged rb export, from its per-observation table, as careless.stats computes them.

A merging model's merged rb export (`pred.py --write-merged-rb-obs`) writes each
observation's y = J / s and its variance v (statistical plus the eta term) beside the
merged value. This splits the IMAGES at random into two halves, merges each half by
the same generalised least squares as the export, x_h = sum y/v / sum 1/v (or, with
--student-t-dof, the export's Student-t merge refitted on each half), and
correlates the halves the way `careless.stats` does for careless's `<base>_xval_0.mtz`:

    CChalf   corr(I_1, I_2) over Friedel-separate reflections seen in both halves
    CCanom   corr(I_1(+) - I_1(-), I_2(+) - I_2(-)) over acentric pairs with both mates
             in both halves

in --bins resolution bins of equal reflection count (`rs.utils.bin_by_percentile` on d,
high resolution last), Pearson and Spearman, for --repeats random splits (`group` =
repeat). As in careless's half-dataset merge, the halves share everything but the
merged values: here the profile, background and scale of the one trained model, there
careless's scale model. Observations with d < --dmin are left out, so the bins match a
careless run merged to that limit.

Output rows have the columns of `collect_downstream.py`'s downstream_careless_stats.csv
(method, dataset, epoch, tool, correlation, statistic, bin, shell, group, value, seed),
so `fig_careless_stats.py` draws them beside careless's own.

    python scripts/poly/rb_half_dataset_stats.py --obs merged_rb.obs.csv \\
        --crystal crystal.yaml --method svaemerge_pol_d2_rb --dataset mos005_pc_m0_default \\
        --epoch 59 --dmin 1.78 --out rb_careless_stats.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import gemmi
import numpy as np
import polars as pl
import reciprocalspaceship as rs
import yaml


def half_merge(y: np.ndarray, v: np.ndarray, g: np.ndarray, n: int,
               dof: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    if dof is not None:  # the export's Student-t merge, refitted on the half
        from integrator.cli.utils.merged_rb import student_t_weights

        _, x, w = student_t_weights(y, v, g, n, dof)
        return x, w > 0
    w = np.bincount(g, 1.0 / v, minlength=n)
    x = np.bincount(g, y / v, minlength=n) / np.where(w > 0, w, 1.0)
    return x, w > 0


def corr(a: np.ndarray, b: np.ndarray, method: str) -> float:
    if len(a) < 3:
        return float("nan")
    if method == "spearman":
        a, b = (pl.Series(a).rank().to_numpy(), pl.Series(b).rank().to_numpy())
    return float(np.corrcoef(a, b)[0, 1])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--obs", type=Path, required=True, help="merged_rb.obs.csv")
    ap.add_argument("--crystal", type=Path, required=True, help="the shoebox set's crystal.yaml (cell, space group)")
    ap.add_argument("--method", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--epoch", type=int, default=-1)
    ap.add_argument("--seed", type=int, default=1, help="written to the seed column")
    ap.add_argument("--dmin", type=float, default=0.0)
    ap.add_argument("--bins", type=int, default=10)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--student-t-dof", type=float, default=None,
                    help="merge each half as Student-t with this many degrees of freedom, as an export "
                         "written with pred.py --merged-rb-student-t-dof was (default: the GLS merge)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    o = pl.read_csv(a.obs).filter((pl.col("d") >= a.dmin) & (pl.col("v") > 0))
    cry = yaml.safe_load(a.crystal.read_text())
    sg = gemmi.SpaceGroup(str(cry.get("space_group", "P1")).split("(")[0].strip())
    hkl = np.rint(o.select("H", "K", "L").to_numpy()).astype(np.int64)
    asu, isym = rs.utils.hkl_to_asu(hkl, sg)
    plus = (isym % 2 == 1)
    centric = rs.utils.is_centric(asu, sg)
    # Friedel-separate key: asu hkl and the mate, centrics in one row
    mate = np.where(centric, 1, plus.astype(np.int64))
    keys = np.column_stack([asu, mate])
    uk, g = np.unique(keys, axis=0, return_inverse=True)
    g = g.reshape(-1)
    n = len(uk)
    d_ref = np.zeros(n)
    d_ref[g] = o["d"].to_numpy()
    cen_ref = np.zeros(n, dtype=bool)
    cen_ref[g] = centric
    y, v = o["y"].to_numpy(), o["v"].to_numpy()
    img = np.rint(o["image_num"].to_numpy()).astype(np.int64)
    images = np.unique(img)

    # Friedel pairs among the keys: (+) row index -> (-) row index, acentric only
    pos = {tuple(k): i for i, k in enumerate(uk)}
    pair_p, pair_m = [], []
    for i, k in enumerate(uk):
        if k[3] == 1 and not cen_ref[i]:
            j = pos.get((k[0], k[1], k[2], 0))
            if j is not None:
                pair_p.append(i)
                pair_m.append(j)
    pair_p, pair_m = np.array(pair_p, dtype=np.int64), np.array(pair_m, dtype=np.int64)

    # bins of equal reflection count on d, as careless.stats (high resolution last)
    seen = np.bincount(g, minlength=n) > 0
    bins, edges = rs.utils.bin_by_percentile(d_ref[seen], a.bins, ascending=False)
    bin_of = np.full(n, -1)
    bin_of[np.where(seen)[0]] = bins
    labels = [f"{edges[i]:.2f} - {edges[i + 1]:.2f}" for i in range(a.bins)]

    rows = []
    rng = np.random.default_rng(0)
    for rep in range(a.repeats):
        half_of_image = dict(zip(images, rng.permutation(len(images)) % 2, strict=True))
        h = np.array([half_of_image[i] for i in img])
        x1, s1 = half_merge(y[h == 0], v[h == 0], g[h == 0], n, a.student_t_dof)
        x2, s2 = half_merge(y[h == 1], v[h == 1], g[h == 1], n, a.student_t_dof)
        both = s1 & s2
        pair_ok = both[pair_p] & both[pair_m]
        for b in range(a.bins):
            k = both & (bin_of == b)
            pk = pair_ok & (bin_of[pair_p] == b)
            d1 = x1[pair_p[pk]] - x1[pair_m[pk]]
            d2 = x2[pair_p[pk]] - x2[pair_m[pk]]
            for method in ("pearson", "spearman"):
                base = dict(method=a.method, dataset=a.dataset, epoch=a.epoch, correlation=method,
                            bin=b + 1, shell=labels[b], group=rep, seed=a.seed)
                rows.append({**base, "tool": "cchalf", "statistic": "CChalf", "value": corr(x1[k], x2[k], method)})
                rows.append({**base, "tool": "ccanom", "statistic": "CCanom", "value": corr(d1, d2, method)})
    df = pl.DataFrame(rows).select("method", "dataset", "epoch", "tool", "correlation", "statistic", "bin", "shell",
                                   "group", "value", "seed")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    if a.out.exists():
        df = pl.concat([pl.read_csv(a.out, schema_overrides={"shell": pl.Utf8}), df], how="vertical_relaxed")
    df.write_csv(a.out)
    summ = (df.filter((pl.col("method") == a.method) & (pl.col("correlation") == "pearson"))
            .group_by("tool", "bin", "shell").agg(pl.col("value").mean()).sort("tool", "bin"))
    for r in summ.iter_rows(named=True):
        print(f"{r['tool']:7s} {r['bin']:2d} {r['shell']:>14s} {r['value']:.4f}")
    print(f"{len(images)} images, {n:,} Friedel-separate reflections, {len(pair_p):,} acentric pairs; "
          f"appended {len(rows)} rows to {a.out}")


if __name__ == "__main__":
    main()
