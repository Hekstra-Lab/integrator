#!/usr/bin/env python
"""Read-only paired comparison of qi_mean vs cctbx intensity.sum.value
between a baseline run (Test 1) and a candidate run (e.g. Test 7, asinh).

Inputs are two test_preds_all.parquet files produced by integrator.predict.
Nothing is written; all output goes to stdout.

Metrics (same definitions as notes/n10_qi_mean_parquet_evidence_diagnosis.txt
and notes/n10_tests1_6_combined_summary.txt, so numbers are directly
comparable to Tests 1-6):
  - qi_mean min/median/max/std, var/mean^2 span
  - Pearson r(qi_mean, I) overall, by resolution quartile of d, and at
    intensity cutoffs I<100 / <500 / <1000 / all
  - Pearson r(qi_mean, qbg_mean)
Added (because the n=10-image caveat makes naive Pearson r unreliable):
  - Spearman rank r(qi_mean, I) (insensitive to the single I=8000 outlier)
  - leave-one-image-out r for each run
  - image-level cluster bootstrap 95% CI for r in each run, and for the
    PAIRED difference r_candidate - r_baseline (same 10 images resampled
    jointly in both runs, since both runs contain identical reflections)

Requires only numpy + pyarrow.
"""

from __future__ import annotations

import argparse
import sys

import numpy as np
import pyarrow.parquet as pq

COLS = [
    "refl_ids",
    "qi_mean",
    "qi_var",
    "qbg_mean",
    "intensity.sum.value",
    "d",
    "image_id",
]


def load(path: str) -> dict[str, np.ndarray]:
    t = pq.read_table(path, columns=COLS)
    out = {c: t[c].to_numpy() for c in COLS}
    order = np.argsort(out["refl_ids"], kind="stable")
    return {k: v[order] for k, v in out.items()}


def pearson(x, y) -> float:
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def _rank(a):
    # average ranks for ties
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(len(a), dtype=np.float64)
    ranks[order] = np.arange(len(a), dtype=np.float64)
    _, inv, counts = np.unique(a, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=ranks)
    return (sums / counts)[inv]


def spearman(x, y) -> float:
    return pearson(_rank(x), _rank(y))


def describe(name, r):
    q, v, I = r["qi_mean"], r["qi_var"], r["intensity.sum.value"]
    ratio = v / np.maximum(q, 1e-12) ** 2
    print(f"--- {name} ---")
    print(f"  n_rows={len(q)}  n_images={len(np.unique(r['image_id']))}")
    print(
        f"  qi_mean: min={q.min():.4f} median={np.median(q):.4f} "
        f"max={q.max():.4f} std={q.std():.4f}"
    )
    print(
        f"  qi_var/qi_mean^2: min={ratio.min():.4f} median={np.median(ratio):.4f} "
        f"max={ratio.max():.4f} span={ratio.max() - ratio.min():.4f} "
        f"(half-normal const (pi-2)/2 ~= 0.571)"
    )
    print(f"  qbg_mean std={r['qbg_mean'].std():.4f}")
    print(f"  Pearson r(qi, I) overall      = {pearson(q, I):+.4f}")
    print(f"  Spearman r(qi, I) overall     = {spearman(q, I):+.4f}")
    print(
        f"  Pearson r(qi, qbg)            = {pearson(q, r['qbg_mean']):+.4f}"
    )


def quartile_table(base, cand, nb, nc):
    d = base["d"]
    edges = np.quantile(d, [0.0, 0.25, 0.5, 0.75, 1.0])
    print(
        "\nPearson r(qi, I) by resolution quartile of d "
        "(boundaries from baseline d; d is identical in both runs):"
    )
    print(f"  {'bin':<5}{'d range':<22}{'n':>5}{nb:>12}{nc:>12}")
    for b in range(4):
        lo, hi = edges[b], edges[b + 1]
        m = (d >= lo) & ((d < hi) if b < 3 else (d <= hi))
        rb = pearson(base["qi_mean"][m], base["intensity.sum.value"][m])
        rc = pearson(cand["qi_mean"][m], cand["intensity.sum.value"][m])
        tag = " (lowest res)" if b == 3 else ""
        print(
            f"  bin{b:<2}[{lo:6.3f}, {hi:6.3f}]{'':<6}{int(m.sum()):>5}"
            f"{rb:>+12.4f}{rc:>+12.4f}{tag}"
        )


def cutoff_table(base, cand, nb, nc):
    I = base["intensity.sum.value"]
    print("\nPearson r(qi, I) by intensity cutoff:")
    print(f"  {'cutoff':<12}{'n':>5}{nb:>12}{nc:>12}")
    for c in (100, 500, 1000, None):
        m = np.ones_like(I, dtype=bool) if c is None else (I < c)
        lab = "all" if c is None else f"I<{c}"
        print(
            f"  {lab:<12}{int(m.sum()):>5}"
            f"{pearson(base['qi_mean'][m], I[m]):>+12.4f}"
            f"{pearson(cand['qi_mean'][m], I[m]):>+12.4f}"
        )


def loio_table(base, cand, nb, nc):
    img = base["image_id"]
    I = base["intensity.sum.value"]
    print("\nLeave-one-image-out Pearson r(qi, I):")
    print(f"  {'excluded':<10}{'n_left':>7}{'max I excl':>12}{nb:>12}{nc:>12}")
    for i in np.unique(img):
        m = img != i
        print(
            f"  {int(i):<10}{int(m.sum()):>7}{I[~m].max():>12.1f}"
            f"{pearson(base['qi_mean'][m], I[m]):>+12.4f}"
            f"{pearson(cand['qi_mean'][m], I[m]):>+12.4f}"
        )


def cluster_bootstrap(base, cand, nb, nc, n_boot, seed):
    img = base["image_id"]
    ids = np.unique(img)
    idx_by_img = {i: np.flatnonzero(img == i) for i in ids}
    rng = np.random.default_rng(seed)
    I = base["intensity.sum.value"]
    rb_s, rc_s, sb_s, sc_s = [], [], [], []
    for _ in range(n_boot):
        pick = rng.choice(ids, size=len(ids), replace=True)
        idx = np.concatenate([idx_by_img[i] for i in pick])
        rb_s.append(pearson(base["qi_mean"][idx], I[idx]))
        rc_s.append(pearson(cand["qi_mean"][idx], I[idx]))
        sb_s.append(spearman(base["qi_mean"][idx], I[idx]))
        sc_s.append(spearman(cand["qi_mean"][idx], I[idx]))
    rb_s, rc_s, sb_s, sc_s = map(np.asarray, (rb_s, rc_s, sb_s, sc_s))

    def ci(a):
        a = a[np.isfinite(a)]
        return np.percentile(a, [2.5, 97.5])

    print(
        f"\nImage-level cluster bootstrap ({n_boot} resamples of the "
        f"{len(ids)} images, seed={seed}; PAIRED -- same images drawn "
        "for both runs):"
    )
    for lab, b, c, fb, fc in (
        ("Pearson ", rb_s, rc_s, pearson, pearson),
        ("Spearman", sb_s, sc_s, spearman, spearman),
    ):
        pb = fb(base["qi_mean"], I)
        pc = fc(cand["qi_mean"], I)
        lo_b, hi_b = ci(b)
        lo_c, hi_c = ci(c)
        diff = c - b
        lo_d, hi_d = ci(diff)
        frac_pos = float(np.mean(diff[np.isfinite(diff)] > 0))
        print(f"  {lab} {nb}: r={pb:+.4f}  95% CI [{lo_b:+.4f}, {hi_b:+.4f}]")
        print(f"  {lab} {nc}: r={pc:+.4f}  95% CI [{lo_c:+.4f}, {hi_c:+.4f}]")
        print(
            f"  {lab} delta ({nc} - {nb}) = {pc - pb:+.4f}  "
            f"95% CI [{lo_d:+.4f}, {hi_d:+.4f}]  "
            f"P(delta>0)={frac_pos:.3f}"
            f"{'  <- CI excludes 0' if (lo_d > 0 or hi_d < 0) else '  (CI includes 0)'}"
        )


def main():
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--baseline", required=True, help="Test 1 test_preds_all.parquet"
    )
    p.add_argument(
        "--candidate", required=True, help="Test 7 test_preds_all.parquet"
    )
    p.add_argument("--baseline-name", default="Test1")
    p.add_argument("--candidate-name", default="Test7")
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    base, cand = load(a.baseline), load(a.candidate)

    # Pairing sanity: both runs must contain identical reflections with
    # identical ground truth / metadata, otherwise the comparison is invalid.
    for k in ("refl_ids", "intensity.sum.value", "d", "image_id"):
        if base[k].shape != cand[k].shape or not np.array_equal(
            base[k], cand[k]
        ):
            print(
                f"ERROR: column {k!r} differs between baseline and candidate; "
                "the two runs do not contain identical test reflections."
            )
            sys.exit(1)
    print(
        "PAIRING OK: identical refl_ids, intensity.sum.value, d, image_id "
        f"({len(base['refl_ids'])} rows)\n"
    )

    nb, nc = a.baseline_name, a.candidate_name
    describe(nb, base)
    describe(nc, cand)
    quartile_table(base, cand, nb, nc)
    cutoff_table(base, cand, nb, nc)
    loio_table(base, cand, nb, nc)
    cluster_bootstrap(base, cand, nb, nc, a.n_boot, a.seed)


if __name__ == "__main__":
    main()
