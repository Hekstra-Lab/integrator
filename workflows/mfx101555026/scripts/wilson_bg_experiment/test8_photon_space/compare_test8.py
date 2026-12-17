#!/usr/bin/env python
"""TEST 8 -- read-only comparison of the four photon-likelihood variants.

Reads (never writes) for each variant in runs_n10/collision_train_predict_n10_test8_<V>/:
  predictions/test_preds_all.parquet     (832 test rows x 4 checkpoints)
  test8_loss_history.csv                 (per-epoch train/val ELBO terms)
  test8_step_summary.json                (verified optimizer steps)
and the n10 chunk Wilson artifact for the prior mean.

UNIT CONVERSION before any comparison with CCTBX (photons):
  baseline, kevin, kevin_control : qi/gain, qbg/gain   (latents are detector units)
  claude                         : qi, qbg as-is       (latents are photons)
  gain = 12.398419843 / wavelength  (per reflection, == .expt panel gain)
Pearson/Spearman are scale-invariant per image, but the per-image gain
differs by <0.3% so global correlations are ~unchanged; ratios and
ranges are NOT, which is why the conversion is applied.

ELBO caveat: kevin/kevin_control/claude NLL is in photon space (Jacobian
-sum log g per reflection relative to detector space). Their raw ELBO is
mutually comparable; the baseline's is not (shift ~ n_valid*log g ~ 1.4e3).
The KL terms are reported separately; they are unit-free comparisons.

Usage:
  python compare_test8.py --runs-dir <.../runs_n10> [--n-boot 2000] [--out report.txt]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

HC_KEV_A = 6.62607015 * 2.99792458 / 1.602176634
VARIANTS = ("baseline", "kevin", "kevin_control", "claude")
DETECTOR_LATENTS = {
    "baseline": True,
    "kevin": True,
    "kevin_control": True,
    "claude": False,
}
STEP_OF_EPOCH = {24: 100, 249: 1000, 1249: 5000, 2524: 10100}
STEPS_PER_EPOCH = 4
CHUNKS = Path(
    "/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx/"
    "small_data_diagnostic/collision_shoeboxes_n10/chunks"
)


def _degenerate(a):
    # fully collapsed predictions (relative spread at float32 noise level)
    s = np.std(a)
    return s == 0 or s <= 1e-5 * max(abs(float(np.mean(a))), 1e-30)


def pearson(x, y):
    if len(x) < 3 or _degenerate(x) or _degenerate(y):
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def _rank(a):
    order = np.argsort(a, kind="mergesort")
    r = np.empty(len(a))
    r[order] = np.arange(len(a))
    _, inv, cnt = np.unique(a, return_inverse=True, return_counts=True)
    return (np.bincount(inv, weights=r) / cnt)[inv]


def spearman(x, y):
    return pearson(_rank(x), _rank(y))


def load_variant(runs_dir: Path, v: str):
    rd = runs_dir / f"collision_train_predict_n10_test8_{v}"
    pq = rd / "predictions/test_preds_all.parquet"
    if not pq.exists():
        return None
    t = pl.read_parquet(pq)
    hist = rd / "test8_loss_history.csv"
    steps = rd / "test8_step_summary.json"
    return {
        "dir": rd,
        "preds": t,
        "hist": pl.read_csv(hist) if hist.exists() else None,
        "steps": json.loads(steps.read_text()) if steps.exists() else None,
    }


def to_photon(df: pl.DataFrame, detector: bool) -> dict[str, np.ndarray]:
    df = df.sort("refl_ids")
    g = HC_KEV_A / df["wavelength"].to_numpy().astype(np.float64)
    qi = df["qi_mean"].to_numpy().astype(np.float64)
    qbg = df["qbg_mean"].to_numpy().astype(np.float64)
    if detector:
        qi, qbg = qi / g, qbg / g
    return {
        "refl_ids": df["refl_ids"].to_numpy(),
        "qi": qi,
        "qbg": qbg,
        "I": df["intensity.sum.value"].to_numpy().astype(np.float64),
        "bgm": df["background.mean"].to_numpy().astype(np.float64),
        "d": df["d"].to_numpy().astype(np.float64),
        "img": df["image_id"].to_numpy().astype(int),
        "gain": g,
    }


def prior_mean(r, wilson):
    s2 = 1.0 / (4.0 * r["d"] ** 2)
    return wilson["G_array"][r["img"]] * np.exp(
        -2.0 * wilson["B_array"][r["img"]] * s2
    )


def boot_ci(r, fn, n_boot, rng):
    ids = np.unique(r["img"])
    by = {i: np.flatnonzero(r["img"] == i) for i in ids}
    vals = []
    for _ in range(n_boot):
        idx = np.concatenate(
            [by[i] for i in rng.choice(ids, len(ids), replace=True)]
        )
        vals.append(fn(r["qi"][idx], r["I"][idx]))
    vals = np.asarray(vals)
    vals = vals[np.isfinite(vals)]
    return np.percentile(vals, [2.5, 97.5])


def metrics_block(name, r, wilson, n_boot, seed):
    q, I, b, bgm = r["qi"], r["I"], r["qbg"], r["bgm"]
    pm = prior_mean(r, wilson)
    rng = np.random.default_rng(seed)
    lo, hi = boot_ci(r, pearson, n_boot, rng)
    slo, shi = boot_ci(r, spearman, n_boot, rng)
    br = I > 500
    pos = I > 0
    okb = bgm > 0.5
    out = {
        "qi_min": q.min(),
        "qi_med": np.median(q),
        "qi_max": q.max(),
        "qi_std": q.std(),
        "qbg_min": b.min(),
        "qbg_med": np.median(b),
        "qbg_max": b.max(),
        "qbg_std": b.std(),
        "pearson_I": pearson(q, I),
        "pearson_ci": (lo, hi),
        "spearman_I": spearman(q, I),
        "spearman_ci": (slo, shi),
        "pearson_prior": pearson(q, pm),
        "spearman_prior": spearman(q, pm),
        "med_qi_over_I_pos": np.median(q[pos] / I[pos]),
        "med_qi_over_I_gt500": np.median(q[br] / I[br])
        if br.any()
        else np.nan,
        "n_gt500": int(br.sum()),
        "med_qbg_over_bgm": np.median(b[okb] / bgm[okb]),
        "pearson_qbg_bgm": pearson(b, bgm),
    }
    edges = np.quantile(r["d"], [0, 0.25, 0.5, 0.75, 1.0])
    qr = []
    for k in range(4):
        m = (r["d"] >= edges[k]) & (
            (r["d"] < edges[k + 1]) if k < 3 else (r["d"] <= edges[k + 1])
        )
        qr.append(
            (
                edges[k],
                edges[k + 1],
                int(m.sum()),
                pearson(q[m], I[m]),
                spearman(q[m], I[m]),
            )
        )
    out["by_res"] = qr
    return out


def fmt_block(name, m):
    L = [f"  [{name}]"]
    L.append(
        f"    qi (photons)  min={m['qi_min']:.3g} med={m['qi_med']:.4g} max={m['qi_max']:.4g} std={m['qi_std']:.4g}"
    )
    L.append(
        f"    qbg (ph/px)   min={m['qbg_min']:.3g} med={m['qbg_med']:.4g} max={m['qbg_max']:.4g} std={m['qbg_std']:.4g}"
    )
    L.append(
        f"    Pearson  r(qi, I_cctbx) = {m['pearson_I']:+.4f}  95% image-bootstrap CI [{m['pearson_ci'][0]:+.3f}, {m['pearson_ci'][1]:+.3f}]"
    )
    L.append(
        f"    Spearman r(qi, I_cctbx) = {m['spearman_I']:+.4f}  95% image-bootstrap CI [{m['spearman_ci'][0]:+.3f}, {m['spearman_ci'][1]:+.3f}]"
    )
    L.append(
        f"    r(qi, Wilson prior mean): Pearson {m['pearson_prior']:+.4f}  Spearman {m['spearman_prior']:+.4f}"
    )
    L.append(
        f"    median qi/I_cctbx: I>0 {m['med_qi_over_I_pos']:.4f}   I>500 (n={m['n_gt500']}) {m['med_qi_over_I_gt500']:.4f}"
    )
    L.append(
        f"    median qbg/background.mean {m['med_qbg_over_bgm']:.4f}   Pearson r(qbg, bg.mean) {m['pearson_qbg_bgm']:+.4f}"
    )
    L.append(
        "    by resolution quartile of d  (bin3 = LOWEST resolution, largest d):"
    )
    for k, (lo, hi, n, p, s) in enumerate(m["by_res"]):
        L.append(
            f"      bin{k} d=[{lo:6.3f},{hi:6.3f}] n={n:4d}  Pearson {p:+.4f}  Spearman {s:+.4f}"
        )
    return "\n".join(L)


def elbo_block(name, h, steps):
    L = [f"  [{name}]"]
    if steps:
        L.append(
            f"    optimizer steps={steps['optimizer_steps']}  steps/epoch={steps['steps_per_epoch']}  epochs={steps['total_epochs']}"
        )
    if h is None:
        L.append("    loss history: MISSING")
        return "\n".join(L)
    ep = h["epoch"].to_numpy()
    n = len(ep)
    L.append(
        f"    epochs logged={n} (steps {STEPS_PER_EPOCH * (ep[0] + 1)}..{STEPS_PER_EPOCH * (ep[-1] + 1)})"
    )
    for split in ("train", "val"):
        col = f"{split}_loss"
        if col not in h.columns:
            continue
        y = h[col].to_numpy().astype(float)
        last10 = max(n // 10, 2)
        slope = np.polyfit(ep[-last10:], y[-last10:], 1)[0]
        tail_std = y[-last10:].std()
        ibest = int(np.nanargmin(y))
        drop_last = y[-last10] - y[-1]
        conv = (
            "STILL DECREASING"
            if (
                slope < 0
                and abs(slope) * last10 > 2 * tail_std / np.sqrt(last10)
            )
            else "flat (converged within noise)"
        )
        L.append(
            f"    {split:<5} ELBO first={y[0]:.3f} @step100={y[min(24, n - 1)]:.3f} final={y[-1]:.3f} "
            f"best={y[ibest]:.3f} @epoch {int(ep[ibest])} (step {STEPS_PER_EPOCH * (int(ep[ibest]) + 1)})"
        )
        L.append(
            f"          last-10% slope={slope:+.3e}/epoch  drop over last 10%={drop_last:+.3f}  "
            f"tail std={tail_std:.3f}  -> {conv}"
        )
        terms = [
            t
            for t in ("nll", "kl_i", "kl_bg", "kl_prf")
            if f"{split}_{t}" in h.columns
        ]
        if terms:
            L.append(
                "          final terms: "
                + "  ".join(f"{t}={h[f'{split}_{t}'][-1]:.4f}" for t in terms)
            )
    return "\n".join(L)


def main():
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--runs-dir", required=True)
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None, help="optional text report path")
    a = p.parse_args()

    runs = Path(a.runs_dir)
    wilson = np.load(
        CHUNKS / "wilson_bg_running_sums.npy", allow_pickle=True
    ).item()
    data = {v: load_variant(runs, v) for v in VARIANTS}
    present = [v for v in VARIANTS if data[v] is not None]
    if not present:
        sys.exit(f"no Test 8 predictions found under {runs}")
    lines = [
        f"TEST 8 comparison  (runs: {', '.join(present)}; missing: {', '.join(set(VARIANTS) - set(present)) or 'none'})"
    ]

    # pairing check: identical test reflections + ground truth across variants
    ref = None
    for v in present:
        t = data[v]["preds"]
        for e in STEP_OF_EPOCH:
            s = t.filter(pl.col("epoch") == e).sort("refl_ids")
            key = (
                s["refl_ids"].to_numpy(),
                s["intensity.sum.value"].to_numpy(),
            )
            if ref is None:
                ref = key
            elif not (
                np.array_equal(ref[0], key[0]) and np.allclose(ref[1], key[1])
            ):
                sys.exit(
                    f"PAIRING FAILED: {v} epoch {e} differs in test reflections"
                )
    lines.append(
        f"PAIRING OK: identical {len(ref[0])} test reflections in every variant/checkpoint"
    )
    lines.append(
        "Units: baseline/kevin/kevin_control qi,qbg divided by per-reflection gain; claude as-is."
    )

    for e, step in STEP_OF_EPOCH.items():
        lines.append("\n" + "=" * 92)
        lines.append(f"STEP {step}  (checkpoint epoch={e:04d})")
        lines.append("=" * 92)
        summary = []
        for v in present:
            s = data[v]["preds"].filter(pl.col("epoch") == e)
            r = to_photon(s, DETECTOR_LATENTS[v])
            m = metrics_block(v, r, wilson, a.n_boot, a.seed)
            lines.append(fmt_block(v, m))
            summary.append((v, m))
        lines.append("\n  summary @ step %d:" % step)
        lines.append(
            f"    {'variant':<14}{'Pearson':>9}{'Spearman':>10}{'r(prior)':>10}{'qi/I>500':>10}{'qbg/bgm':>9}{'lowres r':>10}"
        )
        for v, m in summary:
            lines.append(
                f"    {v:<14}{m['pearson_I']:>+9.4f}{m['spearman_I']:>+10.4f}{m['pearson_prior']:>+10.4f}"
                f"{m['med_qi_over_I_gt500']:>10.4f}{m['med_qbg_over_bgm']:>9.4f}{m['by_res'][3][3]:>+10.4f}"
            )

    lines.append("\n" + "=" * 92)
    lines.append("ELBO TRAJECTORY / CONVERGENCE")
    lines.append("=" * 92)
    lines.append(
        "  (kevin, kevin_control, claude: photon-space NLL, mutually comparable;"
        " baseline: detector-space NLL, NOT directly comparable)"
    )
    for v in present:
        lines.append(elbo_block(v, data[v]["hist"], data[v]["steps"]))

    report = "\n".join(lines)
    print(report)
    if a.out:
        Path(a.out).write_text(report + "\n")
        print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
