#!/usr/bin/env python
"""TEST 8 Claude obs_min_var sweep -- read-only comparison table + plots.

Reads (never writes) runs_n10/collision_train_predict_n10_test8_claude_<tag>/
and, if present, the original Test 8 Claude run (obs_min_var=1.0, job
41414607) as a reproducibility reference for minvar1.

All four runs are claude_latent, so qi / qbg are already photons: NO gain
division is applied (same convention as ../compare_test8.py for 'claude').

Reuses the metric helpers in ../compare_test8.py (pearson, spearman,
image-bootstrap CI, Wilson prior mean, ELBO convergence block).

ELBO caveat: the NLL normaliser depends on obs_min_var (log sigma term), so
raw ELBO values are NOT comparable ACROSS floors -- only the shape/convergence
of each curve is. Compare the floors on the prediction metrics.

Outputs (default: ./results/):
  minvar_report.txt         full report
  minvar_summary.csv        one row per (run, step): headline metrics
  minvar_weak_bins.csv      one row per (run, step, CCTBX-I bin)
  fig_*.png                 plots

Usage:
  python compare_minvar.py [--out-dir results] [--n-boot 2000] [--step 10100]
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import compare_test8 as c8  # noqa: E402
from minvar_common import (  # noqa: E402
    CHUNK_DIR,
    ORIGINAL_CLAUDE_RUN,
    RESULTS_DIR,
    RUNS_DIR,
    SWEEP,
)

STEP_OF_EPOCH = c8.STEP_OF_EPOCH  # {24:100, 249:1000, 1249:5000, 2524:10100}
EPOCH_OF_STEP = {s: e for e, s in STEP_OF_EPOCH.items()}

# CCTBX intensity bins (photons). Weak regime = below ~10 photons.
I_BINS = [
    ("I<0", -np.inf, 0.0),
    ("0-3", 0.0, 3.0),
    ("3-10", 3.0, 10.0),
    ("10-50", 10.0, 50.0),
    ("50-200", 50.0, 200.0),
    ("200-500", 200.0, 500.0),
    (">500", 500.0, np.inf),
]
WEAK_MAX = 10.0


def load_run(name):
    rd = Path(RUNS_DIR) / name
    pq = rd / "predictions/test_preds_all.parquet"
    if not pq.exists():
        return None
    hist = rd / "test8_loss_history.csv"
    return {
        "dir": rd,
        "preds": pl.read_parquet(pq),
        "hist": pl.read_csv(hist) if hist.exists() else None,
    }


def extract(df):
    """claude_latent: latents already photons -> detector=False.

    Sort ONCE by refl_ids, then derive every array from the same sorted frame
    so qi, CCTBX I, variance, qbg and background.mean stay row-aligned.
    """
    df = df.sort("refl_ids")
    r = c8.to_photon(df, detector=False)

    r["var"] = (
        df["intensity.sum.variance"].to_numpy().astype(np.float64)
        if "intensity.sum.variance" in df.columns
        else None
    )
    r["qi_std"] = (
        df["qi_var"].to_numpy().astype(np.float64) ** 0.5
        if "qi_var" in df.columns
        else None
    )
    assert np.array_equal(r["refl_ids"], df["refl_ids"].to_numpy()), "row misalignment"
    return r


def headline(r, wilson, n_boot, seed):
    q, I, b, bgm = r["qi"], r["I"], r["qbg"], r["bgm"]
    rng = np.random.default_rng(seed)
    pos, br, okb = I > 0, I > 500, bgm > 0.5
    weak = I < WEAK_MAX
    pm = c8.prior_mean(r, wilson)
    out = {
        "pearson": c8.pearson(q, I),
        "pearson_ci": c8.boot_ci(r, c8.pearson, n_boot, rng),
        "spearman": c8.spearman(q, I),
        "spearman_ci": c8.boot_ci(r, c8.spearman, n_boot, rng),
        "med_ratio_pos": float(np.median(q[pos] / I[pos])),
        "med_ratio_gt500": float(np.median(q[br] / I[br])) if br.any() else np.nan,
        "n_gt500": int(br.sum()),
        "med_qbg_bgm": float(np.median(b[okb] / bgm[okb])),
        "pearson_qbg_bgm": c8.pearson(b, bgm),
        "n_weak": int(weak.sum()),
        "weak_spearman": c8.spearman(q[weak], I[weak]),
        "weak_med_resid": float(np.median(q[weak] - I[weak])),
        "weak_mae": float(np.median(np.abs(q[weak] - I[weak]))),
        "weak_med_qi": float(np.median(q[weak])),
        "weak_med_I": float(np.median(I[weak])),
        "weak_med_prior": float(np.median(pm[weak])),
        "pearson_prior": c8.pearson(q, pm),
    }
    if r["var"] is not None:
        sig = np.sqrt(np.clip(r["var"], 1e-12, None))
        z = (q - I) / sig
        out["weak_med_z"] = float(np.median(z[weak]))
        out["weak_rms_z"] = float(np.sqrt(np.mean(z[weak] ** 2)))
        out["all_rms_z"] = float(np.sqrt(np.mean(z**2)))
    return out


def bin_rows(r, wilson):
    q, I = r["qi"], r["I"]
    pm = c8.prior_mean(r, wilson)
    rows = []
    for lab, lo, hi in I_BINS:
        m = (I >= lo) & (I < hi)
        n = int(m.sum())
        row = {"bin": lab, "n": n}
        if n:
            row.update(
                med_I=float(np.median(I[m])),
                med_qi=float(np.median(q[m])),
                med_prior=float(np.median(pm[m])),
                med_resid=float(np.median(q[m] - I[m])),
                mae=float(np.median(np.abs(q[m] - I[m]))),
                med_ratio=float(np.median(q[m & (I > 0)] / I[m & (I > 0)]))
                if (m & (I > 0)).any()
                else np.nan,
                spearman=c8.spearman(q[m], I[m]) if n >= 5 else np.nan,
                med_qbg_bgm=float(
                    np.median(r["qbg"][m] / np.clip(r["bgm"][m], 1e-6, None))
                ),
            )
            if r["var"] is not None:
                z = (q[m] - I[m]) / np.sqrt(np.clip(r["var"][m], 1e-12, None))
                row.update(
                    med_z=float(np.median(z)), rms_z=float(np.sqrt(np.mean(z**2)))
                )
        rows.append(row)
    return rows


def make_plots(out_dir, runs, step, wilson):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    e = EPOCH_OF_STEP[step]
    tags = [t for t in runs if runs[t] is not None]
    cols = plt.cm.viridis(np.linspace(0, 0.9, len(tags)))
    R = {t: extract(runs[t]["preds"].filter(pl.col("epoch") == e)) for t in tags}

    # 1. qi vs I scatter (symlog), one panel per floor
    fig, ax = plt.subplots(
        1, len(tags), figsize=(4.2 * len(tags), 4.2), sharex=True, sharey=True
    )
    ax = np.atleast_1d(ax)
    for a, t, c in zip(ax, tags, cols):
        r = R[t]
        a.scatter(r["I"], r["qi"], s=4, alpha=0.5, color=c)
        lim = [min(r["I"].min(), 0.01), max(r["I"].max(), r["qi"].max())]
        a.plot(lim, lim, "k--", lw=0.8)
        a.axvline(WEAK_MAX, color="r", lw=0.6, ls=":")
        a.set_xscale("symlog", linthresh=1)
        a.set_yscale("symlog", linthresh=1)
        a.set_title(
            f"{t}\nr={c8.pearson(r['qi'], r['I']):+.3f} rho={c8.spearman(r['qi'], r['I']):+.3f}"
        )
        a.set_xlabel("CCTBX I (photons)")
    ax[0].set_ylabel("qi_mean (photons)")
    fig.suptitle(f"qi vs CCTBX I @ step {step}")
    fig.tight_layout()
    fig.savefig(out_dir / f"fig_scatter_qi_vs_I_step{step}.png", dpi=130)
    plt.close(fig)

    # 2. binned median qi/I and median residual vs I
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))
    centers = np.arange(len(I_BINS))
    for t, c in zip(tags, cols):
        br = bin_rows(R[t], wilson)
        a1.plot(
            centers, [b.get("med_ratio", np.nan) for b in br], "o-", color=c, label=t
        )
        a2.plot(
            centers, [b.get("med_resid", np.nan) for b in br], "o-", color=c, label=t
        )
    for a in (a1, a2):
        a.set_xticks(centers)
        a.set_xticklabels([b[0] for b in I_BINS])
        a.set_xlabel("CCTBX I bin (photons)")
        a.axvspan(-0.5, 2.5, color="r", alpha=0.05)
    a1.axhline(1, color="k", lw=0.8, ls="--")
    a1.set_yscale("log")
    a1.set_ylabel("median qi / I  (I>0 bins)")
    a2.axhline(0, color="k", lw=0.8, ls="--")
    a2.set_yscale("symlog", linthresh=1)
    a2.set_ylabel("median (qi - I)  photons")
    a1.legend(fontsize=8)
    fig.suptitle(f"calibration by intensity @ step {step}  (shaded = weak, I<10)")
    fig.tight_layout()
    fig.savefig(out_dir / f"fig_binned_calibration_step{step}.png", dpi=130)
    plt.close(fig)

    # 3. weak reflections zoom: qi vs I for I<10, overlay all floors
    fig, a = plt.subplots(figsize=(5.5, 4.5))
    for t, c in zip(tags, cols):
        r = R[t]
        m = r["I"] < WEAK_MAX
        a.scatter(
            r["I"][m], r["qi"][m], s=6, alpha=0.45, color=c, label=f"{t} (n={m.sum()})"
        )
    a.plot([-5, WEAK_MAX], [-5, WEAK_MAX], "k--", lw=0.8)
    a.axhline(0, color="gray", lw=0.5)
    a.set_xlabel("CCTBX I (photons)")
    a.set_ylabel("qi_mean (photons)")
    a.set_title(f"weak reflections (I<{WEAK_MAX:g}) @ step {step}")
    a.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out_dir / f"fig_weak_zoom_step{step}.png", dpi=130)
    plt.close(fig)

    # 4. qbg vs background.mean
    fig, a = plt.subplots(figsize=(5.5, 4.5))
    for t, c in zip(tags, cols):
        r = R[t]
        a.scatter(r["bgm"], r["qbg"], s=4, alpha=0.4, color=c, label=t)
    lim = [0, max(max(R[t]["bgm"].max(), R[t]["qbg"].max()) for t in tags)]
    a.plot(lim, lim, "k--", lw=0.8)
    a.set_xlabel("CCTBX background.mean (photons/px)")
    a.set_ylabel("qbg_mean (photons/px)")
    a.set_title(f"background @ step {step}")
    a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / f"fig_qbg_vs_bgmean_step{step}.png", dpi=130)
    plt.close(fig)

    # 5. headline metrics vs training step
    keys = [
        ("pearson", "Pearson r(qi,I)"),
        ("spearman", "Spearman"),
        ("med_ratio_pos", "median qi/I, I>0"),
        ("med_ratio_gt500", "median qi/I, I>500"),
        ("med_qbg_bgm", "median qbg/bg.mean"),
        ("weak_mae", "weak median |qi-I|"),
    ]
    fig, ax = plt.subplots(2, 3, figsize=(13, 7))
    steps = sorted(EPOCH_OF_STEP)
    for (k, lab), a in zip(keys, ax.flat):
        for t, c in zip(tags, cols):
            ys = []
            for s in steps:
                rr = extract(
                    runs[t]["preds"].filter(pl.col("epoch") == EPOCH_OF_STEP[s])
                )
                ys.append(_cheap(rr, k, wilson))
            a.plot(steps, ys, "o-", color=c, label=t)
        a.set_xscale("log")
        a.set_title(lab)
        a.set_xlabel("optimizer step")
        if "ratio" in k or "qbg" in k:
            a.axhline(1, color="k", lw=0.8, ls="--")
    ax.flat[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_metrics_vs_step.png", dpi=130)
    plt.close(fig)

    # 6. ELBO curves (shape only -- normaliser depends on the floor)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for t, c in zip(tags, cols):
        h = runs[t]["hist"]
        if h is None:
            continue
        ep = h["epoch"].to_numpy()
        for a, split in zip(ax, ("train", "val")):
            col = f"{split}_loss"
            if col in h.columns:
                a.plot(4 * (ep + 1), h[col].to_numpy(), color=c, lw=0.8, label=t)
    for a, split in zip(ax, ("train", "val")):
        a.set_xscale("log")
        a.set_xlabel("optimizer step")
        a.set_ylabel(f"{split} loss (-ELBO)")
        a.set_title(f"{split} loss -- NOT comparable across floors (normaliser)")
    ax[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_elbo_curves.png", dpi=130)
    plt.close(fig)


def _cheap(r, k, wilson):
    """headline() without bootstrap (for the per-step plot)."""
    q, I, b, bgm = r["qi"], r["I"], r["qbg"], r["bgm"]
    if k == "pearson":
        return c8.pearson(q, I)
    if k == "spearman":
        return c8.spearman(q, I)
    if k == "med_ratio_pos":
        m = I > 0
        return float(np.median(q[m] / I[m]))
    if k == "med_ratio_gt500":
        m = I > 500
        return float(np.median(q[m] / I[m])) if m.any() else np.nan
    if k == "med_qbg_bgm":
        m = bgm > 0.5
        return float(np.median(b[m] / bgm[m]))
    if k == "weak_mae":
        m = I < WEAK_MAX
        return float(np.median(np.abs(q[m] - I[m])))
    raise KeyError(k)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--out-dir", default=RESULTS_DIR)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--step",
        type=int,
        default=10100,
        choices=sorted(EPOCH_OF_STEP),
        help="step used for the plots (all steps go in the tables)",
    )
    a = ap.parse_args()

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    wilson = np.load(
        os.path.join(CHUNK_DIR, "wilson_bg_running_sums.npy"), allow_pickle=True
    ).item()

    runs = {tag: load_run(name) for tag, _, _, name in SWEEP}
    floor = {tag: v for tag, _, v, _ in SWEEP}
    missing = [t for t in runs if runs[t] is None]
    present = [t for t in runs if runs[t] is not None]
    if not present:
        sys.exit(f"no sweep predictions under {RUNS_DIR}")
    orig = load_run(ORIGINAL_CLAUDE_RUN)

    L = [
        f"TEST 8 Claude obs_min_var sweep   present: {present}   missing: {missing or 'none'}"
    ]
    L.append("units: claude_latent -> qi, qbg already photons (no gain division)")
    L.append(f"weak = CCTBX I < {WEAK_MAX:g} photons\n")

    # pairing: identical test reflections + CCTBX targets across runs/steps
    ref = None
    for t in present + (["orig"] if orig else []):
        pr = (orig if t == "orig" else runs[t])["preds"]
        for e in STEP_OF_EPOCH:
            s = pr.filter(pl.col("epoch") == e).sort("refl_ids")
            key = (s["refl_ids"].to_numpy(), s["intensity.sum.value"].to_numpy())
            if ref is None:
                ref = key
            elif not (np.array_equal(ref[0], key[0]) and np.allclose(ref[1], key[1])):
                sys.exit(f"PAIRING FAILED: {t} epoch {e}")
    L.append(
        f"PAIRING OK: {len(ref[0])} identical test reflections in every run/checkpoint"
    )

    # reproducibility: new minvar1 vs original Test 8 claude (both 1.0, A100)
    if orig is not None and runs.get("minvar1") is not None:
        e = EPOCH_OF_STEP[10100]
        r1 = extract(runs["minvar1"]["preds"].filter(pl.col("epoch") == e))
        r0 = extract(orig["preds"].filter(pl.col("epoch") == e))
        rel = np.abs(r1["qi"] - r0["qi"]) / np.maximum(np.abs(r0["qi"]), 1e-3)
        L.append(
            f"REPRO minvar1 vs original claude run @10100: median |dqi|/qi={np.median(rel):.2e} "
            f"max={rel.max():.2e}  r(qi1,qi0)={c8.pearson(r1['qi'], r0['qi']):+.5f}"
        )
        L.append(
            "  (nonzero = GPU nondeterminism; this is the noise level for the floor comparison)"
        )

    summ_rows, bin_out = [], []
    for e, step in STEP_OF_EPOCH.items():
        L.append("\n" + "=" * 100)
        L.append(f"STEP {step}  (epoch={e:04d})")
        L.append("=" * 100)
        hdr = (
            f"  {'run':<10}{'var':>6}{'sd':>6}{'Pearson [95% CI]':>24}{'Spearman':>10}"
            f"{'qi/I>0':>8}{'qi/I>500':>9}{'qbg/bgm':>8}{'weak rho':>9}{'weak|res|':>10}{'weak res':>9}"
            f"{'weak rmsz':>10}"
        )
        L.append(hdr)
        for t in present:
            r = extract(runs[t]["preds"].filter(pl.col("epoch") == e))
            m = headline(r, wilson, a.n_boot, a.seed)
            L.append(
                f"  {t:<10}{floor[t]:>6.2f}{floor[t] ** 0.5:>6.3f}"
                f"{m['pearson']:>+9.4f} [{m['pearson_ci'][0]:+.3f},{m['pearson_ci'][1]:+.3f}]"
                f"{m['spearman']:>+10.4f}{m['med_ratio_pos']:>8.3f}{m['med_ratio_gt500']:>9.3f}"
                f"{m['med_qbg_bgm']:>8.3f}{m['weak_spearman']:>+9.3f}{m['weak_mae']:>10.3f}"
                f"{m['weak_med_resid']:>+9.3f}{m.get('weak_rms_z', np.nan):>10.3f}"
            )
            summ_rows.append(
                {
                    "run": t,
                    "obs_min_var": floor[t],
                    "sd_floor": floor[t] ** 0.5,
                    "step": step,
                    **{
                        k: v
                        for k, v in m.items()
                        if not isinstance(v, (tuple, list, np.ndarray))
                    },
                    "pearson_ci_lo": m["pearson_ci"][0],
                    "pearson_ci_hi": m["pearson_ci"][1],
                    "spearman_ci_lo": m["spearman_ci"][0],
                    "spearman_ci_hi": m["spearman_ci"][1],
                }
            )
            for b in bin_rows(r, wilson):
                bin_out.append({"run": t, "obs_min_var": floor[t], "step": step, **b})
        n_weak = summ_rows[-1]["n_weak"]
        L.append(
            f"  (n_gt500={summ_rows[-1]['n_gt500']}, n_weak={n_weak}; "
            f"weak|res| = median |qi-I|, weak res = median (qi-I), weak rmsz = rms (qi-I)/sigma_cctbx)"
        )

        L.append(f"\n  by CCTBX-I bin @ step {step}:")
        L.append(
            f"    {'run':<10}{'bin':>8}{'n':>5}{'med I':>9}{'med qi':>9}{'prior':>8}"
            f"{'qi/I':>8}{'med res':>9}{'|res|':>8}{'rho':>7}{'rmsz':>7}"
        )
        for b in [x for x in bin_out if x["step"] == step]:
            if not b["n"]:
                continue
            L.append(
                f"    {b['run']:<10}{b['bin']:>8}{b['n']:>5}{b['med_I']:>9.2f}{b['med_qi']:>9.2f}"
                f"{b['med_prior']:>8.2f}{b['med_ratio']:>8.3f}{b['med_resid']:>+9.2f}{b['mae']:>8.2f}"
                f"{b['spearman']:>+7.2f}{b.get('rms_z', np.nan):>7.2f}"
            )

    L.append("\n" + "=" * 100)
    L.append(
        "ELBO CONVERGENCE (shape only; absolute loss NOT comparable across floors)"
    )
    L.append("=" * 100)
    for t in present:
        L.append(c8.elbo_block(t, runs[t]["hist"], None))

    # verdict scaffold at final step -- numbers only, interpretation left to reader
    fin = {r["run"]: r for r in summ_rows if r["step"] == 10100}
    if "minvar1" in fin:
        L.append("\n" + "=" * 100)
        L.append("DELTA vs reference minvar1 @ step 10100")
        L.append("=" * 100)
        ref1 = fin["minvar1"]
        for t in present:
            if t == "minvar1":
                continue
            f = fin[t]
            L.append(
                f"  {t:<10} dPearson={f['pearson'] - ref1['pearson']:+.4f}  "
                f"dSpearman={f['spearman'] - ref1['spearman']:+.4f}  "
                f"qi/I>500 {f['med_ratio_gt500']:.3f} vs {ref1['med_ratio_gt500']:.3f}  "
                f"weak|res| {f['weak_mae']:.3f} vs {ref1['weak_mae']:.3f}  "
                f"weak rho {f['weak_spearman']:+.3f} vs {ref1['weak_spearman']:+.3f}"
            )
        L.append(
            "  Compare dPearson/dSpearman against the bootstrap CI width and the REPRO line above."
        )

    report = "\n".join(L)
    print(report)
    (out_dir / "minvar_report.txt").write_text(report + "\n")
    for fn, rows in (
        ("minvar_summary.csv", summ_rows),
        ("minvar_weak_bins.csv", bin_out),
    ):
        keys = sorted(
            {k for r in rows for k in r},
            key=lambda k: (k not in ("run", "obs_min_var", "step", "bin"), k),
        )
        with open(out_dir / fn, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
    make_plots(out_dir, {t: runs[t] for t in present}, a.step, wilson)
    print(
        f"\nwrote {out_dir}/minvar_report.txt, minvar_summary.csv, minvar_weak_bins.csv, fig_*.png"
    )


if __name__ == "__main__":
    main()
