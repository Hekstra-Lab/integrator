#!/usr/bin/env python
"""READ-ONLY reproduction of the prior-units audit on the n10 dataset.

Reproduces every number in
  workflows/mfx101555026/notes/prior_units_audit_cctbx_vs_detector.txt

Reads only; writes nothing. Run on a node that can see /sdf/scratch, e.g.
  srun -A lcls:prjlumine22 -p milano -n1 -c2 --mem=8G -t 10 \
    /sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/micromamba_root/envs/integrator-dev/bin/python \
    workflows/mfx101555026/scripts/diagnostics/audit_prior_units_n10.py

Requires numpy + polars (both in integrator-dev).
"""

import glob
import json
from collections import Counter
from pathlib import Path

import numpy as np
import polars as pl

DIAG = Path(
    "/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx/"
    "small_data_diagnostic"
)
CHUNKS = DIAG / "collision_shoeboxes_n10/chunks"  # Test 1 chunks
EXPT_DIR = DIAG / "collision_shoebox_input_n10"  # the 10 .refl/.expt
REPO = Path(__file__).resolve().parents[4]
TEST_PARQUETS = {  # local copies of test_preds_all.parquet
    "Test1": REPO / "workflows/mfx101555026/foldednormal_qi.parquet",
    "Test2": REPO / "workflows/mfx101555026/bg_trainable.parquet",
    "Test6": REPO / "workflows/mfx101555026/test_studentt.parquet",
}
G_LIK = 9.5  # gain constant hard-coded in wilson_loss.py:135


def header(s):
    print("\n" + "=" * 78 + "\n" + s + "\n" + "=" * 78)


def expt_panels(path):
    out = []

    def walk(n):
        if isinstance(n, dict):
            if "gain" in n and "pixel_size" in n:
                out.append(n)
            for v in n.values():
                walk(v)
        elif isinstance(n, list):
            for v in n:
                walk(v)

    j = json.load(open(path))
    walk(j["detector"])
    wl = [b["wavelength"] for b in j["beam"]]
    return out, wl


# ---------------------------------------------------------------------------
c = CHUNKS / "chunk_00000"
meta = np.load(c / "metadata.npz")
counts = np.load(c / "counts.npy").astype(np.float64)
mask = np.load(c / "mask.npy").astype(bool)
strings = pl.read_parquet(c / "strings.parquet")
src_expt = strings["source_expt"].to_list()
I = meta["intensity.sum.value"].astype(np.float64)
V = meta["intensity.sum.variance"].astype(np.float64)
bgm = meta["background.mean"].astype(np.float64)
d = meta["d"].astype(np.float64)
img = meta["image_id"].astype(np.int64)
panel = meta["panel"].astype(np.int64)
print(f"n10 rows: {len(I)}   counts shape: {counts.shape}")

# ---------------------------------------------------------------------------
header("P1. Detector panel gain recorded in the 10 .expt files")
gain_by_expt = {}
for e in sorted(glob.glob(str(EXPT_DIR / "*_integrated.expt"))):
    P, wl = expt_panels(e)
    leaf = [p for p in P if abs(p["gain"] - 1.0) > 1e-6]
    peds = sorted({round(p.get("pedestal", 0.0), 6) for p in P})
    gains = sorted({round(p["gain"], 6) for p in leaf})
    gain_by_expt[Path(e).name] = [p["gain"] for p in P]
    print(
        f"{Path(e).name}: leaf panels={len(leaf)} gain={gains} "
        f"pedestal={peds} lambda={wl[0]:.6f} A -> 12.3984/lambda={12.398419843 / wl[0]:.4f} keV"
    )
g_refl = np.array([gain_by_expt[src_expt[i]][panel[i]] for i in range(len(I))])
print(
    "gain of each reflection's panel:",
    sorted(Counter(np.round(g_refl, 3)).items()),
)

# ---------------------------------------------------------------------------
header("P2. Single-photon peaks in the raw counts (calibrated detector units)")
flat = counts.ravel()
h, e = np.histogram(flat, bins=np.arange(-5, 50, 0.05))
x = 0.5 * (e[1:] + e[:-1])


def peak(lo, hi):
    m = (x >= lo) & (x < hi)
    xs, ys = x[m], h[m].astype(float)
    k = int(np.argmax(ys))
    s = slice(max(k - 6, 0), k + 7)
    a, b, _ = np.polyfit(xs[s], ys[s], 2)
    return -b / (2 * a)


pk = [peak(-1.5, 1.5), peak(7, 12), peak(16.5, 22), peak(26, 31.5)]
slope, icpt = np.polyfit(np.arange(4), pk, 1)
print("peak positions:", np.round(pk, 3))
print(f"linear fit: counts = {slope:.3f} * n_photons + {icpt:.3f}")
print("peak spacings:", np.round(np.diff(pk), 3))

# ---------------------------------------------------------------------------
header("P3. CCTBX variance/intensity for strong reflections (photon test)")
for lo in (500, 2000):
    m = I > lo
    r = V[m] / I[m]
    print(
        f"I>{lo} (n={m.sum()}): V/I median={np.median(r):.3f} "
        f"min={r.min():.3f} max={r.max():.3f}"
    )
print(
    "photon counting predicts V/I ~ 1 + bg term; detector units would give ~9.7"
)

# ---------------------------------------------------------------------------
header("P4. CCTBX background.mean vs raw counts of the SAME reflection")
x3 = counts.reshape(-1, 25, 25)
m3 = mask.reshape(-1, 25, 25)
ring = np.ones((25, 25), bool)
ring[3:22, 3:22] = False
raw_bg = np.array(
    [
        np.median(x3[i][ring & m3[i]]) if (ring & m3[i]).sum() > 10 else np.nan
        for i in range(len(x3))
    ]
)
ok = np.isfinite(raw_bg) & (bgm > 0.5)
ratio = raw_bg[ok] / bgm[ok]
sl, ic = np.polyfit(bgm[ok], raw_bg[ok], 1)
print(f"background.mean: median={np.median(bgm):.3f}")
print(f"raw border median: median={np.nanmedian(raw_bg):.3f}")
print(
    f"ratio raw/background.mean (n={ok.sum()}): median={np.median(ratio):.3f} "
    f"IQR=[{np.percentile(ratio, 25):.3f}, {np.percentile(ratio, 75):.3f}]"
)
print(
    f"r={np.corrcoef(raw_bg[ok], bgm[ok])[0, 1]:.4f}   OLS raw = {sl:.3f}*bgm + {ic:.3f}"
)
print(f"median(ratio / own panel gain) = {np.median(ratio / g_refl[ok]):.3f}")

# ---------------------------------------------------------------------------
header("P5. CCTBX intensity vs raw-count net box sum (bright reflections)")
net = (x3 - (bgm * g_refl)[:, None, None]).sum((1, 2))
for lo in (300, 2000):
    m = I > lo
    print(
        f"I>{lo} (n={m.sum()}): median net/I = {np.median(net[m] / I[m]):.3f}"
    )
m = I > 2000
print("I>2000 individual net/I:", np.round(net[m] / I[m], 2))
print(
    "(outliers well below ~9.7 = neighbour contamination of the fixed 25x25 box)"
)

# ---------------------------------------------------------------------------
header(
    "P6. Wilson B/G artifact and implied prior mean (units of the fit input)"
)
w = np.load(CHUNKS / "wilson_bg_running_sums.npy", allow_pickle=True).item()
Bw = w["B_array"].astype(np.float64)
Gw = w["G_array"].astype(np.float64)
print("G per image:", np.round(Gw, 2))
print("B per image:", np.round(Bw, 2))
s2 = 1.0 / (4.0 * d**2)
prior_mean = Gw[img] * np.exp(-2.0 * Bw[img] * s2)
print(
    f"prior mean G*exp(-2Bs^2): median={np.median(prior_mean):.2f} "
    f"p90={np.percentile(prior_mean, 90):.2f} max={prior_mean.max():.2f}"
)
pos = I > 0
print(
    f"CCTBX I>0: median={np.median(I[pos]):.2f}  geometric mean={np.exp(np.log(I[pos]).mean()):.2f}"
)

# ---------------------------------------------------------------------------
header("P7. Background prior artifact")
bp = np.load(CHUNKS / "bg_prior_1.npy", allow_pickle=True).item()
a, r = float(bp["bg_concentration"]), float(bp["bg_rate"])
print(
    f"Gamma(concentration={a:.4f}, rate={r:.4f}): mean={a / r:.3f} sd={np.sqrt(a) / r:.3f}"
)
print(
    f"raw per-pixel background median={np.nanmedian(raw_bg):.3f} -> raw / prior mean = {np.nanmedian(raw_bg) / (a / r):.2f}"
)
print(
    f"prior mean x median gain ({np.median(g_refl):.3f}) = {a / r * np.median(g_refl):.2f}"
)

# ---------------------------------------------------------------------------
header("P8. Trained outputs vs prior (Tests 1, 2, 6)")
for name, path in TEST_PARQUETS.items():
    t = pl.read_parquet(
        path,
        columns=[
            "qi_mean",
            "qbg_mean",
            "d",
            "image_id",
            "intensity.sum.value",
        ],
    )
    q = t["qi_mean"].to_numpy().astype(float)
    qb = t["qbg_mean"].to_numpy().astype(float)
    dd = t["d"].to_numpy().astype(float)
    ii = t["image_id"].to_numpy().astype(int)
    It = t["intensity.sum.value"].to_numpy().astype(float)
    pm = Gw[ii] * np.exp(-2 * Bw[ii] / (4 * dd * dd))
    print(
        f"{name}: qi_mean median={np.median(q):.2f} | prior mean median={np.median(pm):.2f} | "
        f"r(qi,prior)={np.corrcoef(q, pm)[0, 1]:+.3f} | r(qi,I)={np.corrcoef(q, It)[0, 1]:+.3f} | "
        f"qbg median={np.median(qb):.2f}"
    )

# ---------------------------------------------------------------------------
header(
    "P9. Test 1: likelihood gain vs Wilson-prior penalty for moving qi -> I*"
)
t = pl.read_parquet(
    TEST_PARQUETS["Test1"],
    columns=[
        "refl_ids",
        "qi_mean",
        "qbg_mean",
        "qp_mean",
        "d",
        "image_id",
        "intensity.sum.value",
    ],
)
ids = t["refl_ids"].to_numpy().astype(int)
q = t["qi_mean"].to_numpy().astype(float)
qb = t["qbg_mean"].to_numpy().astype(float)
qp = np.stack(t["qp_mean"].to_list()).astype(float)
dd = t["d"].to_numpy().astype(float)
ii = t["image_id"].to_numpy().astype(int)
It = t["intensity.sum.value"].to_numpy().astype(float)
row_of = {int(rid): k for k, rid in enumerate(meta["refl_ids"].astype(int))}
y = counts[[row_of[r_] for r_ in ids]]
print(f"qp_mean row sums: min={qp.sum(1).min():.6f} max={qp.sum(1).max():.6f}")
wgt = 1.0 / (G_LIK * np.maximum(y, G_LIK))  # 1/sigma^2, wilson_loss.py:135-137


def nll(Iv):
    res = y - qb[:, None] - Iv[:, None] * qp
    return 0.5 * (wgt * res * res).sum(1)


Istar = np.maximum(
    (wgt * qp * (y - qb[:, None])).sum(1) / (wgt * qp * qp).sum(1), 0.0
)
pm = Gw[ii] * np.exp(-2 * Bw[ii] / (4 * dd * dd))
gain_med = float(np.median(g_refl))
for scale, label in (
    (1.0, "prior as fitted (photons)"),
    (gain_med, f"prior x{gain_med:.3f} (detector units)"),
):
    dNLL = nll(q) - nll(Istar)
    dKL = (Istar - q) / (pm * scale)  # Exp(1/mean) prior: cross-entropy term
    o = np.argsort(It)[::-1][:5]
    print(f"\n{label}")
    print(
        f"  {'cctbx I':>9} {'I*':>10} {'qi_mean':>8} {'prior mean':>11} {'NLL gain':>10} {'KL cost':>9}"
    )
    for k in o:
        print(
            f"  {It[k]:9.1f} {Istar[k]:10.1f} {q[k]:8.2f} {pm[k] * scale:11.2f} {dNLL[k]:10.1f} {dKL[k]:9.1f}"
        )
    print(
        f"  fraction of {len(q)} refls where NLL gain > KL cost: {np.mean(dNLL > dKL):.3f}"
    )
print("\nDone (read-only).")
