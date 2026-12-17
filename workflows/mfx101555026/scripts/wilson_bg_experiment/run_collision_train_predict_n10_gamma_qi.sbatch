#!/usr/bin/env bash
#SBATCH --account=lcls:prjlumine22
#SBATCH --partition=ampere
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --cpus-per-task=10
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=96G
#SBATCH --time=0-04:00
#SBATCH --job-name=collision_train_predict_n10_gamma_qi
#SBATCH --output=/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx/logs/collision_train_predict_n10_gamma_qi_%j.out
#SBATCH --error=/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx/logs/collision_train_predict_n10_gamma_qi_%j.err
#
# =============================================================================
# TEST 3 -- 10-FRAME COLLISION TRAIN + PREDICT, GAMMA qi SURROGATE,
#           FROZEN cctbx B/G (reverted to Test 1's frozen condition)
# =============================================================================
# Controlled follow-up to Test 1 (frozen B/G, FoldedNormal qi -- qi_mean
# collapsed, overall Pearson r=-0.2658 to -0.8317 depending on binning)
# and Test 2 (unfrozen B/G, FoldedNormal qi -- collapse got WORSE across
# every metric, while the actual B/G drift was confirmed NEGLIGIBLE:
# <0.3% relative change, <1% effect on the Wilson prior rate tau; see
# notes/n10_test2_bg_trainable_evidence_diagnosis.txt). Since Test 2
# ruled out "B/G frozen vs trainable" as the proximate cause, TEST 3
# isolates a DIFFERENT variable: whether the FoldedNormal qi surrogate
# itself -- specifically its Monte-Carlo-sampled (not closed-form) KL
# divergence to the Gamma Wilson prior p_i -- is contributing to the
# qi_mean collapse.
#
# The ONLY functional config change from Test 1 is:
#     surrogates.qi.name: foldednormal  ->  gamma
#     surrogates.qi.args: {eps, scale_min, in_features}
#                       -> {reparameterization: mean_fano, eps, k_min,
#                            in_features}
# wilson_bg_init remains "cctbx" and wilson_bg_trainable remains "false"
# -- IDENTICAL to Test 1's frozen-B/G condition (deliberately reverted
# from Test 2's "true"), so this is a clean A/B against Test 1
# specifically. Confirmed via diff against Test 1's config that no other
# functional (non-comment) line differs.
#
# Gamma is ALREADY the architecture's default qi surrogate
# (base_integrator.py:96-103, DEFAULT_SURROGATES) -- not a novel or
# experimental distribution. Verified via source inspection
# (gamma.py, base_integrator.py, wilson_loss.py, integrator_utils.py;
# see workflows/mfx101555026/configs/kevin_luis_debugging_questions_audit.txt
# Q7) that Gamma is architecturally interchangeable with FoldedNormal
# for qi via a pure YAML change (no source code changes anywhere), and
# that with qi as a Gamma instance (matching the Wilson prior p_i's
# type), kl_divergence(qi, p_i) (wilson_loss.py:310-313) hits PyTorch's
# registered EXACT closed-form Gamma-vs-Gamma KL on the first try --
# the noisy n_samples=8 MC-sampling fallback
# (_kl_divergence_with_mc_fallback, wilson_loss.py:24-56) is NEVER
# exercised, unlike with FoldedNormal (Test 1/Test 2) where it runs on
# every forward pass.
#
# Config under test (new file, not production, not Test 1/Test 2's file):
#   workflows/mfx101555026/configs/
#     mfx_chunked_sqrt_squareplus_collision_smoke_test_n10_gamma_qi.yaml
#
# Dataset (UNCHANGED from Test 1 and Test 2, read-only, already produced
# + verified by run_collision_smoke_test_n10.sbatch):
#   small_data_diagnostic/collision_shoeboxes_n10/chunks/
#     manifest.yaml                  (n_images == 10)
#     wilson_bg_running_sums.npy     (10 B/G pairs, 0/10 fallbacks, verified
#                                      -- same shared, read-only artifact
#                                      used by all three tests)
#
# Pipeline exercised (real code, real data, no mocks):
#   STEP 0  -- pre-flight: confirm chunk_dir, manifest.yaml, and
#              wilson_bg_running_sums.npy already exist and are correct.
#              Confirm this run's output dir does not already exist.
#              Confirm the config requests qi: gamma AND
#              wilson_bg_trainable: false (the exact Test-3 condition).
#              Read-only.
#   STEP 1  -- activate integrator-cuda-dev env.
#   STEP 2  -- integrator.train --config <gamma_qi n10 yaml>
#              --log-dir <new run dir>
#              --run-name collision_train_predict_n10_gamma_qi
#   STEP 3  -- locate the single LAST epoch checkpoint.
#   STEP 4  -- integrator.predict --run-dir <run dir> --ckpt <last epoch ckpt>
#   STEP 5  -- verify prediction output exists and sanity-check row count /
#              presence of image_id column.
#   STEP 6  -- (TEST-3-SPECIFIC) load the final checkpoint's state_dict
#              and the aggregated test_preds_all.parquet; print a Gamma-
#              surrogate-appropriate saturation diagnostic (the Gamma
#              analog of Test 1/Test 2's FoldedNormal half-normal-ratio
#              check: for Gamma(k, r), var/mean^2 == 1/k identically, so
#              k = mean^2/var is recoverable directly from qi_mean/qi_var
#              in the prediction parquet -- a collapsing/degenerate k
#              would be the Gamma-family signature analogous to the
#              FoldedNormal loc->0 collapse already documented for Test 1
#              and Test 2). Also prints the same summary statistics
#              (qi_mean distribution, qbg_mean distribution, Pearson r
#              vs intensity.sum.value overall and by resolution quartile)
#              used in the Test 1/Test 2 analyses, for direct comparison
#              without a separate manual step. Read-only on the
#              checkpoint and the prediction parquet; writes nothing.
#
# SAFETY
# ------
# Reads (never writes) from:
#   - workflows/mfx101555026/configs/
#       mfx_chunked_sqrt_squareplus_collision_smoke_test_n10_gamma_qi.yaml
#   - small_data_diagnostic/collision_shoeboxes_n10/chunks/        (n10 data,
#       already produced + verified by run_collision_smoke_test_n10.sbatch
#       -- IDENTICAL to Test 1 and Test 2, never modified by any test)
# Writes ONLY under a brand-new path (does NOT touch Test 1's or Test 2's
# run dirs):
#   - small_data_diagnostic/runs_n10/collision_train_predict_n10_gamma_qi/
#       (run_paths.yaml, config_log.yaml, files/checkpoints/*.ckpt,
#        files/artifacts/, predictions/epoch_*/pred.parquet,
#        predictions/test_preds_all.parquet)
# NEVER touches:
#   - mfx_shoebox_allruns_269_289_no275_024_rg101/        (production dataset)
#   - wilson_bg_experiment/chunks_sqrt_squareplus_fixed_image_id/
#   - any production wilson_bg_running_sums.npy
#   - any production config file
#   - small_data_diagnostic/collision_shoeboxes_n10/      (read-only: the n10
#       dataset + its B/G artifact are only ever read, never modified, by
#       any of the three tests)
#   - small_data_diagnostic/runs_n10/collision_train_predict_n10/
#       (Test 1's existing run dir -- untouched by this script)
#   - small_data_diagnostic/runs_n10/collision_train_predict_n10_bg_trainable/
#       (Test 2's existing run dir -- untouched by this script)
#
# =============================================================================

set -eo pipefail

echo "============================================================"
echo "Collision train+predict TEST 3 (n=10, qi: gamma, wilson_bg_trainable: false)"
echo "Host: $(hostname)"
echo "Started: $(date)"
echo "SLURM_JOB_ID: ${SLURM_JOB_ID:-<not running under slurm>}"
echo "Branch/commit under test: wilson-bg-physical-frame-experiment @ 50e2813"
echo "============================================================"

# -----------------------------------------------------------------------
# Fixed paths
# -----------------------------------------------------------------------
REPO=/sdf/home/t/thaoh/s3df_practice/integrator
BASE=/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx

CONFIG="$REPO/workflows/mfx101555026/configs/mfx_chunked_sqrt_squareplus_collision_smoke_test_n10_gamma_qi.yaml"
CHUNK_DIR="$BASE/small_data_diagnostic/collision_shoeboxes_n10/chunks"
WILSON_BG_PATH="$CHUNK_DIR/wilson_bg_running_sums.npy"

RUNS_DIR="$BASE/small_data_diagnostic/runs_n10"
RUN_NAME="collision_train_predict_n10_gamma_qi"
RUN_DIR="$RUNS_DIR/$RUN_NAME"

# Test 1 / Test 2's run dirs -- read-only reference, never written to by
# this script.
TEST1_RUN_DIR="$RUNS_DIR/collision_train_predict_n10"
TEST2_RUN_DIR="$RUNS_DIR/collision_train_predict_n10_bg_trainable"

LOG_DIR="$BASE/logs"
mkdir -p "$LOG_DIR"

echo "REPO:                      $REPO"
echo "CONFIG:                     $CONFIG"
echo "CHUNK_DIR (read-only):               $CHUNK_DIR"
echo "WILSON_BG_PATH (read-only):          $WILSON_BG_PATH"
echo "RUNS_DIR (new):                      $RUNS_DIR"
echo "RUN_DIR (new, this test):            $RUN_DIR"
echo "TEST1_RUN_DIR (reference only):       $TEST1_RUN_DIR"
echo "TEST2_RUN_DIR (reference only):       $TEST2_RUN_DIR"

# =========================================================================
# STEP 0 -- pre-flight checks (read-only)
# =========================================================================
echo ""
echo "=== STEP 0: pre-flight checks ==="

if [[ ! -f "$CONFIG" ]]; then
    echo "ERROR: config not found: $CONFIG"
    exit 1
fi

if [[ ! -f "$CHUNK_DIR/manifest.yaml" ]]; then
    echo "ERROR: manifest.yaml not found: $CHUNK_DIR/manifest.yaml"
    echo "This script expects run_collision_smoke_test_n10.sbatch to have"
    echo "already produced and verified the n10 chunk dataset."
    exit 1
fi

if [[ ! -f "$WILSON_BG_PATH" ]]; then
    echo "ERROR: wilson_bg_running_sums.npy not found: $WILSON_BG_PATH"
    echo "This script expects run_collision_smoke_test_n10.sbatch to have"
    echo "already fitted and verified the Wilson B/G artifact for this dataset."
    exit 1
fi

if [[ -e "$RUN_DIR" ]]; then
    echo "ERROR: run directory already exists, refusing to overwrite:"
    echo "  $RUN_DIR"
    echo "Remove or rename it before resubmitting, or change RUN_NAME above."
    exit 1
fi

# Explicit guard: never write into any production path.
case "$CHUNK_DIR" in
    *mfx_shoebox_allruns_269_289_no275_024_rg101*|*wilson_bg_experiment/chunks_sqrt_squareplus_fixed_image_id*)
        echo "ERROR: CHUNK_DIR points at a production path -- refusing to run."
        exit 1
        ;;
esac

# Confirm the config actually requests the exact Test-3 condition:
# qi surrogate is gamma AND wilson_bg_trainable is false (reverted to
# Test 1's frozen setting, NOT Test 2's). Fail loudly if the wrong file
# is ever substituted.
if ! grep -A2 '^\s*qi:\s*$' "$CONFIG" | grep -qE '^\s*name:\s*gamma\s*$'; then
    echo "ERROR: $CONFIG does not set surrogates.qi.name: gamma."
    echo "This script is specifically for Test 3 (Gamma qi surrogate); refusing to run."
    exit 1
fi

if ! grep -qE '^\s*wilson_bg_trainable:\s*false\s*$' "$CONFIG"; then
    echo "ERROR: $CONFIG does not set wilson_bg_trainable: false."
    echo "This script is specifically for Test 3, which reverts to Test 1's"
    echo "frozen-B/G condition; refusing to run."
    exit 1
fi

echo "Pre-flight checks PASSED (config requests qi: gamma and"
echo "wilson_bg_trainable: false; manifest.yaml and"
echo "wilson_bg_running_sums.npy present; run dir does not yet exist)."

# =========================================================================
# STEP 1 -- Activate integrator-cuda-dev env
# =========================================================================
echo ""
echo "=== STEP 1: activate integrator-cuda-dev environment ==="

export MAMBA_ROOT_PREFIX=/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/micromamba_root

eval "$(
  /sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/hewl_1118_tutorial/micromamba/bin/micromamba \
    shell hook --shell bash
)"

micromamba activate integrator-cuda-dev

unset PYTHONHOME
export PYTHONNOUSERSITE=1
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$REPO/src"
export PYTHONUNBUFFERED=1

cd "$REPO"

echo "python:              $(which python)"
echo "integrator.train:    $(which integrator.train)"
echo "integrator.predict:  $(which integrator.predict)"

echo "CUDA check:"
python - <<'PY'
import torch
print("torch.cuda.is_available():", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
PY

# =========================================================================
# STEP 2 -- integrator.train
# =========================================================================
echo ""
echo "=== STEP 2: integrator.train ==="
echo "Config: $CONFIG"
echo "Started: $(date)"

integrator.train \
  --config "$CONFIG" \
  --log-dir "$RUNS_DIR" \
  --run-name "$RUN_NAME"

echo "Training finished: $(date)"

if [[ ! -f "$RUN_DIR/run_paths.yaml" ]]; then
    echo "ERROR: expected run_paths.yaml not found: $RUN_DIR/run_paths.yaml"
    exit 1
fi

CKPT_DIR="$RUN_DIR/files/checkpoints"
if [[ ! -d "$CKPT_DIR" ]]; then
    echo "ERROR: expected checkpoints dir not found: $CKPT_DIR"
    exit 1
fi

echo "Checkpoints written:"
ls -la "$CKPT_DIR"

# =========================================================================
# STEP 3 -- locate the single LAST epoch checkpoint
# =========================================================================
echo ""
echo "=== STEP 3: locate last epoch checkpoint ==="

# Checkpoint filename format is "{epoch:04d}.ckpt" (e.g. "0024.ckpt"),
# per train.py's ModelCheckpoint(filename="{epoch:04d}") -- zero-padded,
# so a plain lexicographic sort already orders by epoch number correctly.
# Only consider real NNNN.ckpt files, not the last.ckpt symlink.
LAST_CKPT=$(find "$CKPT_DIR" -maxdepth 1 -type f -name "*.ckpt" ! -name "last.ckpt" \
    | sort | tail -n 1)

if [[ -z "$LAST_CKPT" ]]; then
    echo "ERROR: no epoch checkpoint files found under $CKPT_DIR"
    exit 1
fi

echo "Last epoch checkpoint: $LAST_CKPT"

# =========================================================================
# STEP 4 -- integrator.predict (final checkpoint ONLY)
# =========================================================================
echo ""
echo "=== STEP 4: integrator.predict (final checkpoint only) ==="
echo "Started: $(date)"

integrator.predict \
  --run-dir "$RUN_DIR" \
  --ckpt "$LAST_CKPT"

echo "Prediction finished: $(date)"

# =========================================================================
# STEP 5 -- verify prediction output
# =========================================================================
echo ""
echo "=== STEP 5: verify prediction output ==="

PRED_DIR="$RUN_DIR/predictions"
if [[ ! -d "$PRED_DIR" ]]; then
    echo "ERROR: expected predictions dir not found: $PRED_DIR"
    exit 1
fi

echo "Prediction output tree:"
find "$PRED_DIR" -maxdepth 2 || true

PRED_PARQUET=$(find "$PRED_DIR" -maxdepth 2 -type f -name "*.parquet" | head -n 1)
if [[ -z "$PRED_PARQUET" ]]; then
    echo "ERROR: no .parquet prediction file found under $PRED_DIR"
    exit 1
fi

echo "Found prediction parquet: $PRED_PARQUET"

python3 - "$PRED_PARQUET" <<'PY'
import sys

path = sys.argv[1]
try:
    import polars as pl
    df = pl.read_parquet(path)
    n_rows = df.height
    cols = df.columns
except ImportError:
    import pandas as pd
    df = pd.read_parquet(path)
    n_rows = len(df)
    cols = list(df.columns)

print(f"Prediction file: {path}")
print(f"n_rows: {n_rows}")
print(f"columns: {cols}")
assert "image_id" in cols, "image_id column missing from prediction output"
n_unique_image_id = len(set(df["image_id"].to_list() if hasattr(df["image_id"], "to_list") else df["image_id"]))
print(f"n_unique image_id values in predictions: {n_unique_image_id}  (expect <= 10)")
assert n_unique_image_id <= 10, f"expected at most 10 unique image_id, got {n_unique_image_id}"
print("CONFIRMED: prediction output contains image_id, consistent with the n10 dataset.")
PY

# =========================================================================
# STEP 6 -- (TEST-3-SPECIFIC) Gamma qi saturation diagnostic + summary
# stats, directly comparable to Test 1/Test 2's analyses
# =========================================================================
echo ""
echo "=== STEP 6: Gamma qi diagnostics (test-set aggregate, if present) ==="

TEST_PREDS_ALL="$PRED_DIR/test_preds_all.parquet"
if [[ ! -f "$TEST_PREDS_ALL" ]]; then
    echo "NOTE: $TEST_PREDS_ALL not found (predict.py may only aggregate"
    echo "test-set rows when a test split exists); falling back to the"
    echo "per-checkpoint prediction file found above."
    TEST_PREDS_ALL="$PRED_PARQUET"
fi

python3 - "$TEST_PREDS_ALL" <<'PY'
import sys

import numpy as np

path = sys.argv[1]

try:
    import polars as pl
    df = pl.read_parquet(path)
    get = lambda c: np.asarray(df[c].to_list(), dtype=np.float64)
except ImportError:
    import pandas as pd
    df = pd.read_parquet(path)
    get = lambda c: np.asarray(df[c].to_numpy(), dtype=np.float64)

qi_mean = get("qi_mean")
qi_var = get("qi_var")
qbg_mean = get("qbg_mean")
I = get("intensity.sum.value")
d = get("d")

n = len(qi_mean)
print(f"n rows: {n}")

def pearson(a, b):
    a = a - a.mean()
    b = b - b.mean()
    denom = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / denom) if denom > 0 else float("nan")

print()
print("--- qi_mean distribution ---")
print(f"min={qi_mean.min():.6g} median={np.median(qi_mean):.6g} "
      f"max={qi_mean.max():.6g} mean={qi_mean.mean():.6g} "
      f"std={qi_mean.std():.6g}")

print()
print("--- qi_var distribution ---")
print(f"min={qi_var.min():.6g} median={np.median(qi_var):.6g} "
      f"max={qi_var.max():.6g}")

print()
print("--- qbg_mean distribution (compare to Test 1 std=7.374, "
      "Test 2 std=0.094 -- a collapsed value here would reproduce "
      "Test 2's unexplained qbg collapse even with qi changed) ---")
print(f"min={qbg_mean.min():.6g} median={np.median(qbg_mean):.6g} "
      f"max={qbg_mean.max():.6g} std={qbg_mean.std():.6g}")

print()
print("--- GAMMA-FAMILY SATURATION DIAGNOSTIC ---")
print("For Gamma(k, r): var/mean^2 == 1/k identically (unlike FoldedNormal,")
print("where var/mean^2 approaches the half-normal constant (pi-2)/2~=0.571")
print("as loc->0). A collapsing/degenerate k (very small, i.e. ratio very")
print("LARGE) would be the Gamma-family analog of the FoldedNormal collapse")
print("already documented for Test 1 (ratio ~0.54) and Test 2 (ratio ~0.53).")
ratio = qi_var / (qi_mean ** 2)
k_implied = 1.0 / ratio
print(f"var/mean^2: min={ratio.min():.6g} median={np.median(ratio):.6g} "
      f"max={ratio.max():.6g}")
print(f"implied shape k = 1/ratio: min={k_implied.min():.6g} "
      f"median={np.median(k_implied):.6g} max={k_implied.max():.6g}")
print("(k_min floor in this config is 0.01 -- if k_implied clusters near")
print("that floor, qi has collapsed to a near-degenerate Gamma, the same")
print("qualitative failure mode as Test 1/Test 2's FoldedNormal collapse.)")

print()
print("--- Pearson r(qi_mean, intensity.sum.value) ---")
print(f"overall: {pearson(qi_mean, I):.4f}  "
      f"(Test 1: -0.2658 local file / -0.8317 reported overall; "
      f"Test 2: -0.8031)")

edges = np.quantile(d, np.linspace(0, 1, 5))
print()
print("by resolution quartile bin:")
for i in range(4):
    lo, hi = edges[i], edges[i + 1]
    m = (d >= lo) & (d <= hi) if i == 3 else (d >= lo) & (d < hi)
    r = pearson(qi_mean[m], I[m])
    print(f"  bin{i} d in [{lo:.3f},{hi:.3f}) n={int(m.sum())} r={r:.4f}  "
          f"(Test 1 bin3: -0.7830, Test 2 bin3: -0.9140)")

print()
print("--- outlier sensitivity (same methodology as Test 1/Test 2) ---")
for thr in [100, 500, 1000, I.max() + 1]:
    m = I < thr
    r = pearson(qi_mean[m], I[m])
    print(f"  Pearson (I<{thr:.0f}): {r:.4f}  n={int(m.sum())}")
PY

echo ""
echo "============================================================"
echo "TEST 3 (Gamma qi, frozen B/G) TRAIN+PREDICT COMPLETE -- ALL STEPS PASSED"
echo "Run dir:        $RUN_DIR"
echo "Last checkpoint: $LAST_CKPT"
echo "Prediction:      $PRED_PARQUET"
echo "Finished: $(date)"
echo "============================================================"
echo ""
echo "NEXT STEPS (manual, read-only):"
echo "  1. Compare STEP 6's printed statistics directly against:"
echo "     notes/n10_qi_mean_parquet_evidence_diagnosis.txt (Test 1)"
echo "     notes/n10_test2_bg_trainable_evidence_diagnosis.txt (Test 2)"
echo "  2. Check the final train/val ELBO printed by integrator.train"
echo "     above against Test 1 (train=3941.427, val=3844.763) and"
echo "     Test 2 (train=4176.597, val=4163.493)."
echo "  3. If qi_mean's dynamic range widened and/or the Pearson r moved"
echo "     toward 0 or positive, this implicates the FoldedNormal MC-KL"
echo "     noise (not B/G, already ruled out by Test 2) as a meaningful"
echo "     contributing mechanism. If the collapse persists similarly,"
echo "     this points toward the remaining architectural mechanisms"
echo "     (Mechanism 1: g=9.5 ADU observation-noise floor; Mechanism 2:"
echo "     no sqrt_squareplus inverse-transform) as dominant."
