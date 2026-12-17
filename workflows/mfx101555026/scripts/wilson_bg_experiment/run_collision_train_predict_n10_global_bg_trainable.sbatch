#!/usr/bin/env bash
#SBATCH --account=lcls:prjlumine22
#SBATCH --partition=ampere
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --cpus-per-task=10
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=96G
#SBATCH --time=0-04:00
#SBATCH --job-name=collision_train_predict_n10_global_bg_trainable
#SBATCH --output=/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx/logs/collision_train_predict_n10_global_bg_trainable_%j.out
#SBATCH --error=/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx/logs/collision_train_predict_n10_global_bg_trainable_%j.err
#
# =============================================================================
# TEST 4 -- 10-FRAME COLLISION TRAIN + PREDICT, GLOBAL-CONSTANT B/G INIT
#           (B=20, G=1000 for EVERY image), TRAINABLE, FoldedNormal qi
# =============================================================================
# Controlled comparison against TEST 2
# (run_collision_train_predict_n10_bg_trainable.sbatch, cctbx-fit B/G,
# TRAINABLE, FoldedNormal qi -- collapse got WORSE than Test 1, B/G
# barely moved <0.3% relative, worst ELBO of the series). Test 2 and
# Test 4 BOTH have wilson_bg_trainable: true, so this is the clean,
# single-variable A/B: the ONLY functional config difference between
# Test 2 and Test 4 is loss.args.wilson_bg_init:
#     Test 2:  wilson_bg_init: cctbx   (per-image cctbx-fit B/G values)
#     Test 4:  wilson_bg_init: null    (same scalar B=20, G=1000 for
#                                        EVERY image)
# This isolates whether the CCTBX-DERIVED PER-IMAGE INITIALIZATION
# ITSELF (as opposed to trainability, which is held constant at "true"
# in both tests) is contributing to the qi_mean collapse observed in
# Test 1 (run_collision_train_predict_n10.sbatch, cctbx-fit B/G, frozen,
# FoldedNormal qi -- collapsed, best ELBO of the series) and Test 3
# (run_collision_train_predict_n10_gamma_qi.sbatch, cctbx-fit B/G,
# frozen, GAMMA qi -- partial improvement on some metrics, still
# collapsed, ELBO between Test 1 and Test 2).
#
# NOTE: Test 4 vs Test 1 is NOT a clean A/B -- two variables differ
# simultaneously (wilson_bg_init AND wilson_bg_trainable). Test 1 is
# included above only as background context on the original collapse;
# Test 2 is the correct, single-variable baseline for Test 4.
#
# This test REMOVES the cctbx-derived per-image differentiation
# entirely and starts every image from the SAME scalar initialization
# (B=20, G=1000), while allowing those per-image embeddings to learn
# freely from the data via gradient descent -- same as Test 2's
# trainability setting, just a different starting point.
#
# qi surrogate is foldednormal (NOT Test 3's gamma), matching Test 2 --
# this test isolates ONLY the B/G-initialization-source variable,
# independent of the already-tested qi-surrogate-family variable
# (Test 3).
#
# Config under test (new file, not production, not Test 1/2/3's file):
#   workflows/mfx101555026/configs/
#     mfx_chunked_sqrt_squareplus_collision_smoke_test_n10_global_bg_trainable.yaml
#
# Dataset (UNCHANGED from Tests 1-3, read-only, already produced +
# verified by run_collision_smoke_test_n10.sbatch):
#   small_data_diagnostic/collision_shoeboxes_n10/chunks/
#     manifest.yaml                  (n_images == 10)
#
# NOTE on wilson_bg_running_sums.npy: with wilson_bg_init: null, this
# test does NOT read the cctbx-fit B/G artifact at all -- the
# "cctbx" string check in factory_utils.py gates that whole
# file-loading/override block, and wilson_bg_init: null skips it
# entirely (confirmed via src/integrator/utils/factory_utils.py and
# monochromatic_wilson_loss.py). The file may still exist in chunk_dir
# (shared, read-only, from Tests 1-3) but is simply ignored here, so
# this script does NOT require it to be present.
#
# Pipeline exercised (real code, real data, no mocks):
#   STEP 0  -- pre-flight: confirm chunk_dir and manifest.yaml already
#              exist and are correct. Confirm this run's output dir does
#              not already exist. Confirm the config requests
#              wilson_bg_init: null AND wilson_bg_trainable: true (the
#              exact Test-4 condition). Read-only.
#   STEP 1  -- activate integrator-cuda-dev env.
#   STEP 2  -- integrator.train --config <global_bg_trainable n10 yaml>
#              --log-dir <new run dir>
#              --run-name collision_train_predict_n10_global_bg_trainable
#   STEP 3  -- locate the single LAST epoch checkpoint.
#   STEP 4  -- integrator.predict --run-dir <run dir> --ckpt <last epoch ckpt>
#   STEP 5  -- verify prediction output exists and sanity-check row count /
#              presence of image_id column.
#   STEP 6  -- (TEST-4-SPECIFIC) load the final checkpoint's state_dict,
#              extract loss.raw_B_by_image.weight / raw_G_by_image.weight,
#              apply the SAME softplus(+b_min) / softplus() transform used
#              by MonochromaticWilsonLoss._get_image_B_G(), and compare
#              against the GLOBAL-CONSTANT INITIAL values (B=20.0,
#              G=1000.0, identical for every image_id -- see
#              init_log_B / init_log_G in the config, verified
#              numerically to be exact to floating-point precision via
#              softplus saturating to the identity for large positive
#              inputs) to directly answer "did B/G actually learn
#              per-image differentiation purely from gradients, starting
#              from a shared scalar, during training?" -- read-only on
#              the checkpoint; writes nothing.
#
# SAFETY
# ------
# Reads (never writes) from:
#   - workflows/mfx101555026/configs/
#       mfx_chunked_sqrt_squareplus_collision_smoke_test_n10_global_bg_trainable.yaml
#   - small_data_diagnostic/collision_shoeboxes_n10/chunks/        (n10 data,
#       already produced + verified by run_collision_smoke_test_n10.sbatch
#       -- IDENTICAL to Tests 1-3, never modified by any of them)
# Writes ONLY under a brand-new path (does NOT touch Tests 1-3's run dirs):
#   - small_data_diagnostic/runs_n10/collision_train_predict_n10_global_bg_trainable/
#       (run_paths.yaml, config_log.yaml, files/checkpoints/*.ckpt,
#        files/artifacts/, predictions/epoch_*/pred.parquet)
# NEVER touches:
#   - mfx_shoebox_allruns_269_289_no275_024_rg101/        (production dataset)
#   - wilson_bg_experiment/chunks_sqrt_squareplus_fixed_image_id/
#   - any production wilson_bg_running_sums.npy
#   - any production config file
#   - small_data_diagnostic/collision_shoeboxes_n10/      (read-only: the n10
#       dataset is only ever read, never modified, by any of Tests 1-4)
#   - small_data_diagnostic/runs_n10/collision_train_predict_n10/
#       (Test 1's existing run dir -- untouched by this script)
#   - small_data_diagnostic/runs_n10/collision_train_predict_n10_bg_trainable/
#       (Test 2's existing run dir -- untouched by this script)
#   - small_data_diagnostic/runs_n10/collision_train_predict_n10_gamma_qi/
#       (Test 3's existing run dir -- untouched by this script)
#
# =============================================================================

set -eo pipefail

echo "============================================================"
echo "Collision train+predict TEST 4 (n=10, global-constant B/G init, trainable)"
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

CONFIG="$REPO/workflows/mfx101555026/configs/mfx_chunked_sqrt_squareplus_collision_smoke_test_n10_global_bg_trainable.yaml"
CHUNK_DIR="$BASE/small_data_diagnostic/collision_shoeboxes_n10/chunks"

RUNS_DIR="$BASE/small_data_diagnostic/runs_n10"
RUN_NAME="collision_train_predict_n10_global_bg_trainable"
RUN_DIR="$RUNS_DIR/$RUN_NAME"

# Prior tests' run dirs -- read-only reference, never written to by this script.
TEST1_RUN_DIR="$RUNS_DIR/collision_train_predict_n10"
TEST2_RUN_DIR="$RUNS_DIR/collision_train_predict_n10_bg_trainable"
TEST3_RUN_DIR="$RUNS_DIR/collision_train_predict_n10_gamma_qi"

LOG_DIR="$BASE/logs"
mkdir -p "$LOG_DIR"

echo "REPO:              $REPO"
echo "CONFIG:             $CONFIG"
echo "CHUNK_DIR (read-only):          $CHUNK_DIR"
echo "RUNS_DIR (new):                 $RUNS_DIR"
echo "RUN_DIR (new, this test):       $RUN_DIR"
echo "TEST1_RUN_DIR (reference only):  $TEST1_RUN_DIR"
echo "TEST2_RUN_DIR (reference only):  $TEST2_RUN_DIR"
echo "TEST3_RUN_DIR (reference only):  $TEST3_RUN_DIR"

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

# Confirm the config actually requests wilson_bg_init: null AND
# wilson_bg_trainable: true, as the whole point of Test 4 -- fail loudly
# if someone edited the wrong file.
if ! grep -qE '^\s*wilson_bg_init:\s*null\s*$' "$CONFIG"; then
    echo "ERROR: $CONFIG does not set wilson_bg_init: null."
    echo "This script is specifically for Test 4 (global-constant B/G init);"
    echo "refusing to run."
    exit 1
fi

if ! grep -qE '^\s*wilson_bg_trainable:\s*true\s*$' "$CONFIG"; then
    echo "ERROR: $CONFIG does not set wilson_bg_trainable: true."
    echo "This script is specifically for Test 4 (trainable from a shared"
    echo "global-constant init); refusing to run."
    exit 1
fi

if ! grep -qE '^\s*name:\s*foldednormal\s*$' "$CONFIG"; then
    echo "ERROR: $CONFIG does not set surrogates.qi.name: foldednormal."
    echo "Test 4 isolates ONLY the B/G-initialization-source variable, so qi"
    echo "must remain Test 1's foldednormal; refusing to run."
    exit 1
fi

echo "Pre-flight checks PASSED (config requests wilson_bg_init: null,"
echo "wilson_bg_trainable: true, qi: foldednormal; manifest.yaml present;"
echo "run dir does not yet exist)."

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
# STEP 6 -- (TEST-4-SPECIFIC) did B/G learn per-image differentiation
#           purely from gradients, starting from the shared global
#           constant (B=20, G=1000) for every image?
# =========================================================================
echo ""
echo "=== STEP 6: compare final-checkpoint B/G against the shared"
echo "    global-constant initialization (B=20.0, G=1000.0 for EVERY image,"
echo "    not a per-image cctbx fit -- unlike Tests 1-3) ==="

python3 - "$LAST_CKPT" <<'PY'
import sys

import torch
import torch.nn.functional as F

ckpt_path = sys.argv[1]

# Shared global-constant initialization used by every image_id in this
# test (loss.args.init_log_B / init_log_G in the config). Verified
# numerically that softplus(20.0)=20.0 and softplus(1000.0)=1000.0 to
# within floating-point precision -- softplus saturates to the identity
# for large positive inputs -- so these are the EXACT effective B/G
# values every image starts from at epoch 0, with b_min=0.0 (unoverridden
# default, same as Tests 1-3).
INIT_LOG_B = 20.0
INIT_LOG_G = 1000.0
b_min = 0.0
B_init = F.softplus(torch.tensor(INIT_LOG_B, dtype=torch.float64)).item() + b_min
G_init = F.softplus(torch.tensor(INIT_LOG_G, dtype=torch.float64)).item()
print(f"Shared global-constant init (every image_id): B_init={B_init:.4f}, "
      f"G_init={G_init:.4f}")

ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
state_dict = ckpt["state_dict"] if "state_dict" in ckpt else ckpt

raw_B_key = None
raw_G_key = None
for k in state_dict:
    if k.endswith("raw_B_by_image.weight"):
        raw_B_key = k
    if k.endswith("raw_G_by_image.weight"):
        raw_G_key = k

if raw_B_key is None or raw_G_key is None:
    print("ERROR: could not find raw_B_by_image.weight / raw_G_by_image.weight")
    print("in checkpoint state_dict. Keys containing 'raw_':")
    for k in state_dict:
        if "raw_" in k:
            print(" ", k)
    sys.exit(1)

print(f"Found keys: {raw_B_key}, {raw_G_key}")

raw_B = state_dict[raw_B_key].squeeze(-1).double()
raw_G = state_dict[raw_G_key].squeeze(-1).double()

n_images = raw_B.shape[0]

# Reproduce the EXACT transform used by
# MonochromaticWilsonLoss._get_image_B_G() (monochromatic_wilson_loss.py):
#   B = softplus(raw_B) + b_min
#   G = softplus(raw_G)
B_final = (F.softplus(raw_B) + b_min).numpy()
G_final = F.softplus(raw_G).numpy()

print()
print(f"{'image_id':>8} {'B_init':>10} {'B_final':>10} {'dB':>10}   "
      f"{'G_init':>10} {'G_final':>10} {'dG':>10}")
any_changed = False
any_differentiated = False
for i in range(n_images):
    dB = B_final[i] - B_init
    dG = G_final[i] - G_init
    changed = (abs(dB) > 1e-4) or (abs(dG) > 1e-4)
    any_changed = any_changed or changed
    flag = "  <-- CHANGED" if changed else ""
    print(f"{i:8d} {B_init:10.4f} {B_final[i]:10.4f} {dB:10.4f}   "
          f"{G_init:10.4f} {G_final[i]:10.4f} {dG:10.4f}{flag}")

# Per-image differentiation: did the final B or G values spread apart
# from each other (not just move away from the shared init)?
B_spread = float(B_final.max() - B_final.min())
G_spread = float(G_final.max() - G_final.min())
print()
print(f"Per-image spread at final checkpoint: B_spread={B_spread:.4f}, "
      f"G_spread={G_spread:.4f}")

print()
if any_changed:
    print("CONFIRMED: at least one image's B and/or G value changed away "
          "from the shared global-constant init during training "
          "(wilson_bg_trainable: true took effect).")
else:
    print("WARNING: no image's B/G value changed beyond 1e-4 tolerance from "
          "the shared init. wilson_bg_trainable: true may not have taken "
          "effect as expected -- investigate before drawing conclusions "
          "about qi_mean behavior.")

if B_spread > 1e-4 or G_spread > 1e-4:
    print("CONFIRMED: per-image B/G differentiation emerged purely from "
          "gradient descent (no cctbx information was ever injected).")
else:
    print("WARNING: final B/G values show negligible per-image spread -- "
          "images did not differentiate from each other even though they "
          "started identical and were trainable.")
PY

echo ""
echo "============================================================"
echo "TEST 4 (global-constant B/G init, trainable) TRAIN+PREDICT COMPLETE"
echo "-- ALL STEPS PASSED"
echo "Run dir:        $RUN_DIR"
echo "Last checkpoint: $LAST_CKPT"
echo "Prediction:      $PRED_PARQUET"
echo "Finished: $(date)"
echo "============================================================"
echo ""
echo "NEXT STEPS (manual, read-only, same as Tests 1-3's analysis):"
echo "  1. Inspect STEP 6 output above for whether B/G actually moved away"
echo "     from the shared init AND differentiated across images."
echo "  2. Load $RUN_DIR/predictions/*/*.parquet (or run predict.py's own"
echo "     test_preds_all.parquet aggregation) and compute:"
echo "       - qi_mean distribution (min/median/max, histogram,"
echo "         qi_var/qi_mean^2 ratio vs the pure half-normal constant"
echo "         (pi-2)/2 ~= 0.571)"
echo "       - Pearson r(qi_mean, intensity.sum.value), overall and by"
echo "         resolution quartile bin"
echo "       - Pearson r(qi_mean, qbg_mean)"
echo "  3. PRIMARY comparison: Test 2 (same wilson_bg_trainable: true,"
echo "     only wilson_bg_init differs: cctbx vs null) -- see"
echo "     notes/n10_test2_bg_trainable_evidence_diagnosis.txt. Secondary"
echo "     reference only: Tests 1 and 3 (both frozen B/G, so NOT a"
echo "     single-variable A/B against Test 4) -- see"
echo "     notes/n10_qi_mean_parquet_evidence_diagnosis.txt and"
echo "     notes/n10_test3_gamma_qi_evidence_diagnosis.txt."
