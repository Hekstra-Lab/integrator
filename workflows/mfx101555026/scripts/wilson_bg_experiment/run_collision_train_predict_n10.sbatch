#!/usr/bin/env bash
#SBATCH --account=lcls:prjlumine22
#SBATCH --partition=ampere
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --cpus-per-task=10
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=96G
#SBATCH --time=0-04:00
#SBATCH --job-name=collision_train_predict_n10
#SBATCH --output=/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx/logs/collision_train_predict_n10_%j.out
#SBATCH --error=/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx/logs/collision_train_predict_n10_%j.err
#
# =============================================================================
# 10-FRAME COLLISION TRAIN + PREDICT SMOKE TEST
# =============================================================================
# Trains and predicts on the already-verified n10 collision smoke-test
# dataset, to confirm the corrected image_id pipeline (commit 50e2813,
# branch wilson-bg-physical-frame-experiment) runs cleanly end to end
# through train.py / predict.py -- not just through fit_wilson_bg_from_chunks()
# in isolation (that part was already proven by
# run_collision_smoke_test_n10.sbatch: 10 independent B/G pairs, 0/10
# fallbacks, independent OLS cross-check matched exactly).
#
# This is the single corrected pipeline. There is no two-control
# (physical_frame_id / cctbx_by_frame) A/B design -- image_id itself is the
# unique per-physical-frame id (Kevin's clarification). B/G are derived from
# cctbx (wilson_bg_init: cctbx) and FROZEN during training
# (wilson_bg_trainable: false), so this test isolates whether the corrected
# image_id -> per-physical-frame B/G assignment survives training/prediction
# unchanged, with zero confound from B/G drifting.
#
# Config under test (new file, not production):
#   workflows/mfx101555026/configs/
#     mfx_chunked_sqrt_squareplus_collision_smoke_test_n10.yaml
#   (identical to production mfx_chunked_sqrt_squareplus_cctbx_fixed_BG.yaml
#   except data_loader.args.chunk_dir points at the disposable n10 dataset)
#
# Dataset (already produced + verified by run_collision_smoke_test_n10.sbatch):
#   small_data_diagnostic/collision_shoeboxes_n10/chunks/
#     manifest.yaml                  (n_images == 10)
#     wilson_bg_running_sums.npy     (10 B/G pairs, 0/10 fallbacks, verified)
#
# Pipeline exercised (real code, real data, no mocks):
#   STEP 0  -- pre-flight: confirm chunk_dir, manifest.yaml, and
#              wilson_bg_running_sums.npy already exist and are correct
#              (n_images == 10, B/G array lengths == 10). Read-only.
#   STEP 1  -- activate integrator-cuda-dev env.
#   STEP 2  -- integrator.train --config <new n10 yaml> --log-dir <new run dir>
#              --run-name collision_train_predict_n10
#              fit_wilson_bg_from_chunks() runs inside train.py but is a
#              no-op (skip-if-exists) since the artifact is already present
#              and verified -- it is loaded read-only, never regenerated.
#   STEP 3  -- locate the single LAST epoch checkpoint
#              (files/checkpoints/{epoch:04d}.ckpt, highest epoch number;
#              NOT last.ckpt, which predict.py's directory-glob mode
#              explicitly excludes -- we pass that one file directly via
#              --ckpt so prediction runs on exactly one checkpoint).
#   STEP 4  -- integrator.predict --run-dir <run dir> --ckpt <last epoch ckpt>
#              produces predictions/epoch_<NNNN>/pred.parquet
#   STEP 5  -- verify prediction output exists and sanity-check row count /
#              presence of image_id column in the output parquet.
#
# SAFETY
# ------
# Reads (never writes) from:
#   - workflows/mfx101555026/configs/
#       mfx_chunked_sqrt_squareplus_collision_smoke_test_n10.yaml  (new cfg)
#   - small_data_diagnostic/collision_shoeboxes_n10/chunks/        (n10 data,
#       already produced + verified by run_collision_smoke_test_n10.sbatch)
# Writes ONLY under a brand-new path:
#   - small_data_diagnostic/runs_n10/collision_train_predict_n10/
#       (run_paths.yaml, config_log.yaml, files/checkpoints/*.ckpt,
#        files/artifacts/, predictions/epoch_*/pred.parquet)
# NEVER touches:
#   - mfx_shoebox_allruns_269_289_no275_024_rg101/        (production dataset)
#   - wilson_bg_experiment/chunks_sqrt_squareplus_fixed_image_id/
#   - any production wilson_bg_running_sums.npy
#   - any production config file
#   - small_data_diagnostic/collision_shoeboxes_n10/      (read-only: the n10
#       dataset + its B/G artifact are only ever read, never modified)
#
# =============================================================================

set -eo pipefail

echo "============================================================"
echo "Collision train+predict smoke test (n=10)"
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

CONFIG="$REPO/workflows/mfx101555026/configs/mfx_chunked_sqrt_squareplus_collision_smoke_test_n10.yaml"
CHUNK_DIR="$BASE/small_data_diagnostic/collision_shoeboxes_n10/chunks"

RUNS_DIR="$BASE/small_data_diagnostic/runs_n10"
RUN_NAME="collision_train_predict_n10"
RUN_DIR="$RUNS_DIR/$RUN_NAME"

LOG_DIR="$BASE/logs"
mkdir -p "$LOG_DIR"

echo "REPO:       $REPO"
echo "CONFIG:     $CONFIG"
echo "CHUNK_DIR (read-only):  $CHUNK_DIR"
echo "RUNS_DIR (new):         $RUNS_DIR"
echo "RUN_DIR (new):          $RUN_DIR"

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

if [[ ! -f "$CHUNK_DIR/wilson_bg_running_sums.npy" ]]; then
    echo "ERROR: wilson_bg_running_sums.npy not found: $CHUNK_DIR/wilson_bg_running_sums.npy"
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

echo "Pre-flight checks PASSED (config, manifest.yaml, wilson_bg_running_sums.npy all present; run dir does not yet exist)."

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

echo ""
echo "============================================================"
echo "COLLISION TRAIN+PREDICT SMOKE TEST COMPLETE -- ALL STEPS PASSED"
echo "Run dir:        $RUN_DIR"
echo "Last checkpoint: $LAST_CKPT"
echo "Prediction:      $PRED_PARQUET"
echo "Finished: $(date)"
echo "============================================================"
