#!/usr/bin/env bash
#SBATCH --account=lcls:prjlumine22
#SBATCH --partition=ampere
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --cpus-per-task=10
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=96G
#SBATCH --time=0-04:00
#SBATCH --job-name=collision_train_predict_n10_bg_trainable
#SBATCH --output=/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx/logs/collision_train_predict_n10_bg_trainable_%j.out
#SBATCH --error=/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx/logs/collision_train_predict_n10_bg_trainable_%j.err
#
# =============================================================================
# TEST 2 -- 10-FRAME COLLISION TRAIN + PREDICT, UNFROZEN cctbx B/G
# =============================================================================
# Controlled follow-up to Test 1
# (run_collision_train_predict_n10.sbatch), which validated the corrected
# image_id pipeline (commit 50e2813, branch
# wilson-bg-physical-frame-experiment) end to end through train+predict,
# but observed qi_mean collapse (near-constant, 8.3-11.3) and a strong
# NEGATIVE Pearson correlation with cctbx intensity.sum.value. See
# notes/n10_qi_mean_collapse_diagnosis.txt and
# notes/n10_qi_mean_parquet_evidence_diagnosis.txt for the full Test 1
# diagnosis: evidence pointed to the FROZEN Wilson B/G prior dominating
# the per-reflection likelihood and pulling qi's FoldedNormal posterior
# toward a near-constant half-normal attractor.
#
# TEST 2 isolates whether freezing B/G is the cause. The ONLY functional
# config change from Test 1 is:
#     loss.args.wilson_bg_trainable: false  ->  true
# wilson_bg_init remains "cctbx" -- B/G are still INITIALIZED from the
# same already-fitted, already-verified cctbx OLS values in
# wilson_bg_running_sums.npy, but are now allowed to receive gradient
# updates during training instead of being frozen immediately after
# initialization. Confirmed via diff against Test 1's config that no
# other functional (non-comment) line differs.
#
# Config under test (new file, not production, not Test 1's file):
#   workflows/mfx101555026/configs/
#     mfx_chunked_sqrt_squareplus_collision_smoke_test_n10_bg_trainable.yaml
#
# Dataset (UNCHANGED from Test 1, read-only, already produced + verified
# by run_collision_smoke_test_n10.sbatch):
#   small_data_diagnostic/collision_shoeboxes_n10/chunks/
#     manifest.yaml                  (n_images == 10)
#     wilson_bg_running_sums.npy     (10 B/G pairs, 0/10 fallbacks, verified
#                                      -- same INITIAL values as Test 1;
#                                      this file is read-only in BOTH tests)
#
# Pipeline exercised (real code, real data, no mocks):
#   STEP 0  -- pre-flight: confirm chunk_dir, manifest.yaml, and
#              wilson_bg_running_sums.npy already exist and are correct.
#              Confirm this run's output dir does not already exist.
#              Read-only.
#   STEP 1  -- activate integrator-cuda-dev env.
#   STEP 2  -- integrator.train --config <bg_trainable n10 yaml>
#              --log-dir <new run dir>
#              --run-name collision_train_predict_n10_bg_trainable
#   STEP 3  -- locate the single LAST epoch checkpoint.
#   STEP 4  -- integrator.predict --run-dir <run dir> --ckpt <last epoch ckpt>
#   STEP 5  -- verify prediction output exists and sanity-check row count /
#              presence of image_id column.
#   STEP 6  -- (TEST-2-SPECIFIC) load the final checkpoint's state_dict,
#              extract loss.raw_B_by_image.weight / raw_G_by_image.weight,
#              apply the SAME softplus(+b_min) / softplus() transform used
#              by MonochromaticWilsonLoss._get_image_B_G(), and compare
#              against the ORIGINAL wilson_bg_running_sums.npy B_array/
#              G_array (the shared initialization used by both Test 1 and
#              Test 2) to directly answer "did B/G actually change during
#              training?" -- read-only on the checkpoint and the n10
#              artifact; writes nothing.
#
# SAFETY
# ------
# Reads (never writes) from:
#   - workflows/mfx101555026/configs/
#       mfx_chunked_sqrt_squareplus_collision_smoke_test_n10_bg_trainable.yaml
#   - small_data_diagnostic/collision_shoeboxes_n10/chunks/        (n10 data,
#       already produced + verified by run_collision_smoke_test_n10.sbatch
#       -- IDENTICAL to Test 1, never modified by either test)
# Writes ONLY under a brand-new path (does NOT touch Test 1's run dir):
#   - small_data_diagnostic/runs_n10/collision_train_predict_n10_bg_trainable/
#       (run_paths.yaml, config_log.yaml, files/checkpoints/*.ckpt,
#        files/artifacts/, predictions/epoch_*/pred.parquet)
# NEVER touches:
#   - mfx_shoebox_allruns_269_289_no275_024_rg101/        (production dataset)
#   - wilson_bg_experiment/chunks_sqrt_squareplus_fixed_image_id/
#   - any production wilson_bg_running_sums.npy
#   - any production config file
#   - small_data_diagnostic/collision_shoeboxes_n10/      (read-only: the n10
#       dataset + its B/G artifact are only ever read, never modified, by
#       either Test 1 or Test 2)
#   - small_data_diagnostic/runs_n10/collision_train_predict_n10/
#       (Test 1's existing run dir -- untouched by this script)
#
# =============================================================================

set -eo pipefail

echo "============================================================"
echo "Collision train+predict TEST 2 (n=10, wilson_bg_trainable: true)"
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

CONFIG="$REPO/workflows/mfx101555026/configs/mfx_chunked_sqrt_squareplus_collision_smoke_test_n10_bg_trainable.yaml"
CHUNK_DIR="$BASE/small_data_diagnostic/collision_shoeboxes_n10/chunks"
WILSON_BG_PATH="$CHUNK_DIR/wilson_bg_running_sums.npy"

RUNS_DIR="$BASE/small_data_diagnostic/runs_n10"
RUN_NAME="collision_train_predict_n10_bg_trainable"
RUN_DIR="$RUNS_DIR/$RUN_NAME"

# Test 1's run dir -- read-only reference, never written to by this script.
TEST1_RUN_DIR="$RUNS_DIR/collision_train_predict_n10"

LOG_DIR="$BASE/logs"
mkdir -p "$LOG_DIR"

echo "REPO:              $REPO"
echo "CONFIG:             $CONFIG"
echo "CHUNK_DIR (read-only):          $CHUNK_DIR"
echo "WILSON_BG_PATH (read-only):     $WILSON_BG_PATH"
echo "RUNS_DIR (new):                 $RUNS_DIR"
echo "RUN_DIR (new, this test):       $RUN_DIR"
echo "TEST1_RUN_DIR (reference only):  $TEST1_RUN_DIR"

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

# Confirm the config actually requests wilson_bg_trainable: true, as the
# whole point of Test 2 -- fail loudly if someone edited the wrong file.
if ! grep -qE '^\s*wilson_bg_trainable:\s*true\s*$' "$CONFIG"; then
    echo "ERROR: $CONFIG does not set wilson_bg_trainable: true."
    echo "This script is specifically for Test 2 (unfrozen B/G); refusing to run."
    exit 1
fi

echo "Pre-flight checks PASSED (config requests wilson_bg_trainable: true;"
echo "manifest.yaml and wilson_bg_running_sums.npy present; run dir does not"
echo "yet exist)."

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
# STEP 6 -- (TEST-2-SPECIFIC) did B/G actually change during training?
# =========================================================================
echo ""
echo "=== STEP 6: compare final-checkpoint B/G against the original"
echo "    cctbx-fitted wilson_bg_running_sums.npy (shared init with Test 1) ==="

python3 - "$LAST_CKPT" "$WILSON_BG_PATH" <<'PY'
import sys

import numpy as np
import torch
import torch.nn.functional as F

ckpt_path = sys.argv[1]
wilson_bg_path = sys.argv[2]

# Original cctbx-fitted B/G -- the shared initialization used by BOTH
# Test 1 (frozen) and Test 2 (trainable). Read-only.
orig = np.load(wilson_bg_path, allow_pickle=True).item()
B_orig = np.asarray(orig["B_array"], dtype=np.float64)
G_orig = np.asarray(orig["G_array"], dtype=np.float64)
n_images = int(orig["n_images"])
print(f"Original cctbx B/G artifact: n_images={n_images}")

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

# Reproduce the EXACT transform used by
# MonochromaticWilsonLoss._get_image_B_G() (monochromatic_wilson_loss.py):
#   B = softplus(raw_B) + b_min
#   G = softplus(raw_G)
# b_min default is 0.0 (wilson_loss.py WilsonLoss.__init__, b_min: float
# = 0.0) and this n10 config does not override it, so b_min=0.0 is the
# exact value actually used by this run, not a fallback guess.
b_min = 0.0
B_final = (F.softplus(raw_B) + b_min).numpy()
G_final = F.softplus(raw_G).numpy()

if len(B_final) != n_images or len(G_final) != n_images:
    print(f"ERROR: length mismatch -- B_final={len(B_final)}, G_final={len(G_final)}, "
          f"n_images={n_images}")
    sys.exit(1)

print()
print(f"{'image_id':>8} {'B_orig':>10} {'B_final':>10} {'dB':>10}   "
      f"{'G_orig':>10} {'G_final':>10} {'dG':>10}")
any_changed = False
for i in range(n_images):
    dB = B_final[i] - B_orig[i]
    dG = G_final[i] - G_orig[i]
    changed = (abs(dB) > 1e-4) or (abs(dG) > 1e-4)
    any_changed = any_changed or changed
    flag = "  <-- CHANGED" if changed else ""
    print(f"{i:8d} {B_orig[i]:10.4f} {B_final[i]:10.4f} {dB:10.4f}   "
          f"{G_orig[i]:10.4f} {G_final[i]:10.4f} {dG:10.4f}{flag}")

print()
if any_changed:
    print("CONFIRMED: at least one image's B and/or G value changed during "
          "training (wilson_bg_trainable: true took effect).")
else:
    print("WARNING: no image's B/G value changed beyond 1e-4 tolerance. "
          "wilson_bg_trainable: true may not have taken effect as expected "
          "-- investigate before drawing conclusions about qi_mean behavior.")

# Save a small CSV-like text summary alongside nothing persistent -- this
# step only prints to the job log, it does not write any file.
PY

echo ""
echo "============================================================"
echo "TEST 2 (unfrozen cctbx B/G) TRAIN+PREDICT COMPLETE -- ALL STEPS PASSED"
echo "Run dir:        $RUN_DIR"
echo "Last checkpoint: $LAST_CKPT"
echo "Prediction:      $PRED_PARQUET"
echo "Finished: $(date)"
echo "============================================================"
echo ""
echo "NEXT STEPS (manual, read-only, same as Test 1's analysis):"
echo "  1. Inspect STEP 6 output above for whether B/G actually changed."
echo "  2. Load $RUN_DIR/predictions/*/*.parquet (or run predict.py's own"
echo "     test_preds_all.parquet aggregation) and compute:"
echo "       - qi_mean distribution (min/median/max, histogram,"
echo "         qi_var/qi_mean^2 ratio vs the pure half-normal constant"
echo "         (pi-2)/2 ~= 0.571)"
echo "       - Pearson r(qi_mean, intensity.sum.value), overall and by"
echo "         resolution quartile bin"
echo "       - Pearson r(qi_mean, qbg_mean) (Test 1: 0.897)"
echo "  3. Compare all of the above directly against Test 1's results in"
echo "     notes/n10_qi_mean_parquet_evidence_diagnosis.txt."
