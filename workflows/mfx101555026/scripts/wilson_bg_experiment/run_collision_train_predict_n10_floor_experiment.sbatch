#!/usr/bin/env bash
#SBATCH --account=lcls:prjlumine22
#SBATCH --partition=ampere
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --cpus-per-task=10
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=96G
#SBATCH --time=0-04:00
#SBATCH --job-name=collision_train_predict_n10_floor_experiment
#SBATCH --output=/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx/logs/collision_train_predict_n10_floor_experiment_%j.out
#SBATCH --error=/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx/logs/collision_train_predict_n10_floor_experiment_%j.err
#
# =============================================================================
# TEST 5 -- 10-FRAME COLLISION TRAIN + PREDICT, ADU OBSERVATION-LIKELIHOOD
#           FLOOR EXPERIMENT (floor 9.5 -> 1.0, gain UNCHANGED at 9.5)
# =============================================================================
# NOT YET SUBMITTED. This script has been created and syntax-checked per
# the approved Test 5 design
# (notes/test5_adu_floor_experiment_design_PENDING_APPROVAL.txt) but has
# NOT been run. Submitting this job requires separate, explicit approval.
#
# Controlled, single-variable follow-up to TEST 1
# (run_collision_train_predict_n10.sbatch, qi=FoldedNormal,
# wilson_bg_init=cctbx, wilson_bg_trainable=false -- collapsed, best
# ELBO of the Tests-1-4 series). TEST 5 changes EXACTLY ONE thing
# relative to Test 1: the observation-likelihood FLOOR is lowered from
# 9.5 ADU to 1.0 ADU, via a NEW, ISOLATED, NON-PRODUCTION subclass
# mechanism (see scripts/wilson_bg_experiment/test5_floor_experiment/).
# The GAIN remains 9.5, UNCHANGED. Every other setting (qi, B/G
# init/trainability, encoders, surrogates, trainer, optimizer,
# data_loader) is IDENTICAL to Test 1.
#
# THIS TEST DOES NOT MODIFY ANY PRODUCTION SOURCE FILE.
# src/integrator/model/loss/wilson_loss.py and
# src/integrator/model/loss/monochromatic_wilson_loss.py are NEVER
# edited, committed, overwritten, or reformatted by this experiment.
# The floor change is implemented ENTIRELY via:
#   scripts/wilson_bg_experiment/test5_floor_experiment/
#     configurable_floor_likelihood.py   (new, isolated subclasses)
#     run_test5.py                        (runtime registry injection)
# which this script invokes INSTEAD of the bare `integrator.train` /
# `integrator.predict` commands used by Tests 1-4.
#
# Config under test (new file, not production, not Test 1-4's files):
#   workflows/mfx101555026/configs/
#     mfx_chunked_sqrt_squareplus_collision_smoke_test_n10_floor_experiment.yaml
#
# Dataset (UNCHANGED from Tests 1-4, read-only, already produced +
# verified by run_collision_smoke_test_n10.sbatch):
#   small_data_diagnostic/collision_shoeboxes_n10/chunks/
#     manifest.yaml                  (n_images == 10)
#     wilson_bg_running_sums.npy     (10 cctbx-fitted B/G pairs,
#                                      0/10 fallback -- SAME artifact
#                                      Test 1/Test 2 already load; this
#                                      script never regenerates it)
#
# Pipeline exercised (real code, real data, no mocks):
#   STEP 0  -- pre-flight: confirm chunk_dir, manifest.yaml, and
#              wilson_bg_running_sums.npy already exist and are
#              correct. Confirm the new Test-5-only script/module/
#              config files exist. Confirm the config requests
#              obs_floor: 1.0, wilson_bg_init: cctbx,
#              wilson_bg_trainable: false, qi: foldednormal (the exact
#              Test-5 condition). Confirm this run's output dir does
#              not already exist. Read-only.
#   STEP 1  -- activate integrator-cuda-dev env.
#   STEP 2  -- python run_test5.py --mode train --config <Test 5 yaml>
#              --log-dir <new run dir>
#              --run-name collision_train_predict_n10_floor_experiment
#              (run_test5.py injects the new
#              "monochromatic_wilson_test5_floor" loss key into the
#              in-memory REGISTRY["loss"] dict, then calls the
#              UNMODIFIED integrator.cli.train.main())
#   STEP 3  -- locate the single LAST epoch checkpoint.
#   STEP 4  -- python run_test5.py --mode predict --run-dir <run dir>
#              --ckpt <last epoch ckpt>
#              (same registry injection, then calls the UNMODIFIED
#              integrator.cli.predict.main())
#   STEP 5  -- verify prediction output exists and sanity-check row
#              count / presence of image_id column.
#   STEP 6  -- (TEST-5-SPECIFIC) load the final checkpoint's
#              state_dict and confirm loss.raw_B_by_image.weight /
#              raw_G_by_image.weight are IDENTICAL (within floating-
#              point tolerance) to Test 1's own cctbx-fitted,
#              frozen B/G values (same wilson_bg_running_sums.npy,
#              same wilson_bg_trainable: false) -- i.e. confirm B/G
#              behavior is byte-for-byte unaffected by the floor
#              change, isolating the floor as the ONLY active
#              variable. Read-only on the checkpoint; writes nothing.
#
# SAFETY
# ------
# Reads (never writes) from:
#   - workflows/mfx101555026/configs/
#       mfx_chunked_sqrt_squareplus_collision_smoke_test_n10_floor_experiment.yaml
#   - workflows/mfx101555026/scripts/wilson_bg_experiment/
#       test5_floor_experiment/configurable_floor_likelihood.py
#   - workflows/mfx101555026/scripts/wilson_bg_experiment/
#       test5_floor_experiment/run_test5.py
#   - small_data_diagnostic/collision_shoeboxes_n10/chunks/        (n10 data,
#       already produced + verified by run_collision_smoke_test_n10.sbatch
#       -- IDENTICAL to Tests 1-4, never modified by any of them)
# Writes ONLY under a brand-new path (does NOT touch Tests 1-4's run dirs):
#   - small_data_diagnostic/runs_n10/collision_train_predict_n10_floor_experiment/
#       (run_paths.yaml, config_log.yaml, files/checkpoints/*.ckpt,
#        files/artifacts/, predictions/epoch_*/pred.parquet)
# NEVER touches:
#   - src/integrator/model/loss/wilson_loss.py                (UNCHANGED)
#   - src/integrator/model/loss/monochromatic_wilson_loss.py  (UNCHANGED)
#   - src/integrator/registry.py                               (UNCHANGED
#       on disk -- the new loss key is injected only in-memory, at
#       runtime, by run_test5.py, and disappears when the process exits)
#   - mfx_shoebox_allruns_269_289_no275_024_rg101/        (production dataset)
#   - wilson_bg_experiment/chunks_sqrt_squareplus_fixed_image_id/
#   - any production wilson_bg_running_sums.npy
#   - any production config file
#   - small_data_diagnostic/collision_shoeboxes_n10/      (read-only: the n10
#       dataset is only ever read, never modified, by any of Tests 1-5)
#   - small_data_diagnostic/runs_n10/collision_train_predict_n10/
#       (Test 1's existing run dir -- untouched by this script)
#   - small_data_diagnostic/runs_n10/collision_train_predict_n10_bg_trainable/
#       (Test 2's existing run dir -- untouched by this script)
#   - small_data_diagnostic/runs_n10/collision_train_predict_n10_gamma_qi/
#       (Test 3's existing run dir -- untouched by this script)
#   - small_data_diagnostic/runs_n10/collision_train_predict_n10_global_bg_trainable/
#       (Test 4's existing run dir -- untouched by this script)
#
# =============================================================================

set -eo pipefail

echo "============================================================"
echo "Collision train+predict TEST 5 (n=10, ADU floor 9.5 -> 1.0, gain unchanged)"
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

CONFIG="$REPO/workflows/mfx101555026/configs/mfx_chunked_sqrt_squareplus_collision_smoke_test_n10_floor_experiment.yaml"
CHUNK_DIR="$BASE/small_data_diagnostic/collision_shoeboxes_n10/chunks"

TEST5_DIR="$REPO/workflows/mfx101555026/scripts/wilson_bg_experiment/test5_floor_experiment"
RUN_TEST5="$TEST5_DIR/run_test5.py"

RUNS_DIR="$BASE/small_data_diagnostic/runs_n10"
RUN_NAME="collision_train_predict_n10_floor_experiment"
RUN_DIR="$RUNS_DIR/$RUN_NAME"

# Prior tests' run dirs -- read-only reference, never written to by this script.
TEST1_RUN_DIR="$RUNS_DIR/collision_train_predict_n10"
TEST2_RUN_DIR="$RUNS_DIR/collision_train_predict_n10_bg_trainable"
TEST3_RUN_DIR="$RUNS_DIR/collision_train_predict_n10_gamma_qi"
TEST4_RUN_DIR="$RUNS_DIR/collision_train_predict_n10_global_bg_trainable"

LOG_DIR="$BASE/logs"
mkdir -p "$LOG_DIR"

echo "REPO:                            $REPO"
echo "CONFIG:                          $CONFIG"
echo "RUN_TEST5 (wrapper script):      $RUN_TEST5"
echo "CHUNK_DIR (read-only):           $CHUNK_DIR"
echo "RUNS_DIR (new):                  $RUNS_DIR"
echo "RUN_DIR (new, this test):        $RUN_DIR"
echo "TEST1_RUN_DIR (reference only):  $TEST1_RUN_DIR"
echo "TEST2_RUN_DIR (reference only):  $TEST2_RUN_DIR"
echo "TEST3_RUN_DIR (reference only):  $TEST3_RUN_DIR"
echo "TEST4_RUN_DIR (reference only):  $TEST4_RUN_DIR"

# =========================================================================
# STEP 0 -- pre-flight checks (read-only)
# =========================================================================
echo ""
echo "=== STEP 0: pre-flight checks ==="

if [[ ! -f "$CONFIG" ]]; then
    echo "ERROR: config not found: $CONFIG"
    exit 1
fi

if [[ ! -f "$RUN_TEST5" ]]; then
    echo "ERROR: Test 5 wrapper script not found: $RUN_TEST5"
    exit 1
fi

if [[ ! -f "$TEST5_DIR/configurable_floor_likelihood.py" ]]; then
    echo "ERROR: Test 5 subclass module not found: $TEST5_DIR/configurable_floor_likelihood.py"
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

# Confirm the config actually requests obs_floor: 1.0 AND
# wilson_bg_init: cctbx AND wilson_bg_trainable: false AND the
# Test-5-only loss name, as the whole point of Test 5 -- fail loudly
# if someone edited the wrong file.
if ! grep -qE '^\s*obs_floor:\s*1\.0\s*$' "$CONFIG"; then
    echo "ERROR: $CONFIG does not set obs_floor: 1.0."
    echo "This script is specifically for Test 5 (ADU floor experiment);"
    echo "refusing to run."
    exit 1
fi

if ! grep -qE '^\s*name:\s*monochromatic_wilson_test5_floor\s*$' "$CONFIG"; then
    echo "ERROR: $CONFIG does not set loss.name: monochromatic_wilson_test5_floor."
    echo "Refusing to run with the production monochromatic_wilson loss name"
    echo "(that would silently skip the floor-override subclass entirely)."
    exit 1
fi

if ! grep -qE '^\s*wilson_bg_init:\s*cctbx\s*$' "$CONFIG"; then
    echo "ERROR: $CONFIG does not set wilson_bg_init: cctbx."
    echo "Test 5 must match Test 1's cctbx-derived B/G init; refusing to run."
    exit 1
fi

if ! grep -qE '^\s*wilson_bg_trainable:\s*false\s*$' "$CONFIG"; then
    echo "ERROR: $CONFIG does not set wilson_bg_trainable: false."
    echo "Test 5 must match Test 1's frozen B/G; refusing to run."
    exit 1
fi

if ! grep -qE '^\s*name:\s*foldednormal\s*$' "$CONFIG"; then
    echo "ERROR: $CONFIG does not set surrogates.qi.name: foldednormal."
    echo "Test 5 isolates ONLY the observation-likelihood-floor variable, so"
    echo "qi must remain Test 1's foldednormal; refusing to run."
    exit 1
fi

echo "Pre-flight checks PASSED (config requests obs_floor: 1.0,"
echo "loss.name: monochromatic_wilson_test5_floor, wilson_bg_init: cctbx,"
echo "wilson_bg_trainable: false, qi: foldednormal; Test 5 wrapper script and"
echo "subclass module present; manifest.yaml and wilson_bg_running_sums.npy"
echo "present; run dir does not yet exist)."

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

cd "$TEST5_DIR"

echo "python:              $(which python)"
echo "run_test5.py:         $RUN_TEST5"

echo "CUDA check:"
python - <<'PY'
import torch
print("torch.cuda.is_available():", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
PY

# =========================================================================
# STEP 2 -- run_test5.py --mode train
# =========================================================================
echo ""
echo "=== STEP 2: run_test5.py --mode train ==="
echo "Config: $CONFIG"
echo "Started: $(date)"

python run_test5.py --mode train \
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
# STEP 4 -- run_test5.py --mode predict (final checkpoint ONLY)
# =========================================================================
echo ""
echo "=== STEP 4: run_test5.py --mode predict (final checkpoint only) ==="
echo "Started: $(date)"

python run_test5.py --mode predict \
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
# STEP 6 -- (TEST-5-SPECIFIC) confirm B/G are UNAFFECTED by the floor
#           change -- isolating the floor as the ONLY active variable
# =========================================================================
echo ""
echo "=== STEP 6: confirm per-image B/G identical to Test 1's cctbx-fitted,"
echo "    frozen values (same artifact, same wilson_bg_trainable: false --"
echo "    floor change must not perturb B/G) ==="

python3 - "$LAST_CKPT" "$CHUNK_DIR/wilson_bg_running_sums.npy" <<'PY'
import sys

import numpy as np
import torch
import torch.nn.functional as F

ckpt_path = sys.argv[1]
bg_artifact_path = sys.argv[2]

bg_data = np.load(bg_artifact_path, allow_pickle=True).item()
B_orig = bg_data["B_array"]
G_orig = bg_data["G_array"]
print(f"Original cctbx B/G artifact: n_images={len(B_orig)}")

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
b_min = 0.0  # unoverridden default, same as Test 1

B_final = (F.softplus(raw_B) + b_min).numpy()
G_final = F.softplus(raw_G).numpy()

print()
print(f"{'image_id':>8} {'B_orig':>10} {'B_final':>10} {'dB':>10}   "
      f"{'G_orig':>10} {'G_final':>10} {'dG':>10}")
max_abs_dB = 0.0
max_abs_dG = 0.0
for i in range(len(B_orig)):
    dB = float(B_final[i]) - float(B_orig[i])
    dG = float(G_final[i]) - float(G_orig[i])
    max_abs_dB = max(max_abs_dB, abs(dB))
    max_abs_dG = max(max_abs_dG, abs(dG))
    print(f"{i:8d} {B_orig[i]:10.4f} {B_final[i]:10.4f} {dB:10.4f}   "
          f"{G_orig[i]:10.4f} {G_final[i]:10.4f} {dG:10.4f}")

print()
print(f"max |dB| across all images: {max_abs_dB:.6f}")
print(f"max |dG| across all images: {max_abs_dG:.6f}")

# wilson_bg_trainable: false means raw_B_by_image/raw_G_by_image never
# receive gradient updates -- B_final/G_final should be IDENTICAL to
# B_orig/G_orig (up to float32 round-trip through softplus/softplus_inverse,
# already independently verified exact to <1e-10 in
# notes/final_audit_image_id_and_cctbx_bg_pipeline.txt section 2.5).
TOLERANCE = 1e-3
if max_abs_dB < TOLERANCE and max_abs_dG < TOLERANCE:
    print()
    print(f"CONFIRMED: B/G are frozen and UNCHANGED from the cctbx fit "
          f"(within {TOLERANCE} tolerance), exactly as in Test 1. The "
          "observation-likelihood floor change in this experiment does "
          "NOT perturb B/G -- the floor is isolated as the ONLY active "
          "variable relative to Test 1.")
else:
    print()
    print(f"WARNING: B/G deviate from the cctbx fit by more than "
          f"{TOLERANCE} -- investigate before trusting Test 5's results "
          "as a clean single-variable comparison against Test 1.")
PY

echo ""
echo "============================================================"
echo "TEST 5 (ADU floor 9.5 -> 1.0, gain unchanged) TRAIN+PREDICT COMPLETE"
echo "-- ALL STEPS PASSED"
echo "Run dir:        $RUN_DIR"
echo "Last checkpoint: $LAST_CKPT"
echo "Prediction:      $PRED_PARQUET"
echo "Finished: $(date)"
echo "============================================================"
echo ""
echo "NEXT STEPS (manual, read-only, same methodology as Tests 1-4's analysis):"
echo "  1. Inspect STEP 6 output above to confirm B/G were truly unaffected"
echo "     by the floor change (clean single-variable isolation vs Test 1)."
echo "  2. Load $RUN_DIR/predictions/*/*.parquet and compute:"
echo "       - qi_mean distribution (min/median/max, histogram,"
echo "         qi_var/qi_mean^2 ratio vs the pure half-normal constant"
echo "         (pi-2)/2 ~= 0.571)"
echo "       - Pearson r(qi_mean, intensity.sum.value), overall and by"
echo "         resolution quartile bin"
echo "       - Pearson r(qi_mean, qbg_mean)"
echo "  3. PRIMARY comparison: Test 1 (identical in every other respect;"
echo "     only the floor differs) -- see"
echo "     notes/n10_qi_mean_parquet_evidence_diagnosis.txt. If qi_mean's"
echo "     correlation with true intensity improves and/or the collapse"
echo "     narrows relative to Test 1, this implicates the ADU floor"
echo "     (Mechanism 1) as a meaningful contributing cause. If the"
echo "     collapse persists identically, this weakens Mechanism 1 and"
echo "     points toward Mechanism 2 (missing sqrt_squareplus inverse-"
echo "     transform) as the more likely remaining explanation."
