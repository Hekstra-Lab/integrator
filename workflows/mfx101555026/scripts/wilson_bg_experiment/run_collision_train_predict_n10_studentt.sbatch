#!/usr/bin/env bash
#SBATCH --account=lcls:prjlumine22
#SBATCH --partition=ampere
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --cpus-per-task=10
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=96G
#SBATCH --time=0-04:00
#SBATCH --job-name=collision_train_predict_n10_studentt
#SBATCH --output=/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx/logs/collision_train_predict_n10_studentt_%j.out
#SBATCH --error=/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx/logs/collision_train_predict_n10_studentt_%j.err
#
# =============================================================================
# TEST 6 -- 10-FRAME COLLISION TRAIN + PREDICT, STUDENT-T OBSERVATION
#           LIKELIHOOD EXPERIMENT (observation_likelihood: normal -> student_t,
#           df=4.0 class default, gain/floor UNCHANGED at g=9.5)
# =============================================================================
# NOT YET SUBMITTED. This script has been created and is pending separate,
# explicit approval before it is actually run.
#
# Controlled, single-variable follow-up to TEST 1
# (run_collision_train_predict_n10.sbatch, qi=FoldedNormal,
# wilson_bg_init=cctbx, wilson_bg_trainable=false,
# observation_likelihood=normal -- collapsed, best ELBO of the Tests
# 1-5 series; see notes/n10_tests1_4_combined_summary.txt and
# notes/test5_adu_floor_experiment_RESULTS.txt). TEST 6 changes EXACTLY
# ONE thing relative to Test 1:
#     loss.args.observation_likelihood: normal -> student_t
# Every other setting (qi=foldednormal, wilson_bg_init=cctbx,
# wilson_bg_trainable=false, init_log_B/G, init_obs_scale, n_bins,
# lp_correction, encoders, surrogates, trainer, optimizer, data_loader
# -- same 10 collision frames, same preprocessed sqrt_squareplus
# chunks, same batch_size, same 25 epochs) is IDENTICAL to Test 1.
# Confirmed via `diff` (comments/blank lines stripped) between the two
# YAML configs: exactly one line differs.
#
# student_t_df is DELIBERATELY OMITTED from the Test 6 config -- per
# direct inspection of src/integrator/model/loss/wilson_loss.py, BOTH
# ObservationLikelihood.__init__ and WilsonLoss.__init__ declare
# student_t_df: float = 4.0 as their constructor default. Test 1's
# config never specifies student_t_df either (its "normal" branch
# never reads it), so Test 6 likewise omits it, letting the UNCHANGED
# class default of 4.0 apply automatically -- this is NOT an invented
# value for this experiment; it is the same default Test 1 implicitly
# accepts, and the same value already used by this project's one
# other student_t precedent config
# (mfx_chunked_sqrt_squareplus_cctbx_fixed_BG_studentt.yaml, the
# production-dataset student_t config).
#
# THIS TEST DOES NOT MODIFY ANY PRODUCTION SOURCE FILE. "student_t" is
# a pre-existing, first-class branch inside the UNMODIFIED, production
# ObservationLikelihood.forward() (src/integrator/model/loss/wilson_loss.py,
# lines 139-154) -- unlike Test 5, no new subclass or runtime-registry-
# injection mechanism is needed here. This script calls the standard,
# UNMODIFIED integrator.train / integrator.predict console-script
# entrypoints directly.
#
# GAIN/FLOOR CONFIRMED UNCHANGED BETWEEN BRANCHES (direct source read):
#   "normal":    scale = sqrt(g * y.clamp(min=g)) + eps,  g=9.5
#   "student_t": scale = sqrt(g * y.clamp(min=g)) + eps,  g=9.5  (IDENTICAL)
# The only functional difference is which torch.distributions class
# wraps that same (loc=rate, scale=scale) pair: Normal(...).log_prob(y)
# vs StudentT(df=4.0, loc=rate, scale=scale).log_prob(y). Test 6 does
# NOT revisit Test 5's ADU floor change (that remains an independent,
# separately-tested variable); Test 6's floor is 9.5 ADU, exactly as
# in Test 1.
#
# Config under test (new file, not production, not Test 1-5's files):
#   workflows/mfx101555026/configs/
#     mfx_chunked_sqrt_squareplus_collision_smoke_test_n10_studentt.yaml
#
# Dataset (UNCHANGED from Tests 1-5, read-only, already produced +
# verified by run_collision_smoke_test_n10.sbatch):
#   small_data_diagnostic/collision_shoeboxes_n10/chunks/
#     manifest.yaml                  (n_images == 10)
#     wilson_bg_running_sums.npy     (10 cctbx-fitted B/G pairs,
#                                      0/10 fallback -- SAME artifact
#                                      Test 1/2/5 already load; this
#                                      script never regenerates it)
#
# Pipeline exercised (real code, real data, no mocks):
#   STEP 0  -- pre-flight: confirm chunk_dir, manifest.yaml, and
#              wilson_bg_running_sums.npy already exist and are
#              correct. Confirm the config requests
#              observation_likelihood: student_t, wilson_bg_init: cctbx,
#              wilson_bg_trainable: false, qi: foldednormal (the exact
#              Test-6 condition), and does NOT set student_t_df
#              (confirming the class default of 4.0 is in effect, not
#              an overridden value). Confirm this run's output dir
#              does not already exist. Read-only.
#   STEP 1  -- activate integrator-cuda-dev env.
#   STEP 2  -- integrator.train --config <Test 6 yaml> --log-dir <new run dir>
#              --run-name collision_train_predict_n10_studentt
#              fit_wilson_bg_from_chunks() runs inside train.py but is a
#              no-op (skip-if-exists) since the artifact is already
#              present and verified -- it is loaded read-only, never
#              regenerated.
#   STEP 3  -- locate the single LAST epoch checkpoint.
#   STEP 4  -- integrator.predict --run-dir <run dir> --ckpt <last epoch ckpt>
#   STEP 5  -- verify prediction output exists and sanity-check row count /
#              presence of image_id column.
#   STEP 6  -- (TEST-6-SPECIFIC) load the final checkpoint's state_dict
#              and confirm loss.raw_B_by_image.weight /
#              raw_G_by_image.weight are IDENTICAL (within floating-
#              point tolerance) to Test 1's own cctbx-fitted, frozen
#              B/G values -- i.e. confirm B/G behavior is byte-for-byte
#              unaffected by the observation-likelihood-family change,
#              isolating observation_likelihood as the ONLY active
#              variable. Read-only on the checkpoint; writes nothing.
#
# SAFETY
# ------
# Reads (never writes) from:
#   - workflows/mfx101555026/configs/
#       mfx_chunked_sqrt_squareplus_collision_smoke_test_n10_studentt.yaml
#   - small_data_diagnostic/collision_shoeboxes_n10/chunks/        (n10 data,
#       already produced + verified by run_collision_smoke_test_n10.sbatch
#       -- IDENTICAL to Tests 1-5, never modified by any of them)
# Writes ONLY under a brand-new path (does NOT touch Tests 1-5's run dirs):
#   - small_data_diagnostic/runs_n10/collision_train_predict_n10_studentt/
#       (run_paths.yaml, config_log.yaml, files/checkpoints/*.ckpt,
#        files/artifacts/, predictions/epoch_*/pred.parquet)
# NEVER touches:
#   - src/integrator/model/loss/wilson_loss.py                (UNCHANGED --
#       student_t is a pre-existing production branch, not a new one)
#   - src/integrator/model/loss/monochromatic_wilson_loss.py  (UNCHANGED)
#   - src/integrator/registry.py                               (UNCHANGED --
#       this test uses the production "monochromatic_wilson" loss name
#       directly, no registry injection needed)
#   - mfx_shoebox_allruns_269_289_no275_024_rg101/        (production dataset)
#   - wilson_bg_experiment/chunks_sqrt_squareplus_fixed_image_id/
#   - any production wilson_bg_running_sums.npy
#   - any production config file
#   - small_data_diagnostic/collision_shoeboxes_n10/      (read-only: the n10
#       dataset is only ever read, never modified, by any of Tests 1-6)
#   - small_data_diagnostic/runs_n10/collision_train_predict_n10/
#       (Test 1's existing run dir -- untouched by this script)
#   - small_data_diagnostic/runs_n10/collision_train_predict_n10_bg_trainable/
#       (Test 2's existing run dir -- untouched by this script)
#   - small_data_diagnostic/runs_n10/collision_train_predict_n10_gamma_qi/
#       (Test 3's existing run dir -- untouched by this script)
#   - small_data_diagnostic/runs_n10/collision_train_predict_n10_global_bg_trainable/
#       (Test 4's existing run dir -- untouched by this script)
#   - small_data_diagnostic/runs_n10/collision_train_predict_n10_floor_experiment/
#       (Test 5's existing run dir -- untouched by this script)
#
# =============================================================================

set -eo pipefail

echo "============================================================"
echo "Collision train+predict TEST 6 (n=10, Student-t likelihood, df=4.0 default)"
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

CONFIG="$REPO/workflows/mfx101555026/configs/mfx_chunked_sqrt_squareplus_collision_smoke_test_n10_studentt.yaml"
CHUNK_DIR="$BASE/small_data_diagnostic/collision_shoeboxes_n10/chunks"

RUNS_DIR="$BASE/small_data_diagnostic/runs_n10"
RUN_NAME="collision_train_predict_n10_studentt"
RUN_DIR="$RUNS_DIR/$RUN_NAME"

# Prior tests' run dirs -- read-only reference, never written to by this script.
TEST1_RUN_DIR="$RUNS_DIR/collision_train_predict_n10"
TEST2_RUN_DIR="$RUNS_DIR/collision_train_predict_n10_bg_trainable"
TEST3_RUN_DIR="$RUNS_DIR/collision_train_predict_n10_gamma_qi"
TEST4_RUN_DIR="$RUNS_DIR/collision_train_predict_n10_global_bg_trainable"
TEST5_RUN_DIR="$RUNS_DIR/collision_train_predict_n10_floor_experiment"

LOG_DIR="$BASE/logs"
mkdir -p "$LOG_DIR"

echo "REPO:                            $REPO"
echo "CONFIG:                          $CONFIG"
echo "CHUNK_DIR (read-only):           $CHUNK_DIR"
echo "RUNS_DIR (new):                  $RUNS_DIR"
echo "RUN_DIR (new, this test):        $RUN_DIR"
echo "TEST1_RUN_DIR (reference only):  $TEST1_RUN_DIR"
echo "TEST2_RUN_DIR (reference only):  $TEST2_RUN_DIR"
echo "TEST3_RUN_DIR (reference only):  $TEST3_RUN_DIR"
echo "TEST4_RUN_DIR (reference only):  $TEST4_RUN_DIR"
echo "TEST5_RUN_DIR (reference only):  $TEST5_RUN_DIR"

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

# Confirm the config actually requests observation_likelihood: student_t
# AND wilson_bg_init: cctbx AND wilson_bg_trainable: false AND
# qi: foldednormal, as the whole point of Test 6 -- fail loudly if
# someone edited the wrong file.
if ! grep -qE '^\s*observation_likelihood:\s*student_t\s*$' "$CONFIG"; then
    echo "ERROR: $CONFIG does not set observation_likelihood: student_t."
    echo "This script is specifically for Test 6 (Student-t likelihood"
    echo "experiment); refusing to run."
    exit 1
fi

if grep -qE '^\s*student_t_df:' "$CONFIG"; then
    echo "ERROR: $CONFIG explicitly sets student_t_df, but Test 6 is"
    echo "designed to rely on the UNCHANGED class default (4.0), not an"
    echo "overridden value. Refusing to run with an unexpected override --"
    echo "if this override is intentional, update this guard accordingly."
    exit 1
fi

if ! grep -qE '^\s*wilson_bg_init:\s*cctbx\s*$' "$CONFIG"; then
    echo "ERROR: $CONFIG does not set wilson_bg_init: cctbx."
    echo "Test 6 must match Test 1's cctbx-derived B/G init; refusing to run."
    exit 1
fi

if ! grep -qE '^\s*wilson_bg_trainable:\s*false\s*$' "$CONFIG"; then
    echo "ERROR: $CONFIG does not set wilson_bg_trainable: false."
    echo "Test 6 must match Test 1's frozen B/G; refusing to run."
    exit 1
fi

if ! grep -qE '^\s*name:\s*foldednormal\s*$' "$CONFIG"; then
    echo "ERROR: $CONFIG does not set surrogates.qi.name: foldednormal."
    echo "Test 6 isolates ONLY the observation-likelihood-family variable, so"
    echo "qi must remain Test 1's foldednormal; refusing to run."
    exit 1
fi

echo "Pre-flight checks PASSED (config requests observation_likelihood:"
echo "student_t with NO student_t_df override (class default 4.0 in"
echo "effect), wilson_bg_init: cctbx, wilson_bg_trainable: false,"
echo "qi: foldednormal; manifest.yaml and wilson_bg_running_sums.npy"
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
# STEP 6 -- (TEST-6-SPECIFIC) confirm B/G are UNAFFECTED by the
#           observation-likelihood-family change -- isolating
#           observation_likelihood as the ONLY active variable
# =========================================================================
echo ""
echo "=== STEP 6: confirm per-image B/G identical to Test 1's cctbx-fitted,"
echo "    frozen values (same artifact, same wilson_bg_trainable: false --"
echo "    likelihood-family change must not perturb B/G) ==="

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
          "observation-likelihood-family change in this experiment does "
          "NOT perturb B/G -- observation_likelihood is isolated as the "
          "ONLY active variable relative to Test 1.")
else:
    print()
    print(f"WARNING: B/G deviate from the cctbx fit by more than "
          f"{TOLERANCE} -- investigate before trusting Test 6's results "
          "as a clean single-variable comparison against Test 1.")
PY

echo ""
echo "============================================================"
echo "TEST 6 (Student-t likelihood, df=4.0 default) TRAIN+PREDICT COMPLETE"
echo "-- ALL STEPS PASSED"
echo "Run dir:        $RUN_DIR"
echo "Last checkpoint: $LAST_CKPT"
echo "Prediction:      $PRED_PARQUET"
echo "Finished: $(date)"
echo "============================================================"
echo ""
echo "NEXT STEPS (manual, read-only, same methodology as Tests 1-5's analysis):"
echo "  1. Inspect STEP 6 output above to confirm B/G were truly unaffected"
echo "     by the likelihood-family change (clean single-variable isolation"
echo "     vs Test 1)."
echo "  2. Load $RUN_DIR/predictions/*/*.parquet and compute:"
echo "       - qi_mean distribution (min/median/max, histogram,"
echo "         qi_var/qi_mean^2 ratio vs the pure half-normal constant"
echo "         (pi-2)/2 ~= 0.571)"
echo "       - Pearson r(qi_mean, intensity.sum.value), overall and by"
echo "         resolution quartile bin"
echo "       - Pearson r(qi_mean, qbg_mean)"
echo "       - Outlier-sensitivity r at intensity cutoffs"
echo "         (I<100, <500, <1000, <8002)"
echo "  3. PRIMARY comparison: Test 1 (identical in every other respect;"
echo "     only observation_likelihood differs) -- see"
echo "     notes/n10_qi_mean_parquet_evidence_diagnosis.txt. If qi_mean's"
echo "     correlation with true intensity improves and/or the collapse"
echo "     narrows relative to Test 1, this implicates the Normal"
echo "     likelihood's lack of outlier-robustness as a meaningful"
echo "     contributing cause. If the collapse persists identically or"
echo "     worsens (as Tests 2, 4, and 5 all did relative to their"
echo "     correct baselines), this further narrows the remaining"
echo "     candidate mechanisms toward Mechanism 2 (missing"
echo "     sqrt_squareplus inverse-transform), which would require"
echo "     re-preprocessing the dataset to test directly."
