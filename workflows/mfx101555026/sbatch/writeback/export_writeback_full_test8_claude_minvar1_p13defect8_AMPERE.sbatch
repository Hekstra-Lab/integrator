#!/bin/bash
#SBATCH --account=lcls:prjlumine22
#SBATCH --partition=ampere
#SBATCH --qos=normal
#SBATCH --constraint=OS_VER:9.6
#SBATCH --nodes=1
#SBATCH --cpus-per-task=32
#SBATCH --gpus=1
#SBATCH --mem=256G
#SBATCH --time=03:00:00
#SBATCH --job-name=full_test8_claude_minvar1_p13defect8_export_writeback
#SBATCH --output=/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx/logs/%x_%j.out
#SBATCH --error=/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx/logs/%x_%j.err

# Step 2 (NPZ -> .refl) uses the STANDALONE script (run_writeback_dials_only.py)
# that does NOT import the `integrator` package at all, avoiding the
# pre-existing, documented `ModuleNotFoundError: No module named
# 'reciprocalspaceship'` that occurs when run_writeback.py's
# `from integrator.io.refl_io import ...` pulls in integrator/io/__init__.py's
# unconditional `from .metadata import (...)`, which imports
# reciprocalspaceship -- not installed in the cctbx/psana2 (dials.python) env.
# See session_handoff_20260917.txt:260-277 and the precedent fix:
# run_varfix_writeback_dials_only.py + run_varfix_step2_MILANO.sbatch.

set -eo pipefail
export PS1="${PS1:-}"

###############################################################################
# Paths
###############################################################################

REPO=/sdf/home/t/thaoh/s3df_practice/integrator
BASE=/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx

RUN_DIR="$BASE/runs/collision_train_predict_full_test8_claude_minvar1_p13defect8"
PRED_DIR="$RUN_DIR/predictions/ckpt_epoch_0024/epoch_0024"   # true epoch 24 (files/checkpoints_true_epoch/epoch=0024.ckpt)
PRED_NPZ="$RUN_DIR/predictions/preds_epoch_0024.npz"

DATA_DIR="$BASE/mfx_shoebox_allruns_269_289_no275_024_rg101_corrected_imageid_p13defect8"   # = manifest source_data_dir of the chunks this run trained on
REFL_DIR="$BASE/all_runs_269_289_no275_024_rg101_integrated"
WB_OUT="$RUN_DIR/predictions/mfx_refl_writeback_epoch_0024"

LOGS_DIR="$BASE/logs"
mkdir -p "$LOGS_DIR"

###############################################################################
# Validate inputs
###############################################################################

if [[ ! -d "$PRED_DIR" ]]; then
    echo "ERROR: prediction directory does not exist:"
    echo "  $PRED_DIR"
    exit 1
fi

# Only the all-reflection shards (preds_epoch_*.parquet) are exported.
# predictions/ckpt_epoch_0024/test_preds_all.parquet is the TEST-SET-ONLY
# aggregate and must NOT be used for write-back.
N_PARQUET=$(find "$PRED_DIR" -maxdepth 1 -type f -name 'preds_epoch_*.parquet' | wc -l)
if [[ "$N_PARQUET" -eq 0 ]]; then
    echo "ERROR: no parquet prediction files found in:"
    echo "  $PRED_DIR"
    exit 1
fi
echo "Found $N_PARQUET parquet prediction files."

if [[ ! -f "$DATA_DIR/metadata.npy" ]]; then
    echo "ERROR: metadata.npy does not exist:"
    echo "  $DATA_DIR/metadata.npy"
    exit 1
fi

if [[ ! -d "$REFL_DIR" ]]; then
    echo "ERROR: reflection directory does not exist:"
    echo "  $REFL_DIR"
    exit 1
fi

if [[ -e "$WB_OUT" ]]; then
    echo "ERROR: write-back output already exists (refusing to overwrite):"
    echo "  $WB_OUT"
    exit 1
fi
echo "WB_OUT is clear: $WB_OUT"

if [[ -e "$PRED_NPZ" ]]; then
    echo "ERROR: NPZ output already exists (refusing to overwrite):"
    echo "  $PRED_NPZ"
    exit 1
fi
echo "PRED_NPZ is clear: $PRED_NPZ"

###############################################################################
# Helper
###############################################################################

format_seconds() {
    local total_seconds="$1"
    printf "%02d:%02d:%02d" \
        $((total_seconds / 3600)) \
        $(((total_seconds % 3600) / 60)) \
        $((total_seconds % 60))
}

###############################################################################
# Step 1: Export parquet -> NPZ  (integrator-cuda-dev-v2)
###############################################################################

# integrator-cuda-dev-v2 (verified replacement; the scratch env
# integrator-cuda-dev was broken by the 2026-11-05 purge, see
# notes/test9_normal_qi_phaseA_env_and_phaseB_hot_pixel_audit_RESULTS.txt).
# Same env block as run_full_test8_claude_minvar1_p13defect8.sbatch (training).
ENV=/sdf/data/lcls/ds/prj/prjlumine22/results/thaoh/micromamba/envs/integrator-cuda-dev-v2
export PATH="$ENV/bin:$PATH"
export CONDA_PREFIX="$ENV"
unset PYTHONHOME
export PYTHONNOUSERSITE=1
export LD_LIBRARY_PATH="$ENV/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$REPO/src"
export PYTHONUNBUFFERED=1

[[ "$(which python)" == "$ENV/bin/python" ]] || { echo "ERROR: wrong python $(which python)"; exit 1; }
python -c "import pandas, pyarrow, numpy; print('pandas', pandas.__version__, 'pyarrow', pyarrow.__version__, 'numpy', numpy.__version__)"

cd "$REPO"

echo "============================================================"
echo "MFX full_test8_claude_minvar1_p13defect8 epoch 24 — export parquet -> NPZ"
echo "Job ID:     $SLURM_JOB_ID"
echo "Host:       $(hostname)"
echo "Started:    $(date --iso-8601=seconds)"
echo "Run:        $RUN_DIR"
echo "Pred dir:   $PRED_DIR"
echo "Output NPZ: $PRED_NPZ"
echo "Parquet files: $N_PARQUET"
echo "CPUs:       ${SLURM_CPUS_PER_TASK:-unknown}"
echo "Python:     $(which python)"
echo "============================================================"

EXPORT_START=$(date +%s)

/usr/bin/time -v \
python "$REPO/workflows/mfx101555026/scripts/writeback/export_preds_for_dials.py" \
    --ckpt-dir "$PRED_DIR" \
    --out "$PRED_NPZ"

EXPORT_END=$(date +%s)
EXPORT_SECONDS=$((EXPORT_END - EXPORT_START))

if [[ ! -f "$PRED_NPZ" ]]; then
    echo "ERROR: expected NPZ was not created:"
    echo "  $PRED_NPZ"
    exit 1
fi

echo
echo "============================================================"
echo "Export completed successfully."
echo "Elapsed: $(format_seconds "$EXPORT_SECONDS")"
ls -lh "$PRED_NPZ"
echo "============================================================"

###############################################################################
# Step 2: Writeback NPZ -> .refl  (cctbx / psana2, standalone script)
###############################################################################

unset PYTHONHOME
unset PYTHONNOUSERSITE
unset LD_LIBRARY_PATH
unset PYTHONPATH
hash -r

source /sdf/group/lcls/ds/tools/cctbx/psana2_setup.sh

# No PYTHONPATH pointing at integrator/src — the standalone script only
# needs numpy + dials + dxtbx, all present in the cctbx env.
export PYTHONUNBUFFERED=1

echo "============================================================"
echo "MFX full_test8_claude_minvar1_p13defect8 epoch 24 — writeback NPZ -> .refl (standalone)"
echo "Job ID:       $SLURM_JOB_ID"
echo "Host:         $(hostname)"
echo "Started:      $(date --iso-8601=seconds)"
echo "Run:          $RUN_DIR"
echo "Prediction:   $PRED_NPZ"
echo "Metadata:     $DATA_DIR/metadata.npy"
echo "REFL dir:     $REFL_DIR"
echo "Output:       $WB_OUT"
echo "dials.python: $(which dials.python)"
echo "============================================================"

WB_START=$(date +%s)

/usr/bin/time -v \
dials.python "$REPO/workflows/mfx101555026/scripts/writeback/run_writeback_dials_only.py" \
    --npz "$PRED_NPZ" \
    --metadata "$DATA_DIR/metadata.npy" \
    --refl-dir "$REFL_DIR" \
    --out-dir "$WB_OUT"

WB_END=$(date +%s)
WB_SECONDS=$((WB_END - WB_START))

if [[ ! -d "$WB_OUT" ]]; then
    echo "ERROR: expected write-back directory was not created:"
    echo "  $WB_OUT"
    exit 1
fi

echo
echo "============================================================"
echo "Write-back completed successfully."
echo "Elapsed: $(format_seconds "$WB_SECONDS")"
echo
echo "Output directory:"
echo "  $WB_OUT"
echo
echo "Top-level output files and symlinks:"
find "$WB_OUT" -maxdepth 1 \( -type f -o -type l \) | wc -l
echo "============================================================"

###############################################################################
# Timing summary
###############################################################################

JOB_END=$(date +%s)
JOB_START=$((EXPORT_START))
TOTAL_SECONDS=$((JOB_END - JOB_START))

echo
echo "============================================================"
echo "Job finished: $(date --iso-8601=seconds)"
echo "Export elapsed:   $(format_seconds "$EXPORT_SECONDS")"
echo "Writeback elapsed: $(format_seconds "$WB_SECONDS")"
echo "Total elapsed:    $(format_seconds "$TOTAL_SECONDS")"
echo "============================================================"
