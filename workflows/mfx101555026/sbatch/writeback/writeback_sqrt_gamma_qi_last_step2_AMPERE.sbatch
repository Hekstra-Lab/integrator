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
#SBATCH --job-name=mfx_sqrt_gamma_qi_last_writeback_step2
#SBATCH --output=/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx/logs/%x_%j.out
#SBATCH --error=/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx/logs/%x_%j.err

# Step 1 (export parquet -> preds_last.npz) already succeeded for this run.
# This job runs Step 2 only: DIALS write-back using the STANDALONE script
# (run_writeback_dials_only.py) that does NOT import the `integrator`
# package at all, avoiding the pre-existing, documented
# `ModuleNotFoundError: No module named 'reciprocalspaceship'` that occurs
# when run_writeback.py's `from integrator.io.refl_io import ...` pulls in
# integrator/io/__init__.py's unconditional `from .metadata import (...)`,
# which imports reciprocalspaceship -- not installed in the cctbx/psana2
# (dials.python) environment. See session_handoff_20260917.txt:260-277
# ("CRITICAL: do NOT set PYTHONPATH to integrator/src in this env, any
# integrator.io import will fail (reciprocalspaceship)") and the existing
# precedent fix: run_varfix_writeback_dials_only.py +
# run_varfix_step2_MILANO.sbatch.
#
# No source files were modified for this fix -- only a new standalone
# script (run_writeback_dials_only.py) and this new sbatch were added.

set -eo pipefail
export PS1="${PS1:-}"

###############################################################################
# Paths
###############################################################################

REPO=/sdf/home/t/thaoh/s3df_practice/integrator
BASE=/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx

RUN_DIR="$BASE/runs/run_20260930-233529_5a45"
PRED_NPZ="$RUN_DIR/predictions/preds_last.npz"

DATA_DIR="$BASE/mfx_shoebox_allruns_269_289_no275_024_rg101"
REFL_DIR="$BASE/all_runs_269_289_no275_024_rg101_integrated"
WB_OUT="$RUN_DIR/predictions/mfx_refl_writeback_last"

LOGS_DIR="$BASE/logs"
mkdir -p "$LOGS_DIR"

###############################################################################
# Validate inputs
###############################################################################

if [[ ! -f "$PRED_NPZ" ]]; then
    echo "ERROR: NPZ prediction file does not exist (run Step 1 first):"
    echo "  $PRED_NPZ"
    exit 1
fi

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
# Step 2: Writeback NPZ -> .refl  (cctbx / psana2, standalone script)
###############################################################################

source /sdf/group/lcls/ds/tools/cctbx/psana2_setup.sh

# No PYTHONPATH pointing at integrator/src — the standalone script only
# needs numpy + dials + dxtbx, all present in the cctbx env.
export PYTHONUNBUFFERED=1

echo "============================================================"
echo "MFX SQRT gamma-qi last epoch — writeback NPZ -> .refl (standalone)"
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
echo "Finished: $(date --iso-8601=seconds)"
