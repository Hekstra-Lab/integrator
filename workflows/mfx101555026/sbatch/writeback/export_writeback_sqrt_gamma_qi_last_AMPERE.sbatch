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
#SBATCH --job-name=mfx_sqrt_gamma_qi_last_export_writeback
#SBATCH --output=/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx/logs/%x_%j.out
#SBATCH --error=/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx/logs/%x_%j.err

set -eo pipefail
export PS1="${PS1:-}"

###############################################################################
# Paths
###############################################################################

REPO=/sdf/home/t/thaoh/s3df_practice/integrator
BASE=/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx

# EXPERIMENT: Gamma(mean_fano) qi run (f35f baseline uses FoldedNormal qi).
# Only RUN_DIR differs from export_writeback_sqrt_last_AMPERE.sbatch (f35f).
RUN_DIR="$BASE/runs/run_20260930-233529_5a45"
PRED_DIR="$RUN_DIR/predictions/last"
PRED_NPZ="$RUN_DIR/predictions/preds_last.npz"

DATA_DIR="$BASE/mfx_shoebox_allruns_269_289_no275_024_rg101"
REFL_DIR="$BASE/all_runs_269_289_no275_024_rg101_integrated"
WB_OUT="$RUN_DIR/predictions/mfx_refl_writeback_last"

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

N_PARQUET=$(find "$PRED_DIR" -maxdepth 1 -type f -name '*.parquet' | wc -l)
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
# Step 1: Export parquet -> NPZ  (integrator-cuda-dev)
###############################################################################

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

echo "============================================================"
echo "MFX SQRT gamma-qi last epoch — export parquet -> NPZ"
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
# Step 2: Writeback NPZ -> .refl  (cctbx / psana2)
###############################################################################

unset PYTHONHOME
unset PYTHONNOUSERSITE
unset LD_LIBRARY_PATH
unset PYTHONPATH
hash -r

source /sdf/group/lcls/ds/tools/cctbx/psana2_setup.sh

export PYTHONPATH="$REPO/src:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1

cd "$REPO"

echo "============================================================"
echo "MFX SQRT gamma-qi last epoch — writeback NPZ -> .refl"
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
dials.python "$REPO/workflows/mfx101555026/scripts/writeback/run_writeback.py" \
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
