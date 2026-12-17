#!/bin/bash
#SBATCH --account=lcls:default
#SBATCH --partition=hopper
#SBATCH --nodes=1
#SBATCH --cpus-per-task=32
#SBATCH --gpus=1
#SBATCH --mem=256G
#SBATCH --time=0-05:00:00
#SBATCH --job-name=mfx_resume_frozen_global_BG_asinh
#SBATCH --output=/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx/logs/%x_%j.out
#SBATCH --error=/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx/logs/%x_%j.err

set -eo pipefail
export PS1="${PS1:-}"

###############################################################################
# Usage
###############################################################################
#
# HOPPER caps jobs at 5 hours, which is likely too short for all 25 epochs of
# mfx_chunked_asinh_frozen_global_BG.yaml to finish in one shot. This script
# resumes training from the latest checkpoint of a previously started run
# (e.g. the one launched by train_predict_frozen_global_BG_asinh_HOPPER.sbatch)
# and can be resubmitted repeatedly ("chained") until max_epochs is reached.
#
# Usage:
#   sbatch resume_train_predict_frozen_global_BG_asinh_HOPPER.sbatch <RUN_DIR>
#
# <RUN_DIR> is the full path to the run_* directory created by the initial
# training job, e.g.:
#   /sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx/runs/run_YYYYMMDD-HHMMSS_xxxx
#
# It can be found in:
#   $LOGS_DIR/run_dir_<first_job_id>.txt   (written by the initial job)
# or by listing the runs directory and picking the newest run_* folder.
#
# If training has already reached max_epochs, epoch=0024.ckpt will exist and
# this script predicts on that final checkpoint. Otherwise it falls back to
# predicting on last.ckpt (whatever epoch training stopped at this time).

###############################################################################
# Paths
###############################################################################

REPO=/sdf/home/t/thaoh/s3df_practice/integrator
BASE=/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx

CONFIG="$REPO/workflows/mfx101555026/configs/mfx_chunked_asinh_frozen_global_BG.yaml"

RUN_DIR="${1:-}"
LOGS_DIR="$BASE/logs"
RUN_DIR_FILE="$LOGS_DIR/run_dir_${SLURM_JOB_ID}.txt"
TIMING_FILE="$LOGS_DIR/resume_predict_timing_${SLURM_JOB_ID}.txt"
FINAL_CKPT_NAME="epoch=0024.ckpt"

mkdir -p "$LOGS_DIR"

###############################################################################
# Validate arguments / paths
###############################################################################

if [[ -z "$RUN_DIR" ]]; then
    echo "ERROR: no RUN_DIR provided."
    echo
    echo "Usage:"
    echo "  sbatch $0 <RUN_DIR>"
    echo
    echo "Candidate run directories under $BASE/runs:"
    find "$BASE/runs" -maxdepth 1 -type d -name "run_*" -printf "%T@ %p\n" \
        | sort -nr | head -n 5 | cut -d' ' -f2-
    exit 1
fi

if [[ ! -f "$CONFIG" ]]; then
    echo "ERROR: config does not exist:"
    echo "  $CONFIG"
    exit 1
fi

if [[ ! -d "$RUN_DIR" ]]; then
    echo "ERROR: run directory does not exist:"
    echo "  $RUN_DIR"
    exit 1
fi

RESUME_CKPT="$RUN_DIR/files/checkpoints/last.ckpt"

if [[ ! -f "$RESUME_CKPT" ]]; then
    echo "ERROR: resume checkpoint does not exist:"
    echo "  $RESUME_CKPT"
    echo
    echo "Available checkpoints:"
    ls -lh "$RUN_DIR/files/checkpoints" || true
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
# Activate integrator-cuda-dev
###############################################################################

cd "$REPO"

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

###############################################################################
# Environment checks
###############################################################################

JOB_START_EPOCH=$(date +%s)
JOB_START_TEXT=$(date --iso-8601=seconds)

echo "============================================================"
echo "Job ID:             $SLURM_JOB_ID"
echo "Host:               $(hostname)"
echo "Started:            $JOB_START_TEXT"
echo "Config:             $CONFIG"
echo "Run directory:      $RUN_DIR"
echo "Resume checkpoint:  $RESUME_CKPT"
echo "Allocated CPUs:     ${SLURM_CPUS_PER_TASK:-unknown}"
echo "Python:             $(which python)"
echo "integrator.train:   $(which integrator.train)"
echo "integrator.predict: $(which integrator.predict)"
echo "============================================================"

python - <<'PY'
import reciprocalspaceship
import torch

print("reciprocalspaceship import: OK")
print("CUDA available:", torch.cuda.is_available())
print("GPU count:", torch.cuda.device_count())

if not torch.cuda.is_available():
    raise RuntimeError("CUDA is not available")

print("GPU:", torch.cuda.get_device_name(0))
print("PyTorch CUDA version:", torch.version.cuda)
PY

nvidia-smi

echo
echo "Relevant YAML settings:"
grep -nE \
    "chunk_dir:|batch_size:|num_workers:|max_epochs:|check_val_every_n_epoch:|image_level_wilson:|wilson_bg_init:|wilson_bg_trainable:|init_log_B:|init_log_G:|n_bins:" \
    "$CONFIG" || true
echo

echo "$RUN_DIR" > "$RUN_DIR_FILE"

###############################################################################
# Resume training
###############################################################################

TRAIN_START_EPOCH=$(date +%s)
TRAIN_START_TEXT=$(date --iso-8601=seconds)

echo "============================================================"
echo "Resume training started: $TRAIN_START_TEXT"
echo "Checkpoint: $RESUME_CKPT (-> $(readlink "$RESUME_CKPT" 2>/dev/null || echo "$RESUME_CKPT"))"
echo "============================================================"

integrator.train \
    --config "$CONFIG" \
    --run-dir "$RUN_DIR" \
    --ckpt-path "$RESUME_CKPT"

TRAIN_END_EPOCH=$(date +%s)
TRAIN_END_TEXT=$(date --iso-8601=seconds)
TRAIN_SECONDS=$((TRAIN_END_EPOCH - TRAIN_START_EPOCH))

echo "============================================================"
echo "Training finished: $TRAIN_END_TEXT"
echo "Training elapsed:  $(format_seconds "$TRAIN_SECONDS")"
echo "============================================================"

echo
echo "Available checkpoints after training:"
ls -lh "$RUN_DIR/files/checkpoints"
echo

###############################################################################
# Resolve prediction checkpoint (epoch=0024.ckpt if available, else last.ckpt)
###############################################################################

FINAL_CKPT="$RUN_DIR/files/checkpoints/$FINAL_CKPT_NAME"

if [[ -f "$FINAL_CKPT" ]]; then
    PREDICT_CKPT="$FINAL_CKPT"
    echo "Using final checkpoint: $PREDICT_CKPT"
else
    echo "WARNING: $FINAL_CKPT_NAME not found (max_epochs not yet reached)."
    echo "Falling back to last.ckpt."
    PREDICT_CKPT="$RUN_DIR/files/checkpoints/last.ckpt"
    echo "Using last checkpoint:  $PREDICT_CKPT (-> $(readlink "$PREDICT_CKPT" 2>/dev/null || echo "$PREDICT_CKPT"))"
fi
echo

PREDICT_START_EPOCH=$(date +%s)
PREDICT_START_TEXT=$(date --iso-8601=seconds)

echo "============================================================"
echo "Prediction started: $PREDICT_START_TEXT"
echo "Run directory:      $RUN_DIR"
echo "Checkpoint:         $PREDICT_CKPT (-> $(readlink "$PREDICT_CKPT" 2>/dev/null || echo "$PREDICT_CKPT"))"
echo "============================================================"

integrator.predict \
    --run-dir "$RUN_DIR" \
    --ckpt "$PREDICT_CKPT" \
    --batch-size 2048

PREDICT_END_EPOCH=$(date +%s)
PREDICT_END_TEXT=$(date --iso-8601=seconds)
PREDICT_SECONDS=$((PREDICT_END_EPOCH - PREDICT_START_EPOCH))

echo "============================================================"
echo "Prediction finished: $PREDICT_END_TEXT"
echo "Prediction elapsed:  $(format_seconds "$PREDICT_SECONDS")"
echo "============================================================"

###############################################################################
# Timing summary
###############################################################################

JOB_END_EPOCH=$(date +%s)
JOB_END_TEXT=$(date --iso-8601=seconds)
TOTAL_SECONDS=$((JOB_END_EPOCH - JOB_START_EPOCH))

{
    echo "Job ID: $SLURM_JOB_ID"
    echo "Config: $CONFIG"
    echo "Run directory: $RUN_DIR"
    echo "Resume checkpoint: $RESUME_CKPT"
    echo "Prediction checkpoint: $PREDICT_CKPT"

    echo "Job started: $JOB_START_TEXT"
    echo "Training started: $TRAIN_START_TEXT"
    echo "Training finished: $TRAIN_END_TEXT"
    echo "Prediction started: $PREDICT_START_TEXT"
    echo "Prediction finished: $PREDICT_END_TEXT"
    echo "Job finished: $JOB_END_TEXT"

    echo "Resume training seconds: $TRAIN_SECONDS"
    echo "Resume training elapsed: $(format_seconds "$TRAIN_SECONDS")"

    echo "Prediction seconds: $PREDICT_SECONDS"
    echo "Prediction elapsed: $(format_seconds "$PREDICT_SECONDS")"

    echo "Total seconds: $TOTAL_SECONDS"
    echo "Total elapsed: $(format_seconds "$TOTAL_SECONDS")"
} | tee "$TIMING_FILE"

echo
echo "Finished successfully."
echo "Timing summary: $TIMING_FILE"
echo "Run directory file: $RUN_DIR_FILE"
echo
echo "NOTE: if training did not reach max_epochs within this job's time"
echo "limit, resubmit this same script again with the same RUN_DIR to"
echo "continue from the new last.ckpt:"
echo "  sbatch $0 $RUN_DIR"
