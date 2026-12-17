#!/bin/bash
#SBATCH --account=lcls:prjlumine22
#SBATCH --partition=ampere
#SBATCH --qos=normal
#SBATCH --constraint=OS_VER:9.6
#SBATCH --nodes=1
#SBATCH --cpus-per-task=32
#SBATCH --gpus=1
#SBATCH --mem=256G
#SBATCH --time=2-00:00:00
#SBATCH --job-name=full_test9_normal_qi_p13defect8
#SBATCH --output=/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx/logs/%x_%j.out
#SBATCH --error=/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx/logs/%x_%j.err
#
# =============================================================================
# FULL-DATA TEST 9 ON THE PANEL-13 DEFECT-MASKED DATA (p13defect8).
# Copy of run_full_test9_normal_qi.sbatch. Differences ONLY:
#   - CONFIG   -> mfx_chunked_sqrt_squareplus_full_test9_normal_qi_p13defect8.yaml
#                 (== Test 9 config except data_loader.args.chunk_dir)
#   - RUN_NAME -> collision_train_predict_full_test9_normal_qi_p13defect8 (new dir)
#   - env      -> integrator-cuda-dev-v2 (the old scratch env was broken by the
#                 2026-11-05 purge)
#   - STEP 0   -> preflight_test9_p13defect8.py (wraps preflight_test9.py)
#   - train / predict run as srun job steps (1 task, all 32 CPUs, 1 GPU);
#     mkdir -p "$LOGS_DIR"
# Training math, resources, checkpoint selection and prediction unchanged.
# Original Test 9 header follows.
#
# FULL-DATA TEST 9: Normal qi posterior + moment-matched Normal Wilson prior
# on the Photon-latent (Test 8-Claude, obs_min_var = 1.0) setup.
# Diagnostic, NOT production. NOT YET SUBMITTED.
#
# Resources IDENTICAL to run_full_test8_claude_minvar1.sbatch (job 42086587).
# Training/prediction go through ../run_test9.py (runtime registry injection;
# no production file modified). Unseeded, like the baseline.
#
# Differences from the Test 8-Claude sbatch:
#   - config / run name / runner
#   - STEP 2 + STEP 3 select checkpoints by the epoch STORED INSIDE each
#     checkpoint (../select_checkpoints.py), never by filename, and predict
#     on files/checkpoints_true_epoch/epoch=EEEE.ckpt links so outputs are
#     labelled with the true epoch. (Job 42086587 crashed here.)
#   - run_test9.py also fixes the checkpoint filenames at train time
#     (filenames only; see run_test9.py docstring).
#
# Do NOT submit without the dry run:  bash dry_run_test9.sh
# Submit (after approval):            sbatch run_full_test9_normal_qi.sbatch
# =============================================================================

set -eo pipefail
export PS1="${PS1:-}"

REPO=/sdf/home/t/thaoh/s3df_practice/integrator
BASE=/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx
CONFIG="$REPO/workflows/mfx101555026/configs/mfx_chunked_sqrt_squareplus_full_test9_normal_qi_p13defect8.yaml"
HERE="$REPO/workflows/mfx101555026/scripts/wilson_bg_experiment/test9_normal_qi/full_data"
T9="$(dirname "$HERE")"
RUNS_DIR="$BASE/runs"
RUN_NAME="collision_train_predict_full_test9_normal_qi_p13defect8"
RUN_DIR="$RUNS_DIR/$RUN_NAME"
LOGS_DIR="$BASE/logs"
mkdir -p "$LOGS_DIR"
EXPECT_EPOCHS=25
# TRUE (stored, 0-indexed) epochs to predict. FINAL FIRST so it is
# guaranteed inside the wall-time; each full-data predict ~1.6 h, ~250 GB.
PRED_EPOCHS=(24 0 4 12)
MIN_FREE_TB=2.0

fmt() { printf "%02d:%02d:%02d" $(($1 / 3600)) $((($1 % 3600) / 60)) $(($1 % 60)); }
JOB_T0=$(date +%s)

echo "============================================================"
echo "FULL-DATA TEST 9  Normal qi + Normal Wilson prior (Photon-latent)  ON p13defect8 DATA"
echo "Job: ${SLURM_JOB_ID:-none}  Host: $(hostname)  Started: $(date --iso-8601=seconds)"
echo "Commit: $(git -C "$REPO" rev-parse --short HEAD) (branch $(git -C "$REPO" branch --show-current))"
echo "Config: $CONFIG  sha256 $(sha256sum "$CONFIG" | cut -c1-16)"
echo "Run dir: $RUN_DIR"
echo "============================================================"

# ------------------------------------------------------------------ env
cd "$REPO"
ENV=/sdf/data/lcls/ds/prj/prjlumine22/results/thaoh/micromamba/envs/integrator-cuda-dev-v2
export PATH="$ENV/bin:$PATH" CONDA_PREFIX="$ENV"
unset PYTHONHOME
export PYTHONNOUSERSITE=1
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$REPO/src"
export PYTHONUNBUFFERED=1
echo "python: $(which python)"
python -c "import torch; assert torch.cuda.is_available(); print('GPU:', torch.cuda.get_device_name(0), 'CUDA', torch.version.cuda)"
nvidia-smi

# ------------------------------------------------------------------ STEP 0
echo ""; echo "=== STEP 0: pre-flight (fatal) ==="
PREFLIGHT_JSON="$LOGS_DIR/preflight_${RUN_NAME}_${SLURM_JOB_ID:-nojob}.json"
python "$HERE/preflight_test9_p13defect8.py" \
    --config "$CONFIG" --run-dir "$RUN_DIR" \
    --expect-epochs "$EXPECT_EPOCHS" --min-free-tb "$MIN_FREE_TB" \
    --nproc 16 --out-json "$PREFLIGHT_JSON"
STEPS_PER_EPOCH=$(python -c "import json;print(json.load(open('$PREFLIGHT_JSON'))['steps_per_epoch'])")
EXPECT_STEPS=$((STEPS_PER_EPOCH * EXPECT_EPOCHS))
echo "steps/epoch = $STEPS_PER_EPOCH   total optimizer steps = $EXPECT_STEPS"

# srun job steps for train/predict. Since Slurm 22.05 srun does NOT inherit
# --cpus-per-task from sbatch, so pass it (and the GPU) explicitly; otherwise
# the step gets 1 CPU and the 18 DataLoader workers would share it.
SRUN=(srun --ntasks=1 --nodes=1 --cpus-per-task="${SLURM_CPUS_PER_TASK:-32}" --gpus=1 --kill-on-bad-exit=1)

# ------------------------------------------------------------------ STEP 1
echo ""; echo "=== STEP 1: train (25 epochs, unseeded like baseline) ==="
T0=$(date +%s); echo "Started: $(date --iso-8601=seconds)"
"${SRUN[@]}" python "$T9/run_test9.py" --mode train \
    --config "$CONFIG" --log-dir "$RUNS_DIR" --run-name "$RUN_NAME"
TRAIN_S=$(($(date +%s) - T0)); echo "Training elapsed: $(fmt $TRAIN_S)"

CKPT_DIR="$RUN_DIR/files/checkpoints"
[[ -d "$CKPT_DIR" ]] || { echo "ERROR: no $CKPT_DIR"; exit 1; }
echo "n checkpoints: $(ls "$CKPT_DIR"/*.ckpt | grep -v last.ckpt | wc -l)"

# ------------------------------------------------------------------ STEP 2
echo ""; echo "=== STEP 2: select checkpoints by STORED epoch; verify steps, B/G frozen ==="
CHUNK_DIR=$(python -c "import yaml;print(yaml.safe_load(open('$CONFIG'))['data_loader']['args']['chunk_dir'])")
LINK_DIR="$RUN_DIR/files/checkpoints_true_epoch"
mapfile -t PRED_CKPTS < <(python "$T9/select_checkpoints.py" \
    --ckpt-dir "$CKPT_DIR" --link-dir "$LINK_DIR" \
    --epochs "${PRED_EPOCHS[@]}" \
    --steps-per-epoch "$STEPS_PER_EPOCH" --expect-epochs "$EXPECT_EPOCHS" \
    --bg-artifact "$CHUNK_DIR/wilson_bg_running_sums.npy" \
    --summary-json "$RUN_DIR/test9_step_summary.json")
[[ ${#PRED_CKPTS[@]} -eq ${#PRED_EPOCHS[@]} ]] || { echo "ERROR: checkpoint selection returned ${#PRED_CKPTS[@]} paths"; exit 1; }
printf '  predict on: %s\n' "${PRED_CKPTS[@]}"

HIST=$(find "$RUN_DIR" -name loss_history.csv -print -quit)
[[ -n "$HIST" ]] && cp "$HIST" "$RUN_DIR/test9_loss_history.csv" && echo "loss history: $RUN_DIR/test9_loss_history.csv"

# ------------------------------------------------------------------ STEP 3
echo ""; echo "=== STEP 3: predict at TRUE epochs ${PRED_EPOCHS[*]} (final first) ==="
for i in "${!PRED_EPOCHS[@]}"; do
    e=$(printf %04d "${PRED_EPOCHS[$i]}")
    c="${PRED_CKPTS[$i]}"
    [[ "$(basename "$c")" == "epoch=$e.ckpt" ]] || { echo "ERROR: $c is not epoch=$e"; exit 1; }
    OUT="$RUN_DIR/predictions/ckpt_epoch_$e"
    echo "--- $(basename "$c") -> $(readlink -f "$c") -> $OUT  $(date --iso-8601=seconds)"
    P0=$(date +%s)
    "${SRUN[@]}" python "$T9/run_test9.py" --mode predict \
        --run-dir "$RUN_DIR" --ckpt "$c" --out-dir "$OUT" --batch-size 2048
    echo "    elapsed $(fmt $(($(date +%s) - P0)))  size $(du -sh "$OUT" | cut -f1)  free $(df -h "$BASE" | awk 'NR==2{print $4}')"
done

# ------------------------------------------------------------------ STEP 4
echo ""; echo "=== STEP 4: verify predictions (labelled with TRUE epoch) ==="
python - "$RUN_DIR/predictions" "${PRED_EPOCHS[@]}" <<'PY'
import sys, polars as pl
pdir, *eps = sys.argv[1:]
for e in map(int, eps):
    f = f"{pdir}/ckpt_epoch_{e:04d}/test_preds_all.parquet"
    lf = pl.scan_parquet(f)
    cols = lf.collect_schema().names()
    for c in ("qi_mean", "qi_var", "qbg_mean", "wavelength", "background.mean",
              "intensity.sum.value", "source_refl", "epoch"):
        assert c in cols, (e, c)
    n = lf.select(pl.len()).collect().item()
    ni = lf.select(pl.col("image_id").n_unique()).collect().item()
    ep = lf.select(pl.col("epoch").unique()).collect()["epoch"].to_list()
    neg = lf.select((pl.col("qi_mean") < 0).mean()).collect().item()
    print(f"  epoch {e}: test rows={n:,}  unique image_id={ni:,}  epoch col={ep}  frac qi_mean<0={neg:.4f}")
    assert n > 0 and ep == [e], (e, ep)
print("  CONFIRMED: test predictions written for all requested TRUE epochs.")
PY

TOTAL_S=$(($(date +%s) - JOB_T0))
echo ""
echo "============================================================"
echo "FULL-DATA TEST 9 COMPLETE  $(date --iso-8601=seconds)"
echo "Train $(fmt $TRAIN_S)   Total $(fmt $TOTAL_S)"
echo "Run dir: $RUN_DIR"
echo "Reference (Photon-latent): $BASE/runs/collision_train_predict_full_test8_claude_minvar1 (job 42086587)"
echo "============================================================"
