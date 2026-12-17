#!/bin/bash
# =============================================================================
# NOT SUBMITTED. Exact-ID write-back, stage 1 of 2 (integrator env; GPU not used, same node
# type/resources as the working export_writeback_*_p13defect8_AMPERE.sbatch).
#
#   sbatch --export=ALL,TEST=test8 exactid_01_audit_export.sbatch
#   sbatch --export=ALL,TEST=test9 exactid_01_audit_export.sbatch
#
# 1. audit-old: read-only; quantifies the float32 reflection-ID damage in the
#    OLD NPZ (preds_epoch_0024.npz) against the exact chunk mapping.
# 2. export:    re-reads the EXISTING epoch-24 prediction parquet (no new
#    prediction, no retraining) and writes preds_epoch_0024_exactid.npz with
#    exact int64 refl_ids + metadata_row, after row-by-row checks
#    (row count, ID order, H/K/L/d, metadata refl_ids / reflection_id).
# Every output is NEW; the job refuses to run if any of them exists.
# Next: check_writeback_mapping.py compare (both tests), then stage 2.
# =============================================================================
#SBATCH --account=lcls:prjlumine22
#SBATCH --partition=ampere
#SBATCH --qos=normal
#SBATCH --constraint=OS_VER:9.6
#SBATCH --nodes=1
#SBATCH --cpus-per-task=32
#SBATCH --gpus=1
#SBATCH --mem=256G
#SBATCH --time=03:00:00
#SBATCH --job-name=exactid_01_audit_export
#SBATCH --output=/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx/logs/%x_%j.out
#SBATCH --error=/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx/logs/%x_%j.err

set -eo pipefail
export PS1="${PS1:-}"

REPO=/sdf/home/t/thaoh/s3df_practice/integrator
BASE=/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx
WB=$REPO/workflows/mfx101555026/scripts/writeback

case "${TEST:-}" in
  test8) TAG=full_test8_claude_minvar1_p13defect8 ;;
  test9) TAG=full_test9_normal_qi_p13defect8 ;;
  *) echo "ERROR: set TEST=test8 or TEST=test9"; exit 1 ;;
esac

RUN_DIR=$BASE/runs/collision_train_predict_$TAG
PRED_DIR=$RUN_DIR/predictions/ckpt_epoch_0024/epoch_0024
DATA_DIR=$BASE/mfx_shoebox_allruns_269_289_no275_024_rg101_corrected_imageid_p13defect8
CHUNK_DIR=$DATA_DIR/chunks_sqrt_squareplus
OLD_NPZ=$RUN_DIR/predictions/preds_epoch_0024.npz
AUDIT_JSON=$RUN_DIR/predictions/preds_epoch_0024.float32_audit.json
NEW_NPZ=$RUN_DIR/predictions/preds_epoch_0024_exactid.npz
NEW_REPORT=$RUN_DIR/predictions/preds_epoch_0024_exactid.mapping_report.json

for p in "$PRED_DIR" "$CHUNK_DIR" "$DATA_DIR/metadata.npy"; do
  [[ -e "$p" ]] || { echo "ERROR: missing $p"; exit 1; }
done
for p in "$AUDIT_JSON" "$NEW_NPZ" "$NEW_REPORT"; do
  [[ -e "$p" ]] && { echo "ERROR: $p exists (refusing to overwrite)"; exit 1; }
done

ENV=/sdf/data/lcls/ds/prj/prjlumine22/results/thaoh/micromamba/envs/integrator-cuda-dev-v2
export PATH="$ENV/bin:$PATH"
export CONDA_PREFIX="$ENV"
unset PYTHONHOME
export PYTHONNOUSERSITE=1
export LD_LIBRARY_PATH="$ENV/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$REPO/src"
export PYTHONUNBUFFERED=1
[[ "$(which python)" == "$ENV/bin/python" ]] || { echo "ERROR: wrong python $(which python)"; exit 1; }

echo "== $TEST ($TAG)  job $SLURM_JOB_ID on $(hostname)  $(date --iso-8601=seconds)"

if [[ -f "$OLD_NPZ" ]]; then
  echo "== audit-old (read-only): $OLD_NPZ"
  # exit 0 = audit computed; the JSON says how many rows were misplaced
  python "$WB/check_writeback_mapping.py" audit-old \
      --npz "$OLD_NPZ" --chunk-dir "$CHUNK_DIR" --json "$AUDIT_JSON"
else
  echo "NOTE: old NPZ not found, skipping audit: $OLD_NPZ"
fi

echo "== export exact-ID NPZ"
/usr/bin/time -v python "$WB/export_preds_for_dials.py" \
    --ckpt-dir  "$PRED_DIR" \
    --chunk-dir "$CHUNK_DIR" \
    --metadata  "$DATA_DIR/metadata.npy" \
    --out       "$NEW_NPZ" \
    --report    "$NEW_REPORT"

ls -lh "$NEW_NPZ" "$NEW_REPORT"
echo "== done $(date --iso-8601=seconds)"
