#!/bin/bash
# =============================================================================
# NOT SUBMITTED. Exact-ID write-back, stage 2 of 2 (cctbx / dials.python).
#
# Only after stage 1 for BOTH tests and a passing
#   check_writeback_mapping.py compare <test8 npz> <test9 npz>
# Pass the common mapping_sha256 so both tests are forced onto one mapping:
#
#   sbatch --export=ALL,TEST=test8,MAPPING_SHA=<sha> exactid_02_writeback.sbatch
#   sbatch --export=ALL,TEST=test9,MAPPING_SHA=<sha> exactid_02_writeback.sbatch
#
# Runs --plan-only first (all mapping checks, writes nothing), then writes the
# NEW dir mfx_refl_writeback_epoch_0024_exactid (+ .writeback_report.json next
# to it). Source .refl rows without a prediction are dropped (never left with
# CCTBX intensities). The old mfx_refl_writeback_epoch_0024 is not touched.
# =============================================================================
#SBATCH --account=lcls:prjlumine22
#SBATCH --partition=ampere
#SBATCH --qos=normal
#SBATCH --constraint=OS_VER:9.6
#SBATCH --nodes=1
#SBATCH --cpus-per-task=32
#SBATCH --gpus=1
#SBATCH --mem=256G
#SBATCH --time=04:00:00
#SBATCH --job-name=exactid_02_writeback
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
[[ "${MAPPING_SHA:-}" =~ ^[0-9a-f]{64}$ ]] || { echo "ERROR: set MAPPING_SHA (64 hex) from the compare step"; exit 1; }

RUN_DIR=$BASE/runs/collision_train_predict_$TAG
NPZ=$RUN_DIR/predictions/preds_epoch_0024_exactid.npz
DATA_DIR=$BASE/mfx_shoebox_allruns_269_289_no275_024_rg101_corrected_imageid_p13defect8
REFL_DIR=$BASE/all_runs_269_289_no275_024_rg101_integrated
WB_OUT=$RUN_DIR/predictions/mfx_refl_writeback_epoch_0024_exactid

for p in "$NPZ" "$DATA_DIR/metadata.npy" "$REFL_DIR"; do
  [[ -e "$p" ]] || { echo "ERROR: missing $p"; exit 1; }
done
for p in "$WB_OUT" "$WB_OUT.writeback_report.json"; do
  [[ -e "$p" ]] && { echo "ERROR: $p exists (refusing to overwrite)"; exit 1; }
done

unset PYTHONHOME PYTHONNOUSERSITE LD_LIBRARY_PATH PYTHONPATH
hash -r
source /sdf/group/lcls/ds/tools/cctbx/psana2_setup.sh
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1

ARGS=(--npz "$NPZ" --metadata "$DATA_DIR/metadata.npy" --refl-dir "$REFL_DIR"
      --out-dir "$WB_OUT" --expected-mapping-sha256 "$MAPPING_SHA" --unpredicted drop)

echo "== $TEST ($TAG)  job $SLURM_JOB_ID on $(hostname)  $(date --iso-8601=seconds)"
echo "== plan-only"
dials.python "$WB/run_writeback_dials_only.py" "${ARGS[@]}" --plan-only
echo "== write-back"
/usr/bin/time -v dials.python "$WB/run_writeback_dials_only.py" "${ARGS[@]}"

echo "files: $(find "$WB_OUT" -maxdepth 1 -name '*.refl' | wc -l) .refl, $(find "$WB_OUT" -maxdepth 1 -name '*.expt' | wc -l) .expt, $(find "$WB_OUT" -maxdepth 1 -xtype l | wc -l) broken links"
echo "== done $(date --iso-8601=seconds)"
