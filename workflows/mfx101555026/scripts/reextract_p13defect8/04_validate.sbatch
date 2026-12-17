#!/bin/bash
#SBATCH --account=lcls:prjlumine22
#SBATCH --partition=milano
#SBATCH --constraint=OS_VER:9.6
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=480G
#SBATCH --time=0-06:00
#SBATCH --job-name=p13rx_validate
#SBATCH --output=/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx/defectmask_p13_work/reextract/logs/%x_%j.out
#SBATCH --error=/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx/defectmask_p13_work/reextract/logs/%x_%j.err
# Step 4: READ-ONLY validation of the re-extracted dataset. Writes only under
# $WORK/validation_<jobid>/. Every check runs even if an earlier one fails;
# the job exits non-zero if any check failed.
set -o pipefail
source /sdf/home/t/thaoh/s3df_practice/integrator/workflows/mfx101555026/scripts/reextract_p13defect8/paths.sh
export PATH=$ENV_V2/bin:$PATH CONDA_PREFIX=$ENV_V2 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$REPO/src
export LD_LIBRARY_PATH="$ENV_V2/lib:${LD_LIBRARY_PATH:-}"
unset PYTHONHOME
cd "$REPO"
OUT=$WORK/validation_${SLURM_JOB_ID}
[[ -e "$OUT" ]] && { echo "ERROR: $OUT exists"; exit 1; }
mkdir -p "$OUT"
echo "Host $(hostname)  start $(date)  job ${SLURM_JOB_ID}  out $OUT"
rc=0

echo "=== A. image_id: merged data dir (row level) ==="
python workflows/mfx101555026/scripts/imageid_fix/validate_image_ids_dataset.py \
  --data-dir "$NEW_DATA" --expected-n-images $EXPECTED_N_IMAGES --out "$OUT/A_image_id_data_dir.json" || rc=1

echo "=== B. image_id: chunks (+ manifest, Wilson, corrected image_id_map) ==="
python workflows/mfx101555026/scripts/imageid_fix/validate_image_ids_dataset.py \
  --chunk-dir "$NEW_CHUNKS" --image-id-map "$CORR_DATA/image_id_map.parquet" \
  --expected-n-images $EXPECTED_N_IMAGES --workers 24 --out "$OUT/B_image_id_chunks.json" || rc=1

echo "=== C. tasks / merged / chunks vs July, corrected and fix-A datasets ==="
python "$HERE/compare_reextract.py" --out "$OUT/C_compare_reextract.json" --nproc 24 || rc=1

echo "=== D. V1-V7 defect-mask validator vs the unmasked corrected chunks ==="
P13_VAL_NEW_DATA_DIR="$NEW_DATA" P13_VAL_IMAGE_ID_MAP="$CORR_DATA/image_id_map.parquet" \
  python workflows/mfx101555026/scripts/defect_mask_p13/validate_defect_masked_chunks.py \
  --out-dir "$OUT/D_defect_mask_V1_V7" --nproc 24 || rc=1
python - "$OUT/D_defect_mask_V1_V7/validation_report.json" <<'PY' || rc=1
import json, sys
r = json.load(open(sys.argv[1]))
print("D PASS:", r["PASS"])
sys.exit(0 if r["PASS"] else 1)
PY

echo "VALIDATION $([[ $rc == 0 ]] && echo PASSED || echo FAILED) $(date)  reports in $OUT"
exit $rc
