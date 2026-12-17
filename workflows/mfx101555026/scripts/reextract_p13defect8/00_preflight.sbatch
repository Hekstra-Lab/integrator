#!/bin/bash
#SBATCH --account=lcls:prjlumine22
#SBATCH --partition=milano
#SBATCH --constraint=OS_VER:9.6
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=0-00:45
#SBATCH --job-name=p13rx_preflight
#SBATCH --output=/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx/defectmask_p13_work/reextract/logs/%x_%j.out
#SBATCH --error=/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx/defectmask_p13_work/reextract/logs/%x_%j.err
# Step 0 of the full-data p13defect8 re-extraction (see README.md).
#  - calibration DB TLS certificate valid (blocked since 2026-11-01)
#  - inputs present, new mask sha256, new outputs absent
#  - 2-file smoke extraction with the NEW mask (writes only to WORK/preflight_smoke)
#    compared with the July task-0 output: counts bit-identical (calibration
#    unchanged), masks = July masks minus the 8 defect pixels.
# Chain the extraction with --dependency=afterok:<this job> so it never starts if this fails.
set -eo pipefail
source /sdf/home/t/thaoh/s3df_practice/integrator/workflows/mfx101555026/scripts/reextract_p13defect8/paths.sh
source /sdf/group/lcls/ds/tools/cctbx/psana2_setup.sh
ulimit -n 65535
export PYTHONPATH=$REPO/src:$PYTHONPATH
cd "$REPO"
echo "Host $(hostname)  start $(date)  job ${SLURM_JOB_ID}  git $(git rev-parse HEAD)"
SMOKE=$WORK/preflight_smoke_${SLURM_JOB_ID}
[[ -e "$SMOKE" ]] && { echo "ERROR: $SMOKE exists"; exit 1; }

# 2-file smoke extraction, same settings as the 16-task script
dials.python src/integrator/cli/make_shoeboxes.py \
  --mfx --data-dir "$DATA_DIR" --out-dir "$SMOKE" \
  --mfx-pattern "*_integrated.refl" --start-file 0 --max-files 2 \
  --detector-mask "$NEW_MASK" \
  --w 25 --h 25 --d 1 --counts-dtype float32 --write-chunk-size 10000 --no-mask-overlap \
  || echo "smoke extraction FAILED (see above; expected while the calib DB certificate is expired)"

dials.python "$HERE/preflight_check.py" --smoke-dir "$SMOKE" \
  --new-paths "$TASK_BASE" "$NEW_DATA" \
  --out "$WORK/preflight_${SLURM_JOB_ID}.json"
echo "PREFLIGHT PASSED $(date)"
