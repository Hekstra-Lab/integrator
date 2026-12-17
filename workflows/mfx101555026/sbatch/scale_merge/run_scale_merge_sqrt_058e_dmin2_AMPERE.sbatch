#!/usr/bin/env bash
#SBATCH --account=lcls:prjlumine22
#SBATCH --partition=ampere
#SBATCH --qos=normal
#SBATCH --constraint=OS_VER:9.6
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=32
#SBATCH --gpus=1
#SBATCH --mem=256G
#SBATCH --time=08:00:00
#SBATCH --job-name=scale_merge_sqrt_058e_dmin2
#SBATCH --output=/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx/logs/%x_%j.out
#SBATCH --error=/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx/logs/%x_%j.err

set -eo pipefail
export PS1="${PS1:-}"

PHIL_DIR=/sdf/home/t/thaoh/s3df_practice/integrator/workflows/mfx101555026/combinedmask_scale_merge_phil

cd "$PHIL_DIR"

source /sdf/group/lcls/ds/tools/cctbx/psana2_setup.sh

echo "============================================================"
echo "SQRT run 058e (run_20261009-122922_058e) — scale dmin 2.0"
echo "Job ID:  $SLURM_JOB_ID"
echo "Host:    $(hostname)"
echo "Started: $(date --iso-8601=seconds)"
echo "PHIL dir: $PHIL_DIR"
echo "============================================================"

echo "Starting scale..."
mpirun --bind-to none cctbx.xfel.merge PREDICTED_scale_sqrt_058e_dmin2.phil

echo "Starting merge..."
mpirun --bind-to none cctbx.xfel.merge PREDICTED_merge_sqrt_058e_dmin2.phil

echo "============================================================"
echo "All done for SQRT 058e dmin 2.0"
echo "Finished: $(date --iso-8601=seconds)"
echo "============================================================"
