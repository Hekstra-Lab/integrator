#!/usr/bin/env bash
#SBATCH --partition=milano
#SBATCH --account=lcls:prjlumine22
#SBATCH --qos=normal
#SBATCH --constraint=OS_VER:8.6
#SBATCH -N 1
#SBATCH --ntasks-per-node=120
#SBATCH --time=08:00:00
#SBATCH --job-name=scale_merge_sqrt_cctbx_BG_dmin2
#SBATCH --output=/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx/logs/%x_%j.out
#SBATCH --error=/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx/logs/%x_%j.err

set -eo pipefail
export PS1="${PS1:-}"

cd /sdf/home/t/thaoh/s3df_practice/integrator/workflows/mfx101555026/combinedmask_scale_merge_phil

source /sdf/group/lcls/ds/tools/cctbx/psana2_setup.sh

echo "Starting SQRT cctbx_BG scale dmin 2.0"
mpirun cctbx.xfel.merge PREDICTED_scale_all_r269_r289__dmin2_SQRT_cctbx_BG.phil

echo "Starting SQRT cctbx_BG merge dmin 2.0"
mpirun cctbx.xfel.merge PREDICTED_merge_all_r269_r289__dmin2_SQRT_cctbx_BG.phil

echo "All done for SQRT cctbx_BG dmin 2.0"
