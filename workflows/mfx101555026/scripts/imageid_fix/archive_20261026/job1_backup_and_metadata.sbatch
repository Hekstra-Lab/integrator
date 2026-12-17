#!/bin/bash
#SBATCH --account=lcls:prjlumine22
#SBATCH --partition=milano
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --cpus-per-task=48
#SBATCH --mem=400G
#SBATCH --time=0-06:00
#SBATCH --job-name=imgid_fix_job1
#SBATCH --output=/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx/imageid_fix_fulldata/logs/%x_%j.out
#SBATCH --error=/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx/imageid_fix_fulldata/logs/%x_%j.err
# Job 1: (a) READ-ONLY snapshot of old dir, (b) metadata backup, (c) corrected metadata in NEW dir.
set -euo pipefail
W=/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx/imageid_fix_fulldata
PY=/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/micromamba_root/envs/integrator-cuda-dev/bin/python
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
cd "$W/scripts"
echo "Host $(hostname)  start $(date)  job ${SLURM_JOB_ID}"
[[ -e "$W/old_snapshot_before.json" ]] && { echo "snapshot exists, refusing"; exit 1; }
echo "=== (a) snapshot old dir ==="
$PY snapshot_old.py "$W/old_snapshot_before.json"
echo "=== (b) backup old metadata ==="
$PY backup_old_metadata.py
( cd /sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx/mfx_old_metadata_backup && sha256sum --quiet -c sha256sums_backup.txt ) && echo "backup sha256sum -c: OK"
echo "=== (c) corrected metadata ==="
$PY build_corrected_metadata.py
echo "JOB1 COMPLETE $(date)"
