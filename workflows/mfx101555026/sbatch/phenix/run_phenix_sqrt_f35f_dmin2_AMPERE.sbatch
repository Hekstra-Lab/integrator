#!/usr/bin/env bash
# =============================================================
# TO ADAPT FOR A NEW RUN: replace all occurrences of the run
# tag (f35f) with the new tag, and create matching .eff files:
#   phenix/extend_sqrt_<TAG>_rfree.eff
#   phenix/2026_refine-sqrt_<TAG>_dmin2.eff
# Lines marked  # <-- UPDATE  must be changed for each new run.
# =============================================================
#SBATCH --account=lcls:prjlumine22
#SBATCH --partition=ampere
#SBATCH --qos=normal
#SBATCH --constraint=OS_VER:9.6
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=32
#SBATCH --gpus=1
#SBATCH --mem=256G
#SBATCH --time=08:00:00
#SBATCH --job-name=phenix_sqrt_f35f_dmin2                                    # <-- UPDATE (run tag)
#SBATCH --output=/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx/logs/%x_%j.out
#SBATCH --error=/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx/logs/%x_%j.err

set -eo pipefail
export PS1="${PS1:-}"

BASE=/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx
REPO=/sdf/home/t/thaoh/s3df_practice/integrator/workflows/mfx101555026

EXTEND_EFF="$REPO/phenix/extend_sqrt_f35f_rfree.eff"                         # <-- UPDATE (run tag)
REFINE_EFF="$REPO/phenix/2026_refine-sqrt_f35f_dmin2.eff"                    # <-- UPDATE (run tag)
MTZ_ALL="$BASE/dmin_2_SQRT_f35f_merge/PREDICTED_merge_sqrt_f35f_dmin2_all.mtz"    # <-- UPDATE (run tag)
MTZ_RFREE="$BASE/dmin_2_SQRT_f35f_merge/PREDICTED_merge_sqrt_f35f_dmin2_with_rfree.mtz"  # <-- UPDATE (run tag)
PHENIX_OUT="$BASE/phenix_results/sqrt_f35f_dmin2"                            # <-- UPDATE (run tag)

echo "============================================================"
echo "PHENIX refinement — SQRT f35f dmin 2.0"                                # <-- UPDATE (run tag)
echo "Job ID:  $SLURM_JOB_ID"
echo "Host:    $(hostname)"
echo "Started: $(date --iso-8601=seconds)"
echo "============================================================"

# --- STEP 1: Extend FreeR_flag into f35f MTZ ---
# Why: final.mtz does not have FreeR flags for all reflections in the merged MTZ.
#      This step extends/maps the flags to cover them all.
# NOTE: do NOT source any environment here — use the full path to iotbx directly.
echo "Step 1: extending FreeR_flag..."
/sdf/group/lcls/ds/tools/cctbx/ccp4-9/bin/iotbx.reflection_file_editor "$EXTEND_EFF"

echo "Verifying extended MTZ..."
ls -lh "$MTZ_RFREE"

# --- STEP 2: Activate Phenix and run refinement ---
# NOTE: french_wilson_scale = False is set in the .eff — correct for Integrator data.
echo "Step 2: activating Phenix..."
source /sdf/group/lcls/ds/tools/abismal/setup_phenix.sh

mkdir -p "$PHENIX_OUT"

echo "Running phenix.refine..."
phenix.refine "$REFINE_EFF"

# --- STEP 3: Check R-work / R-free ---
echo "============================================================"
echo "R-work / R-free summary:"
grep -i 'r_work\|r_free' "$PHENIX_OUT/2026_refine_001.log" | tail -5
echo "============================================================"
echo "All done — SQRT f35f dmin 2.0"                                         # <-- UPDATE (run tag)
echo "Finished: $(date --iso-8601=seconds)"
echo "============================================================"
