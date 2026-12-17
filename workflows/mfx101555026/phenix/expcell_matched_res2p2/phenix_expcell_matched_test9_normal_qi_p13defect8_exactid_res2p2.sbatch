#!/usr/bin/env bash
# EXACT-ID RERUN COPY (2026-12, NOT submitted): generated from the file of the same
# name without '_exactid'. Only paths/prefixes changed: input = exact-ID write-back
# (mfx_refl_writeback_epoch_0024_exactid), all outputs in NEW *_exactid* dirs.
# =============================================================
# PROPOSAL (NOT submitted): Test 9 (full_test9_normal_qi_p13defect8)
# Phenix refinement in the EXPERIMENTAL cell 54.4177 87.7088 142.0361,
# high_resolution = 2.2 A, settings identical to the 2.0 A matched Test 9 run
# (job 45560380, phenix_expcell_matched_test9_normal_qi_p13defect8.sbatch).
#
# Same as that sbatch except: 2.2 A data .eff, NEW output dir, and a
# read-only pre-flight (verify_expcell_res2p2.py --preflight) that must pass
# before phenix.refine runs -- it requires, among others, that the Test 9
# Iobs MTZ HKL list EXACTLY equals the shared FreeR MTZ HKL list.
#
# Submit (after approval):
#   sbatch phenix_expcell_matched_test9_normal_qi_p13defect8_exactid_res2p2.sbatch
# =============================================================
#SBATCH --account=lcls:prjlumine22
#SBATCH --partition=ampere
#SBATCH --qos=normal
#SBATCH --constraint=OS_VER:9.6
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=32
#SBATCH --gpus=1
#SBATCH --mem=256G
#SBATCH --time=04:00:00
#SBATCH --job-name=phenix_expcell_matched_test9_normal_qi_p13defect8_exactid_res2p2
#SBATCH --output=/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx/logs/%x_%j.out
#SBATCH --error=/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx/logs/%x_%j.err

set -eo pipefail
export PS1="${PS1:-}"
export PYTHONNOUSERSITE=1
unset PYTHONPATH

BASE=/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx
PROP=$BASE/phenix/proposal_expcell_matched
HERE=/sdf/home/t/thaoh/s3df_practice/integrator/workflows/mfx101555026/phenix/expcell_matched_res2p2
COMMON_EFF=$PROP/refine_common_expcell.eff
MODEL=$PROP/inputs/dark_final_expcell_fracscaled.pdb
VERIFY=$HERE/verify_expcell_res2p2.py

DATASET=test9
DATA_EFF=$HERE/refine_test9_normal_qi_p13defect8_exactid_expcell_res2p2.eff
MTZ=$BASE/dmin_2_SQRT_full_test9_normal_qi_p13defect8_exactid_merge/PREDICTED_merge_sqrt_full_test9_normal_qi_p13defect8_exactid_dmin2_all.mtz
FREE_MTZ=$PROP/inputs/claude_minvar1_dmin2_expcell_sharedfree.mtz
PHENIX_OUT=$BASE/phenix_results/expcell_matched_test9_normal_qi_p13defect8_exactid_dmin2_res2p2   # NEW dir; the 2.0 A result ..._dmin2 is not touched

for f in "$COMMON_EFF" "$DATA_EFF" "$MTZ" "$FREE_MTZ" "$MODEL" "$VERIFY"; do
  [[ -f "$f" ]] || { echo "ERROR: missing $f"; exit 1; }
done
[[ -e "$PHENIX_OUT" ]] && { echo "ERROR: $PHENIX_OUT exists (refusing to overwrite)"; exit 1; }

echo "============================================================"
echo "PHENIX matched refinement, experimental cell, 2.2 A — DATASET=$DATASET"
echo "Job ID: $SLURM_JOB_ID  Host: $(hostname)  Started: $(date --iso-8601=seconds)"
echo "============================================================"

# Read-only pre-flight: HKL match, labels, paths, high_resolution, output dir.
# Needs Python 3 (f-strings); phenix-1.21.2 phenix.python is too old, so run it
# with cctbx dials.python in a subshell BEFORE the Phenix env is sourced.
( unset PYTHONPATH
  source /sdf/group/lcls/ds/tools/cctbx/psana2_setup.sh
  PYTHONNOUSERSITE=1 dials.python "$VERIFY" --dataset "$DATASET" --variant exactid --preflight ) \
  || { echo "ERROR: pre-flight failed, phenix.refine NOT run"; exit 1; }

# Same install as the matched Test 8 / cctbx / Test 9 runs (42311599/42311600/45560380).
source /sdf/group/lcls/ds/tools/abismal/phenix-1.21.2-5419/phenix_env.sh
echo "phenix.refine: $(which phenix.refine)"

mkdir -p "$PHENIX_OUT"
cd "$PHENIX_OUT"
# Shared settings first, dataset-specific file second.
phenix.refine "$COMMON_EFF" "$DATA_EFF" --overwrite

LOG="$PHENIX_OUT/2026_refine_001.log"
echo "============================================================"
grep -m1 "Unit cell:" "$LOG" || true
grep -n -i "resolution range\|high_resolution" "$LOG" | head -5 || true
# Confirm which file the free flags were read from (expect the shared-free MTZ).
grep -n -i -A2 "r_free_flags\|R-free flags" "$LOG" | head -20 || true
grep -E "Start R-work|Final R-work" "$LOG" | tail -2
echo "Finished: $(date --iso-8601=seconds)"
echo "============================================================"
