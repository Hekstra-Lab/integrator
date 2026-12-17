#!/usr/bin/env bash
# EXACT-ID RERUN COPY (2026-12, NOT submitted): generated from the file of the same
# name without '_exactid'. Only paths/prefixes changed: input = exact-ID write-back
# (mfx_refl_writeback_epoch_0024_exactid), all outputs in NEW *_exactid* dirs.
#SBATCH --account=lcls:prjlumine22
#SBATCH --partition=ampere
#SBATCH --qos=normal
#SBATCH --constraint=OS_VER:9.6
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=32
#SBATCH --gpus=1
#SBATCH --mem=256G
#SBATCH --time=04:00:00
#SBATCH --job-name=merge_sqrt_full_test8_claude_minvar1_p13defect8_exactid_dmin2
#SBATCH --output=/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx/logs/%x_%j.out
#SBATCH --error=/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx/logs/%x_%j.err

# MERGE only, split out of run_scale_merge_sqrt_full_test8_claude_minvar1_dmin2_AMPERE.sbatch
# (same resources, env and cctbx.xfel.merge call). Run tag: full_test8_claude_minvar1_p13defect8, true epoch 24.

set -eo pipefail
export PS1="${PS1:-}"

PHIL_DIR=/sdf/home/t/thaoh/s3df_practice/integrator/workflows/mfx101555026/combinedmask_scale_merge_phil
PHIL=PREDICTED_merge_sqrt_full_test8_claude_minvar1_p13defect8_exactid_dmin2.phil
IN_DIR=/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx/dmin_2_SQRT_full_test8_claude_minvar1_p13defect8_exactid
OUT_DIR=/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx/dmin_2_SQRT_full_test8_claude_minvar1_p13defect8_exactid_merge

cd "$PHIL_DIR"

# Pre-flight: phil + input present, output absent (refuse to overwrite).
[[ -f "$PHIL" ]] || { echo "ERROR: missing $PHIL_DIR/$PHIL"; exit 1; }
[[ -d "$IN_DIR" ]] || { echo "ERROR: missing input dir $IN_DIR"; exit 1; }
[[ -e "$OUT_DIR" ]] && { echo "ERROR: $OUT_DIR already exists (refusing to overwrite)"; exit 1; }
phil_val() { grep -E "^[[:space:]]*$1[[:space:]]*=" "$PHIL" | tail -1 | sed -E 's/^[^=]*=[[:space:]]*//; s/[[:space:]]+$//'; }
echo "PHIL key lines:"
grep -nE 'output_dir|prefix|input|refl|expt|d_min' "$PHIL_DIR/$PHIL"
P_IN=$(phil_val input.path); P_OUT=$(phil_val output.output_dir); P_PREFIX=$(phil_val output.prefix)
R_SUF=$(phil_val input.reflections_suffix); E_SUF=$(phil_val input.experiments_suffix)
[[ "$P_IN"  == "$IN_DIR"  ]] || { echo "ERROR: PHIL input.path ($P_IN) != IN_DIR ($IN_DIR)"; exit 1; }
[[ "$P_OUT" == "$OUT_DIR" ]] || { echo "ERROR: PHIL output.output_dir ($P_OUT) != OUT_DIR ($OUT_DIR)"; exit 1; }
[[ "$P_PREFIX" == "${PHIL%.phil}" ]] || { echo "ERROR: PHIL output.prefix ($P_PREFIX) != ${PHIL%.phil}"; exit 1; }
[[ "$P_PREFIX" == *full_test8_claude_minvar1_p13defect8* ]] || { echo "ERROR: prefix is not the Test 8-Claude p13defect8 run tag"; exit 1; }
# -type f -o -type l: write-back .expt files are symlinks to the originals.
N_REFL=$(find "$IN_DIR" -maxdepth 1 \( -type f -o -type l \) -name "*$R_SUF" | wc -l)
N_EXPT=$(find "$IN_DIR" -maxdepth 1 \( -type f -o -type l \) -name "*$E_SUF" | wc -l)
N_BROKEN=$(find "$IN_DIR" -maxdepth 1 -xtype l | wc -l)
echo "Input: $N_REFL *$R_SUF, $N_EXPT *$E_SUF, $N_BROKEN broken symlinks in $IN_DIR"
[[ "$N_REFL" -gt 0 && "$N_EXPT" -gt 0 ]] || { echo "ERROR: no input *$R_SUF / *$E_SUF files"; exit 1; }
[[ "$N_BROKEN" -eq 0 ]] || { echo "ERROR: broken symlinks in $IN_DIR"; exit 1; }
echo "Pre-flight OK: PHIL paths/prefix match, inputs present, output clear."

source /sdf/group/lcls/ds/tools/cctbx/psana2_setup.sh

# Ignore ~/.local site-packages: a user-installed pyarrow (needs NumPy>=2)
# shadowed the cctbx env and broke `import sklearn` -> dials cosym (job 42294593).
export PYTHONNOUSERSITE=1
unset PYTHONPATH

echo "============================================================"
echo "SQRT full_test8_claude_minvar1_p13defect8 (true epoch 24) — merge dmin 2.0"
echo "Job ID:  $SLURM_JOB_ID"
echo "Host:    $(hostname)"
echo "Started: $(date --iso-8601=seconds)"
echo "PHIL:    $PHIL_DIR/$PHIL"
echo "Input:   $IN_DIR"
echo "Output:  $OUT_DIR"
echo "============================================================"

mpirun --bind-to none cctbx.xfel.merge "$PHIL"

echo "============================================================"
echo "Merge done for SQRT full_test8_claude_minvar1_p13defect8 dmin 2.0"
echo "Finished: $(date --iso-8601=seconds)"
ls -lh "$OUT_DIR" | head -20 || true   # listing only; ls can get SIGPIPE (13) from head
echo "============================================================"
