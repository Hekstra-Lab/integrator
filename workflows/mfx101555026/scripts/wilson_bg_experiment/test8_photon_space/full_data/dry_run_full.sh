#!/usr/bin/env bash
# DRY RUN for the full-data Test 8-Claude run. Submits NO training job.
# Runs preflight_full.py (read-only) on a milano CPU node via srun and prints
# the exact sbatch command.
#
#   bash dry_run_full.sh                 # check the configured (corrected) chunk_dir
#   bash dry_run_full.sh --diag-prefix   # ALSO exercise every check against the
#                                        # existing PRE-FIX chunks (expected to FAIL
#                                        # the image_id 1:1 check; shows real
#                                        # steps/epoch + factory build)
set -o pipefail
REPO=/sdf/home/t/thaoh/s3df_practice/integrator
HERE="$REPO/workflows/mfx101555026/scripts/wilson_bg_experiment/test8_photon_space/full_data"
CONFIG="$REPO/workflows/mfx101555026/configs/mfx_chunked_sqrt_squareplus_full_test8_claude_minvar1.yaml"
BASE=/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx
RUN_DIR="$BASE/runs/collision_train_predict_full_test8_claude_minvar1"
PREFIX_CHUNKS="$BASE/mfx_shoebox_allruns_269_289_no275_024_rg101/chunks_sqrt_squareplus"
ENV=/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/micromamba_root/envs/integrator-dev
SBATCH_FILE="$HERE/run_full_test8_claude_minvar1.sbatch"

run_pf() {  # $1 = label, rest = extra args
    local label=$1; shift
    echo; echo "################ PRE-FLIGHT: $label"
    srun -A lcls:prjlumine22 -p milano -n1 -c16 --mem=64G -t 60 ${SRUN_EXTRA:-} bash -s -- "$@" <<EOF
export LD_LIBRARY_PATH=$ENV/lib PYTHONNOUSERSITE=1 PYTHONPATH=$REPO/src PYTHONDONTWRITEBYTECODE=1
cd "$HERE"
$ENV/bin/python preflight_full.py --config "$CONFIG" --run-dir "$RUN_DIR" --expect-epochs 25 --min-free-tb 2.0 --nproc 16 "\$@"
EOF
    echo "################ exit code ($label): $?"
}

bash -n "$SBATCH_FILE" && echo "sbatch script syntax: OK"
run_pf "configured chunk_dir"
[[ "$1" == "--diag-prefix" ]] && run_pf "DIAGNOSTIC: pre-fix chunks (NOT used for training)" --chunk-dir-override "$PREFIX_CHUNKS"

echo
echo "Exact submit command (NOT executed):"
echo "  sbatch $SBATCH_FILE"
