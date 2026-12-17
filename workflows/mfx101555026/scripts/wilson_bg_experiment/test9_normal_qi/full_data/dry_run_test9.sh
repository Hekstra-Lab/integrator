#!/usr/bin/env bash
# DRY RUN for the full-data Test 9 run. Submits NO training job.
# Runs preflight_test9.py (read-only) against the REAL full-data config and
# corrected chunks on a milano CPU node via srun, then prints the exact
# sbatch command (NOT executed).
#
#   bash dry_run_test9.sh
set -o pipefail
REPO=/sdf/home/t/thaoh/s3df_practice/integrator
HERE="$REPO/workflows/mfx101555026/scripts/wilson_bg_experiment/test9_normal_qi/full_data"
CONFIG="$REPO/workflows/mfx101555026/configs/mfx_chunked_sqrt_squareplus_full_test9_normal_qi.yaml"
BASE=/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx
RUN_DIR="$BASE/runs/collision_train_predict_full_test9_normal_qi"
ENV=/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/micromamba_root/envs/integrator-dev
SBATCH_FILE="$HERE/run_full_test9_normal_qi.sbatch"
OUT_JSON="${OUT_JSON:-/dev/null}"

bash -n "$SBATCH_FILE" && echo "sbatch script syntax: OK"
echo; echo "################ PRE-FLIGHT (full data)"
srun -A lcls:prjlumine22 -p milano -n1 -c16 --mem=96G -t 90 ${SRUN_EXTRA:-} bash -s <<EOF
export LD_LIBRARY_PATH=$ENV/lib PYTHONNOUSERSITE=1 PYTHONPATH=$REPO/src PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
cd "$HERE"
$ENV/bin/python preflight_test9.py --config "$CONFIG" --run-dir "$RUN_DIR" \
    --expect-epochs 25 --min-free-tb 2.0 --nproc 16 --out-json "$OUT_JSON"
EOF
echo "################ exit code: $?"
echo
echo "Exact submit command (NOT executed):"
echo "  sbatch $SBATCH_FILE"
