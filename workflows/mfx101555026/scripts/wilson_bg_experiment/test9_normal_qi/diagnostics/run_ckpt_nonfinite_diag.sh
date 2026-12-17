#!/bin/bash
# Phase A (READ-ONLY) runner for ckpt_nonfinite_diag.py. No training.
# Usage (interactive GPU, e.g.):
#   srun --account=lcls:prjlumine22 --partition=ampere --gpus=1 --cpus-per-task=16 \
#        --mem=96G --time=03:00:00 bash run_ckpt_nonfinite_diag.sh <out-subdir> [diag args...]
# Environment:
#   ENV_PREFIX unset -> the ORIGINAL (scratch-purged) integrator-cuda-dev via
#                       micromamba activate (diag script shims torch_shm_manager)
#   ENV_PREFIX=<path> -> that env, by prefix (e.g. the v2 replacement:
#     /sdf/data/lcls/ds/prj/prjlumine22/results/thaoh/micromamba/envs/integrator-cuda-dev-v2)
#   DIAG_SCRIPT=<file.py> -> run another diagnostic with the same env (default
#                       ckpt_nonfinite_diag.py in this directory)
set -eo pipefail
export PS1="${PS1:-}"
if [[ -z "${ENV_PREFIX:-}" ]]; then
    export MAMBA_ROOT_PREFIX=/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/micromamba_root
    eval "$(/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/hewl_1118_tutorial/micromamba/bin/micromamba shell hook --shell bash)"
    micromamba activate integrator-cuda-dev
else
    export CONDA_PREFIX="$ENV_PREFIX"
    export PATH="$ENV_PREFIX/bin:$PATH"
fi
unset PYTHONHOME
export PYTHONNOUSERSITE=1
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH=/sdf/home/t/thaoh/s3df_practice/integrator/src
export PYTHONUNBUFFERED=1
cd /sdf/home/t/thaoh/s3df_practice/integrator
OUT=/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx/smoke/test9_nan_diag/$1
shift
mkdir -p "$OUT"
HERE="$(dirname "$(readlink -f "$0")")"
SCRIPT="${DIAG_SCRIPT:-$HERE/ckpt_nonfinite_diag.py}"
echo "host $(hostname)  job ${SLURM_JOB_ID:-none}  commit $(git rev-parse --short HEAD)  out $OUT"
echo "python $(which python)  env ${ENV_PREFIX:-integrator-cuda-dev (original)}  script $SCRIPT"
python "$SCRIPT" --out-dir "$OUT" "$@" 2>&1 | tee "$OUT/diag.log"
