#!/bin/bash
#SBATCH --account=lcls:prjlumine22
#SBATCH --partition=milano
#SBATCH --constraint=OS_VER:9.6
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=400G
#SBATCH --time=0-12:00
#SBATCH --job-name=p13defect8_build
#SBATCH --output=/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx/defectmask_p13_work/logs/%x_%j.out
#SBATCH --error=/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx/defectmask_p13_work/logs/%x_%j.err
# Data preparation only (NO training):
#   1. derive_defect_masked_dataset.py  -> NEW data dir (masks with the 8 px False)
#   2. integrator.preprocess, arguments verbatim from the original full-data
#      job (imageid_fix_fulldata/scripts/job2_preprocess.sbatch); only
#      --data-dir / --out-dir differ
#   3. per-image Wilson B/G artifact (same call as the original job2)
# Env: integrator-cuda-dev-v2 (verified replacement env). src/ used unmodified.
set -eo pipefail
REPO=/sdf/home/t/thaoh/s3df_practice/integrator
BASE=/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx
HERE=$REPO/workflows/mfx101555026/scripts/defect_mask_p13
OLDC=$BASE/mfx_shoebox_allruns_269_289_no275_024_rg101_corrected_imageid
NEW=$BASE/mfx_shoebox_allruns_269_289_no275_024_rg101_corrected_imageid_p13defect8
OUT=$NEW/chunks_sqrt_squareplus
ENV=/sdf/data/lcls/ds/prj/prjlumine22/results/thaoh/micromamba/envs/integrator-cuda-dev-v2
export PATH=$ENV/bin:$PATH CONDA_PREFIX=$ENV PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONPATH=$REPO/src
export LD_LIBRARY_PATH="$ENV/lib:${LD_LIBRARY_PATH:-}"
unset PYTHONHOME
cd "$REPO"
echo "Host $(hostname)  start $(date)  job ${SLURM_JOB_ID}"
echo "python $(which python)  git $(git rev-parse HEAD) $(git branch --show-current)"
git diff HEAD -- src/integrator/cli/preprocess.py src/integrator/data_loaders/ src/integrator/utils/prepare_priors.py src/integrator/utils/prepare_wilson_bg.py
case "$OUT" in "$OLDC"|"$OLDC"/*) echo "ERROR: OUT inside old dir"; exit 1;; esac

if [[ ! -f "$NEW/defect_mask_derivation_report.json" ]]; then
    echo "=== 1. derive defect-masked data dir ==="
    [[ -e "$NEW" ]] && { echo "ERROR: $NEW exists without a report (partial); inspect manually"; exit 1; }
    /usr/bin/time -v python "$HERE/derive_defect_masked_dataset.py"
fi
[[ -e "$OUT" ]] && { echo "ERROR: $OUT exists, refusing"; exit 1; }

echo "=== 2. preprocess ==="
/usr/bin/time -v python -c "import sys; from integrator.cli.preprocess import main; sys.argv[0]='integrator.preprocess'; main()" \
  --data-dir "$NEW" \
  --validation-split 0.2 \
  --split-seed 42 \
  --transform sqrt_squareplus \
  --chunk-size 50000 \
  --n-bins 1 \
  --out-dir "$OUT" \
  --min-valid-pixels 10 \
  -v

echo "=== 3. per-image Wilson B/G ==="
python - "$OUT" <<'PY'
import sys
from integrator.utils.prepare_wilson_bg import fit_wilson_bg_from_chunks
cfg = {"loss": {"name": "monochromatic_wilson",
                "args": {"image_level_wilson": True, "wilson_bg_init": "cctbx"}},
       "data_loader": {"args": {"chunk_dir": sys.argv[1]}}}
fit_wilson_bg_from_chunks(cfg)
import numpy as np
p = np.load(sys.argv[1] + "/wilson_bg_running_sums.npy", allow_pickle=True).item()
print("wilson_bg_running_sums: n_images", p["n_images"], "B shape", p["B_array"].shape)
PY
echo "BUILD COMPLETE $(date)"
