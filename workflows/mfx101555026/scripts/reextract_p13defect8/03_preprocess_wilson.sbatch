#!/bin/bash
#SBATCH --account=lcls:prjlumine22
#SBATCH --partition=milano
#SBATCH --constraint=OS_VER:9.6
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=320G
#SBATCH --time=0-12:00
#SBATCH --job-name=p13rx_preprocess
#SBATCH --output=/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx/defectmask_p13_work/reextract/logs/%x_%j.out
#SBATCH --error=/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx/defectmask_p13_work/reextract/logs/%x_%j.err
# Step 3: integrator.preprocess + per-image Wilson B/G on the re-extracted, merged data.
# Arguments verbatim from the corrected full-data job (imageid_fix/archive_20261026/
# job2_preprocess.sbatch) and the p13defect8 build. 16 CPUs on purpose: the same
# thread count as the corrected-imageid preprocess, so bg_prior_1.npy is
# reproduced bit-for-bit (its float32 reductions depend on the thread count).
set -eo pipefail
source /sdf/home/t/thaoh/s3df_practice/integrator/workflows/mfx101555026/scripts/reextract_p13defect8/paths.sh
export PATH=$ENV_V2/bin:$PATH CONDA_PREFIX=$ENV_V2 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONPATH=$REPO/src
export LD_LIBRARY_PATH="$ENV_V2/lib:${LD_LIBRARY_PATH:-}"
unset PYTHONHOME
cd "$REPO"
echo "Host $(hostname)  start $(date)  job ${SLURM_JOB_ID}  python $(which python)  git $(git rev-parse HEAD)"
git diff HEAD -- src/integrator/cli/preprocess.py src/integrator/data_loaders/ src/integrator/utils/prepare_priors.py src/integrator/utils/prepare_wilson_bg.py
[[ -f "$NEW_DATA/merge_report.json" && -f "$NEW_DATA/metadata.npy" ]] || { echo "ERROR: merged data missing in $NEW_DATA"; exit 1; }
[[ -e "$NEW_CHUNKS" ]] && { echo "ERROR: $NEW_CHUNKS exists, refusing"; exit 1; }
python -c "import torch; print('torch threads', torch.get_num_threads())"

echo "=== preprocess ==="
/usr/bin/time -v python -c "import sys; from integrator.cli.preprocess import main; sys.argv[0]='integrator.preprocess'; main()" \
  --data-dir "$NEW_DATA" \
  --validation-split 0.2 \
  --split-seed 42 \
  --transform sqrt_squareplus \
  --chunk-size 50000 \
  --n-bins 1 \
  --out-dir "$NEW_CHUNKS" \
  --min-valid-pixels 10 \
  -v

echo "=== per-image Wilson B/G ==="
python - "$NEW_CHUNKS" <<'PY'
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
echo "PREPROCESS COMPLETE $(date)"
