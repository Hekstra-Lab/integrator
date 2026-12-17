#!/bin/bash
#SBATCH --account=lcls:prjlumine22
#SBATCH --partition=milano
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=320G
#SBATCH --time=1-00:00
#SBATCH --output=/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx/imageid_fix_fulldata/logs/%x_%j.out
#SBATCH --error=/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx/imageid_fix_fulldata/logs/%x_%j.err
# Job 2: integrator.preprocess on the CORRECTED data dir. Usage: sbatch --export=TRANSFORM=asinh,SUBDIR=chunks job2_preprocess.sbatch
# Arguments copied verbatim from the original full-data workflow (auto_preprocess.sbatch);
# only --data-dir / --out-dir differ. Production source is used unmodified (read-only).
set -eo pipefail
: "${TRANSFORM:?}" "${SUBDIR:?}"
export PS1="${PS1:-}"
REPO=/sdf/home/t/thaoh/s3df_practice/integrator
NEW=/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx/mfx_shoebox_allruns_269_289_no275_024_rg101_corrected_imageid
OLD=/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx/mfx_shoebox_allruns_269_289_no275_024_rg101
OUT="$NEW/$SUBDIR"
echo "Host $(hostname)  start $(date)  job ${SLURM_JOB_ID}  TRANSFORM=$TRANSFORM  OUT=$OUT"
case "$OUT" in "$OLD"|"$OLD"/*) echo "ERROR: OUT inside old dir"; exit 1;; esac
[[ -e "$OUT" ]] && { echo "ERROR: $OUT exists, refusing"; exit 1; }
[[ -f "$NEW/metadata.npy" && -f "$NEW/metadata_fix_report.json" ]] || { echo "ERROR: corrected metadata missing"; exit 1; }

export MAMBA_ROOT_PREFIX=/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/micromamba_root
eval "$(/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/hewl_1118_tutorial/micromamba/bin/micromamba shell hook --shell bash)"
micromamba activate integrator-cuda-dev
unset PYTHONHOME
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$REPO/src"
cd "$REPO"
echo "python: $(which python)   integrator.preprocess: $(which integrator.preprocess)"
echo "git: $(git -C "$REPO" branch --show-current) $(git -C "$REPO" rev-parse HEAD)"
echo "uncommitted diff in preprocess-path source (expect comment-only change in preprocess.py):"
git -C "$REPO" diff HEAD -- src/integrator/cli/preprocess.py src/integrator/data_loaders/ src/integrator/io/ src/integrator/utils/prepare_priors.py src/integrator/utils/prepare_wilson_bg.py

/usr/bin/time -v integrator.preprocess \
  --data-dir "$NEW" \
  --validation-split 0.2 \
  --split-seed 42 \
  --transform "$TRANSFORM" \
  --chunk-size 50000 \
  --n-bins 1 \
  --out-dir "$OUT" \
  --min-valid-pixels 10 \
  -v

echo "=== per-image Wilson B/G (same call as test7 workflow STEP 3) ==="
python3 - "$OUT" <<'PY'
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
echo "JOB2 COMPLETE $(date)"
