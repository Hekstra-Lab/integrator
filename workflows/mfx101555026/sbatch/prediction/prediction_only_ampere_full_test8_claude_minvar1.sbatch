#!/bin/bash
#SBATCH --account=lcls:prjlumine22
#SBATCH --partition=ampere
#SBATCH --qos=normal
#SBATCH --constraint=OS_VER:9.6
#SBATCH --nodes=1
#SBATCH --cpus-per-task=32
#SBATCH --gpus=1
#SBATCH --mem=256G
#SBATCH --time=0-04:00
#SBATCH --job-name=full_test8_claude_minvar1_prediction
#SBATCH --output=/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx/logs/%x_%j.out
#SBATCH --error=/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx/logs/%x_%j.err
#
# Prediction-only job for full-data Test 8-Claude obs_min_var=1.0
# (training job 42086587). Modeled on prediction_only_ampere_sqrt.sbatch.
#
# Training completed 25 epochs, but checkpoint FILENAMES are off by up to one
# (the logged "epoch" metric collides with the "{epoch:04d}" filename
# template), so the true final epoch-24 model is in epoch=0023.ckpt
# (stored epoch=24, global_step=1151475; last.ckpt -> it). The training
# job's STEP 2 crashed looking for epoch=0024.ckpt; predict never ran.
#
# predict.py labels outputs from the FILENAME, so this job:
#   1. verifies epoch=0023.ckpt really is epoch 24 (+ obs_min_var, B/G frozen)
#   2. makes files/checkpoints_true_epoch/epoch=0024.ckpt -> ../checkpoints/epoch=0023.ckpt
#   3. predicts via run_test8_full.py (Test 8 loss registry injection)
#   4. verifies test_preds_all.parquet (rows, columns, epoch == 24)
# Original checkpoints are not modified.

set -eo pipefail
export PS1="${PS1:-}"

###############################################################################
# Paths
###############################################################################

REPO=/sdf/home/t/thaoh/s3df_practice/integrator
BASE=/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx
HERE="$REPO/workflows/mfx101555026/scripts/wilson_bg_experiment/test8_photon_space/full_data"
CONFIG="$REPO/workflows/mfx101555026/configs/mfx_chunked_sqrt_squareplus_full_test8_claude_minvar1.yaml"

RUN_DIR="$BASE/runs/collision_train_predict_full_test8_claude_minvar1"
CKPT_DIR="$RUN_DIR/files/checkpoints"
SRC_CKPT="$CKPT_DIR/epoch=0023.ckpt"           # holds TRUE epoch 24
TRUE_DIR="$RUN_DIR/files/checkpoints_true_epoch"
TRUE_CKPT="$TRUE_DIR/epoch=0024.ckpt"
OUT="$RUN_DIR/predictions/ckpt_epoch_0024"

TRUE_EPOCH=24
EXPECT_STEP=1151475                             # 25 x 46059

LOGS_DIR="$BASE/logs"
RUN_DIR_FILE="$LOGS_DIR/prediction_run_dir_${SLURM_JOB_ID}.txt"
TIMING_FILE="$LOGS_DIR/prediction_timing_${SLURM_JOB_ID}.txt"

mkdir -p "$LOGS_DIR"

###############################################################################
# Validate paths
###############################################################################

for f in "$CONFIG" "$SRC_CKPT" "$HERE/run_test8_full.py"; do
    [[ -f "$f" ]] || { echo "ERROR: missing $f"; exit 1; }
done
[[ -d "$RUN_DIR" ]] || { echo "ERROR: missing $RUN_DIR"; exit 1; }
[[ "$(readlink -f "$CKPT_DIR/last.ckpt")" == "$(readlink -f "$SRC_CKPT")" ]] \
    || { echo "ERROR: last.ckpt does not point to $SRC_CKPT"; exit 1; }

###############################################################################
# Helper
###############################################################################

format_seconds() {
    local total_seconds="$1"

    printf "%02d:%02d:%02d" \
        $((total_seconds / 3600)) \
        $(((total_seconds % 3600) / 60)) \
        $((total_seconds % 60))
}

###############################################################################
# Activate integrator-cuda-dev
###############################################################################

cd "$REPO"

export MAMBA_ROOT_PREFIX=/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/micromamba_root

eval "$(
    /sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/hewl_1118_tutorial/micromamba/bin/micromamba \
        shell hook --shell bash
)"

micromamba activate integrator-cuda-dev

unset PYTHONHOME
export PYTHONNOUSERSITE=1
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$REPO/src"
export PYTHONUNBUFFERED=1

###############################################################################
# Environment checks
###############################################################################

JOB_START_EPOCH=$(date +%s)
JOB_START_TEXT=$(date --iso-8601=seconds)

echo "============================================================"
echo "Job ID:            $SLURM_JOB_ID"
echo "Host:              $(hostname)"
echo "Started:           $JOB_START_TEXT"
echo "Commit:            $(git -C "$REPO" rev-parse --short HEAD)"
echo "Run directory:     $RUN_DIR"
echo "Source checkpoint: $SRC_CKPT (true epoch $TRUE_EPOCH)"
echo "Python:            $(which python)"
echo "============================================================"

python - <<'PY'
import torch

print("CUDA available:", torch.cuda.is_available())
print("GPU count:", torch.cuda.device_count())

if not torch.cuda.is_available():
    raise RuntimeError("CUDA is not available")

print("GPU:", torch.cuda.get_device_name(0))
print("PyTorch CUDA version:", torch.version.cuda)
PY

nvidia-smi

echo "$RUN_DIR" > "$RUN_DIR_FILE"

###############################################################################
# STEP 1: verify checkpoint (fatal)
###############################################################################

echo ""; echo "=== STEP 1: verify checkpoint ==="
CHUNK_DIR=$(python -c "import yaml;print(yaml.safe_load(open('$CONFIG'))['data_loader']['args']['chunk_dir'])")
python - "$SRC_CKPT" "$TRUE_EPOCH" "$EXPECT_STEP" "$CHUNK_DIR/wilson_bg_running_sums.npy" "$RUN_DIR" <<'PY'
import sys, json
import numpy as np, torch, torch.nn.functional as F
ckpt, true_ep, exp_step, art, run_dir = sys.argv[1:]
true_ep, exp_step = int(true_ep), int(exp_step)
ck = torch.load(ckpt, map_location="cpu", weights_only=False)
ep, gs = int(ck["epoch"]), int(ck["global_step"])
print(f"  {ckpt.split('/')[-1]}: stored epoch={ep} global_step={gs}")
assert ep == true_ep and gs == exp_step, (ep, gs)
spe = gs // (ep + 1)
assert spe * (ep + 1) == gs
def find(o, key):
    if isinstance(o, dict):
        for k, v in o.items():
            if k == key: yield v
            yield from find(v, key)
    elif isinstance(o, (list, tuple)):
        for v in o: yield from find(v, key)
hp = dict(ck.get("hyper_parameters", {}) or {})
for key, want in (("obs_min_var", 1.0), ("photon_mode", "claude_latent"), ("gain_source", "wavelength")):
    vals = {str(v) for v in find(hp, key)}
    print(f"  ckpt hparams {key}: {sorted(vals) or 'not recorded'}")
    if vals: assert vals == {str(want)}, (key, vals)
sd = ck["state_dict"]; a = np.load(art, allow_pickle=True).item()
kB = [k for k in sd if k.endswith("raw_B_by_image.weight")][0]
kG = [k for k in sd if k.endswith("raw_G_by_image.weight")][0]
B = F.softplus(sd[kB].squeeze(-1).double()).numpy(); G = F.softplus(sd[kG].squeeze(-1).double()).numpy()
dB = np.abs(B - a["B_array"]).max(); dG = np.abs(G - a["G_array"]).max()
print(f"  n_images={len(B)}  max|dB|={dB:.2e}  max|dG|={dG:.2e}")
assert len(B) == len(a["B_array"])
assert dB < 1e-3 and dG < 1e-3 * max(1.0, float(np.abs(a["G_array"]).max())), "B/G moved"
json.dump({"optimizer_steps": gs, "steps_per_epoch": spe, "total_epochs": ep + 1, "obs_min_var": 1.0,
           "final_checkpoint_file": ckpt.split('/')[-1], "final_checkpoint_true_epoch": ep,
           "note": "checkpoint filenames off by up to one (logged 'epoch' metric vs filename template)",
           "n_images": int(len(B)),
           "B_G_frozen_max_abs_dB": float(dB), "B_G_frozen_max_abs_dG": float(dG)},
          open(f"{run_dir}/test8_step_summary.json", "w"), indent=2)
print(f"  CONFIRMED: true epoch {ep}, {gs} steps = {ep + 1} x {spe}; B/G frozen.")
PY

###############################################################################
# STEP 2: true-epoch symlink
###############################################################################

echo ""; echo "=== STEP 2: true-epoch symlink ==="
mkdir -p "$TRUE_DIR"
if [[ -e "$TRUE_CKPT" || -L "$TRUE_CKPT" ]]; then
    [[ "$(readlink -f "$TRUE_CKPT")" == "$(readlink -f "$SRC_CKPT")" ]] \
        || { echo "ERROR: $TRUE_CKPT exists and points elsewhere"; exit 1; }
else
    ln -s ../checkpoints/epoch=0023.ckpt "$TRUE_CKPT"
fi
ls -l "$TRUE_CKPT"

###############################################################################
# STEP 3: predict
###############################################################################

if [[ -d "$OUT" ]] && [[ -n "$(ls -A "$OUT")" ]]; then
    MOVED="${OUT}.moved_by_${SLURM_JOB_ID}"
    echo "WARNING: $OUT is non-empty; moving to $MOVED"
    mv "$OUT" "$MOVED"
fi

PREDICT_START_EPOCH=$(date +%s)
PREDICT_START_TEXT=$(date --iso-8601=seconds)

echo ""
echo "============================================================"
echo "=== STEP 3: predict"
echo "Prediction started: $PREDICT_START_TEXT"
echo "Checkpoint:         $TRUE_CKPT"
echo "Out dir:            $OUT"
echo "Free on scratch:    $(df -h "$BASE" | awk 'NR==2{print $4}')"
echo "============================================================"

python "$HERE/run_test8_full.py" --mode predict \
    --run-dir "$RUN_DIR" \
    --ckpt "$TRUE_CKPT" \
    --out-dir "$OUT" \
    --batch-size 2048

PREDICT_END_EPOCH=$(date +%s)
PREDICT_END_TEXT=$(date --iso-8601=seconds)
PREDICT_SECONDS=$((PREDICT_END_EPOCH - PREDICT_START_EPOCH))

echo "Prediction finished: $PREDICT_END_TEXT"
echo "Prediction elapsed:  $(format_seconds "$PREDICT_SECONDS")  size $(du -sh "$OUT" | cut -f1)"

###############################################################################
# STEP 4: verify predictions
###############################################################################

echo ""; echo "=== STEP 4: verify predictions ==="
python - "$OUT/test_preds_all.parquet" "$TRUE_EPOCH" <<'PY'
import sys, polars as pl
f, ep = sys.argv[1], int(sys.argv[2])
lf = pl.scan_parquet(f)
cols = lf.collect_schema().names()
for c in ("qi_mean", "qbg_mean", "wavelength", "background.mean", "intensity.sum.value", "source_refl", "epoch"):
    assert c in cols, c
n = lf.select(pl.len()).collect().item()
ni = lf.select(pl.col("image_id").n_unique()).collect().item()
eps = lf.select(pl.col("epoch").unique()).collect()["epoch"].to_list()
print(f"  test rows={n:,}  unique image_id={ni:,}  epoch values={eps}")
assert n > 0 and eps == [ep], eps
print("  CONFIRMED: test predictions written, labeled epoch", ep)
PY

###############################################################################
# Timing summary
###############################################################################

JOB_END_EPOCH=$(date +%s)
JOB_END_TEXT=$(date --iso-8601=seconds)
TOTAL_SECONDS=$((JOB_END_EPOCH - JOB_START_EPOCH))

{
    echo "Job ID: $SLURM_JOB_ID"
    echo "Run directory: $RUN_DIR"
    echo "Prediction checkpoint: $TRUE_CKPT -> $SRC_CKPT (true epoch $TRUE_EPOCH)"
    echo "Predictions: $OUT"

    echo "Job started: $JOB_START_TEXT"
    echo "Prediction started: $PREDICT_START_TEXT"
    echo "Prediction finished: $PREDICT_END_TEXT"
    echo "Job finished: $JOB_END_TEXT"

    echo "Prediction seconds: $PREDICT_SECONDS"
    echo "Prediction elapsed: $(format_seconds "$PREDICT_SECONDS")"

    echo "Total seconds: $TOTAL_SECONDS"
    echo "Total elapsed: $(format_seconds "$TOTAL_SECONDS")"
} | tee "$TIMING_FILE"

echo
echo "Prediction finished successfully."
echo "Timing summary: $TIMING_FILE"
echo "Run directory file: $RUN_DIR_FILE"
