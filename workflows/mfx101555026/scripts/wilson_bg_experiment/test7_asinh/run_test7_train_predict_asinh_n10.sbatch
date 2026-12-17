#!/usr/bin/env bash
#SBATCH --account=lcls:prjlumine22
#SBATCH --partition=ampere
#SBATCH --qos=normal
#SBATCH --constraint=OS_VER:9.6
#SBATCH --nodes=1
#SBATCH --cpus-per-task=32
#SBATCH --gpus=1
#SBATCH --mem=256G
#SBATCH --time=0-01:00
#SBATCH --job-name=test7_train_predict_asinh_n10
#SBATCH --output=/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx/logs/test7_train_predict_asinh_n10_%j.out
#SBATCH --error=/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx/logs/test7_train_predict_asinh_n10_%j.err
#
# =============================================================================
# TEST 7 -- STAGE B: TRAIN + PREDICT ON asinh-PREPROCESSED n10 CHUNKS
# =============================================================================
# NOT YET SUBMITTED -- pending explicit approval. Requires stage A
# (run_test7_preprocess_asinh_n10.sbatch) to have completed with
# "EQUIVALENCE CHECK PASSED".
#
# Same SBATCH resources, environment, and train/predict commands as
# Test 1 (run_collision_train_predict_n10.sbatch). Only CONFIG, RUN_NAME,
# and CHUNK_DIR differ. The config differs from Test 1's only in
# data_loader.args.chunk_dir (verified in STEP 0 by a parsed-YAML diff).
#
# Steps:
#   0  pre-flight: config/chunks/B-G artifact exist; manifest transform is
#      asinh; parsed-YAML diff vs Test 1 == {data_loader.args.chunk_dir};
#      run dir does not exist.
#   1  activate integrator-cuda-dev.
#   2  integrator.train
#   3  locate last epoch checkpoint (NNNN.ckpt, not last.ckpt)
#   4  integrator.predict on that checkpoint only
#   5  verify prediction parquet
#   6  confirm frozen B/G in final checkpoint == cctbx artifact (as Tests 5/6)
#
# Writes ONLY under:
#   small_data_diagnostic/runs_n10/collision_train_predict_n10_asinh/
# Reads (never writes):
#   small_data_diagnostic/collision_chunks_n10_asinh/   (Test 7 chunks)
#   configs/mfx_chunked_sqrt_squareplus_collision_smoke_test_n10.yaml (Test 1
#     config, read only for the diff check)
# Never touches Test 1-6 chunk dirs, run dirs, configs, or any source file.
# =============================================================================

set -eo pipefail

echo "============================================================"
echo "TEST 7 stage B: train+predict n10, asinh preprocessing"
echo "Host: $(hostname)   Started: $(date)"
echo "SLURM_JOB_ID: ${SLURM_JOB_ID:-<not running under slurm>}"
echo "============================================================"

REPO=/sdf/home/t/thaoh/s3df_practice/integrator
BASE=/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx
CFG_DIR="$REPO/workflows/mfx101555026/configs"

CONFIG="$CFG_DIR/mfx_chunked_asinh_collision_smoke_test_n10.yaml"
T1_CONFIG="$CFG_DIR/mfx_chunked_sqrt_squareplus_collision_smoke_test_n10.yaml"
CHUNK_DIR="$BASE/small_data_diagnostic/collision_chunks_n10_asinh"
T1_CHUNK_DIR="$BASE/small_data_diagnostic/collision_shoeboxes_n10/chunks"

RUNS_DIR="$BASE/small_data_diagnostic/runs_n10"
RUN_NAME="collision_train_predict_n10_asinh"
RUN_DIR="$RUNS_DIR/$RUN_NAME"

mkdir -p "$BASE/logs"

echo "CONFIG:                $CONFIG"
echo "T1_CONFIG (diff only): $T1_CONFIG"
echo "CHUNK_DIR (read-only): $CHUNK_DIR"
echo "RUN_DIR (new):         $RUN_DIR"

# =========================================================================
# STEP 0 -- pre-flight
# =========================================================================
echo ""
echo "=== STEP 0: pre-flight ==="
[[ -f "$CONFIG" ]]    || { echo "ERROR: config not found: $CONFIG"; exit 1; }
[[ -f "$T1_CONFIG" ]] || { echo "ERROR: Test 1 config not found: $T1_CONFIG"; exit 1; }
[[ -f "$CHUNK_DIR/manifest.yaml" ]] || { echo "ERROR: run stage A first ($CHUNK_DIR/manifest.yaml missing)"; exit 1; }
[[ -f "$CHUNK_DIR/wilson_bg_running_sums.npy" ]] || { echo "ERROR: $CHUNK_DIR/wilson_bg_running_sums.npy missing"; exit 1; }
grep -qE '^transform:\s*asinh\s*$' "$CHUNK_DIR/manifest.yaml" || {
    echo "ERROR: $CHUNK_DIR/manifest.yaml is not transform: asinh"; exit 1; }
[[ "$CHUNK_DIR" != "$T1_CHUNK_DIR" ]] || { echo "ERROR: CHUNK_DIR is Test 1's chunk dir"; exit 1; }
if [[ -e "$RUN_DIR" ]]; then
    echo "ERROR: run directory already exists, refusing to overwrite: $RUN_DIR"; exit 1
fi
case "$CHUNK_DIR" in
    *mfx_shoebox_allruns_269_289_no275_024_rg101*|*wilson_bg_experiment/chunks_sqrt_squareplus_fixed_image_id*)
        echo "ERROR: CHUNK_DIR points at a production path"; exit 1 ;;
esac

# =========================================================================
# STEP 1 -- environment
# =========================================================================
echo ""
echo "=== STEP 1: activate integrator-cuda-dev ==="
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
cd "$REPO"
echo "python:              $(which python)"
echo "integrator.train:    $(which integrator.train)"
echo "integrator.predict:  $(which integrator.predict)"
echo "git branch: $(git -C "$REPO" branch --show-current)   commit: $(git -C "$REPO" rev-parse HEAD)"
python - <<'PY'
import torch
print("torch.cuda.is_available():", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
PY

# Parsed-YAML diff vs Test 1: the ONLY allowed difference is chunk_dir.
python - "$T1_CONFIG" "$CONFIG" "$CHUNK_DIR" <<'PY'
import sys, yaml
a = yaml.safe_load(open(sys.argv[1])); b = yaml.safe_load(open(sys.argv[2]))
def flat(d, p=""):
    o = {}
    if isinstance(d, dict):
        for k, v in d.items(): o.update(flat(v, f"{p}.{k}" if p else k))
    elif isinstance(d, list):
        for i, v in enumerate(d): o.update(flat(v, f"{p}[{i}]"))
    else: o[p] = d
    return o
fa, fb = flat(a), flat(b)
diff = sorted(k for k in set(fa) | set(fb) if fa.get(k) != fb.get(k))
print("Config keys differing from Test 1:", diff)
assert diff == ["data_loader.args.chunk_dir"], f"unexpected config differences: {diff}"
assert fb["data_loader.args.chunk_dir"] == sys.argv[3], "config chunk_dir != CHUNK_DIR"
for k, v in [("loss.args.observation_likelihood", "normal"),
             ("loss.args.wilson_bg_init", "cctbx"),
             ("loss.args.wilson_bg_trainable", False),
             ("surrogates.qi.name", "foldednormal"),
             ("trainer.max_epochs", 25),
             ("data_loader.args.batch_size", 2048)]:
    assert fb.get(k) == v, f"{k}={fb.get(k)!r}, expected {v!r}"
    print(f"  {k} = {fb[k]!r}  (== Test 1)")
print("CONFIG CHECK PASSED: identical to Test 1 except chunk_dir.")
PY
echo "Pre-flight PASSED."

# =========================================================================
# STEP 2 -- train
# =========================================================================
echo ""
echo "=== STEP 2: integrator.train ===   $(date)"
integrator.train \
  --config "$CONFIG" \
  --log-dir "$RUNS_DIR" \
  --run-name "$RUN_NAME"
echo "Training finished: $(date)"
[[ -f "$RUN_DIR/run_paths.yaml" ]] || { echo "ERROR: $RUN_DIR/run_paths.yaml missing"; exit 1; }
CKPT_DIR="$RUN_DIR/files/checkpoints"
[[ -d "$CKPT_DIR" ]] || { echo "ERROR: $CKPT_DIR missing"; exit 1; }
ls -la "$CKPT_DIR"

# =========================================================================
# STEP 3 -- last epoch checkpoint
# =========================================================================
echo ""
echo "=== STEP 3: locate last epoch checkpoint ==="
LAST_CKPT=$(find "$CKPT_DIR" -maxdepth 1 -type f -name "*.ckpt" ! -name "last.ckpt" | sort | tail -n 1)
[[ -n "$LAST_CKPT" ]] || { echo "ERROR: no epoch checkpoints in $CKPT_DIR"; exit 1; }
echo "Last epoch checkpoint: $LAST_CKPT"

# =========================================================================
# STEP 4 -- predict
# =========================================================================
echo ""
echo "=== STEP 4: integrator.predict ===   $(date)"
integrator.predict \
  --run-dir "$RUN_DIR" \
  --ckpt "$LAST_CKPT"
echo "Prediction finished: $(date)"

# =========================================================================
# STEP 5 -- verify predictions
# =========================================================================
echo ""
echo "=== STEP 5: verify prediction output ==="
PRED_DIR="$RUN_DIR/predictions"
find "$PRED_DIR" -maxdepth 2 || true
TEST_PARQUET="$PRED_DIR/test_preds_all.parquet"
[[ -f "$TEST_PARQUET" ]] || { echo "ERROR: $TEST_PARQUET missing"; exit 1; }
python3 - "$TEST_PARQUET" <<'PY'
import sys, polars as pl
df = pl.read_parquet(sys.argv[1])
print(f"{sys.argv[1]}: n_rows={df.height}")
print("columns:", df.columns)
assert "image_id" in df.columns and "qi_mean" in df.columns
print("n_unique image_id:", df["image_id"].n_unique(), "(expect 10)")
print("expect n_rows == 832 (same is_test rows as Test 1)")
PY

# =========================================================================
# STEP 6 -- frozen B/G check
# =========================================================================
echo ""
echo "=== STEP 6: confirm frozen B/G == cctbx artifact ==="
python3 - "$LAST_CKPT" "$CHUNK_DIR/wilson_bg_running_sums.npy" <<'PY'
import sys
import numpy as np, torch, torch.nn.functional as F
ckpt = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
sd = ckpt.get("state_dict", ckpt)
bg = np.load(sys.argv[2], allow_pickle=True).item()
kB = next(k for k in sd if k.endswith("raw_B_by_image.weight"))
kG = next(k for k in sd if k.endswith("raw_G_by_image.weight"))
B = F.softplus(sd[kB].squeeze(-1).double()).numpy()
G = F.softplus(sd[kG].squeeze(-1).double()).numpy()
dB = np.abs(B - bg["B_array"]).max(); dG = np.abs(G - bg["G_array"]).max()
print(f"max|dB|={dB:.6f}  max|dG|={dG:.6f}")
print("CONFIRMED frozen B/G" if max(dB, dG) < 1e-3 else "WARNING: B/G drifted -- investigate")
PY

echo ""
echo "============================================================"
echo "TEST 7 stage B COMPLETE"
echo "Run dir:         $RUN_DIR"
echo "Last checkpoint: $LAST_CKPT"
echo "Test parquet:    $TEST_PARQUET"
echo "Finished: $(date)"
echo "============================================================"
echo "Comparison (read-only):"
echo "  python $REPO/workflows/mfx101555026/scripts/wilson_bg_experiment/test7_asinh/compare_qi_vs_cctbx.py \\"
echo "    --baseline  $RUNS_DIR/collision_train_predict_n10/predictions/test_preds_all.parquet \\"
echo "    --candidate $TEST_PARQUET --baseline-name Test1 --candidate-name Test7"
