#!/usr/bin/env bash
#SBATCH --account=lcls:prjlumine22
#SBATCH --partition=ampere
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --cpus-per-task=10
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=96G
#SBATCH --time=0-06:00
#SBATCH --job-name=test8_photon
#SBATCH --output=/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx/logs/test8_photon_%x_%j.out
#SBATCH --error=/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx/logs/test8_photon_%x_%j.err
#
# =============================================================================
# TEST 8 -- photon-space observation likelihood, n10 collision frames,
#           10,100 optimizer steps. ONE script for all four variants.
# =============================================================================
# Submit (one job per variant):
#   sbatch --job-name=test8_baseline      --export=ALL,VARIANT=baseline      run_test8_train_predict.sbatch
#   sbatch --job-name=test8_kevin         --export=ALL,VARIANT=kevin         run_test8_train_predict.sbatch
#   sbatch --job-name=test8_kevin_control --export=ALL,VARIANT=kevin_control run_test8_train_predict.sbatch
#   sbatch --job-name=test8_claude        --export=ALL,VARIANT=claude        run_test8_train_predict.sbatch
#
# VARIANT    loss                               gain                      qi/qbg units
# baseline   production monochromatic_wilson    9.5 (hard-coded)          detector
# kevin      Test8 kevin_literal (rate/gain)    12.398419843/wavelength   detector
# kevin_control  Test8 kevin_literal           FIXED 9.75 (Kevin's value, NOT calibrated)  detector
# claude     Test8 claude_latent (rate as-is)   12.398419843/wavelength   PHOTONS
#
# Everything else is identical to Test 1 (same 10 frames, corrected
# image_id, sqrt_squareplus chunks, split, FoldedNormal qi, cctbx B/G
# frozen, Adam lr 1e-3, batch 2048, architecture). Only differences vs
# Test 1 config: max_epochs 25 -> 2525, checkpoint every 25 epochs,
# +2 output-only predict columns (wavelength, background.mean).
# seed 42 for every variant (identical init + batch order).
#
# Steps: n_train=6821, batch 2048 -> 4 optimizer steps/epoch (verified
# on the real dataloader by validate_test8_cpu.py V4).
# 2525 epochs x 4 = 10,100 steps.
#
# Prediction: 4 checkpoints only
#   step   100 = epoch=0024.ckpt  (== Test 1 training length)
#   step  1000 = epoch=0249.ckpt
#   step  5000 = epoch=1249.ckpt
#   step 10100 = epoch=2524.ckpt  (final)
#
# NO production source file is modified. The Test-8 loss key exists only
# in-memory, injected by run_test8.py.
# Writes ONLY under runs_n10/collision_train_predict_n10_test8_<VARIANT>/.
# =============================================================================

set -eo pipefail

VARIANT="${VARIANT:-}"
case "$VARIANT" in
    baseline)      EXPECT_LOSS="monochromatic_wilson";             EXPECT_MODE="";              EXPECT_GAIN="" ;;
    kevin)         EXPECT_LOSS="monochromatic_wilson_test8_photon"; EXPECT_MODE="kevin_literal"; EXPECT_GAIN="wavelength" ;;
    kevin_control) EXPECT_LOSS="monochromatic_wilson_test8_photon"; EXPECT_MODE="kevin_literal"; EXPECT_GAIN="fixed" ;;
    claude)        EXPECT_LOSS="monochromatic_wilson_test8_photon"; EXPECT_MODE="claude_latent"; EXPECT_GAIN="wavelength" ;;
    *) echo "ERROR: set VARIANT to baseline|kevin|kevin_control|claude (got '${VARIANT}')"; exit 1 ;;
esac

REPO=/sdf/home/t/thaoh/s3df_practice/integrator
BASE=/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx
CONFIG="$REPO/workflows/mfx101555026/configs/mfx_chunked_sqrt_squareplus_collision_n10_test8_${VARIANT}.yaml"
CHUNK_DIR="$BASE/small_data_diagnostic/collision_shoeboxes_n10/chunks"
TEST8_DIR="$REPO/workflows/mfx101555026/scripts/wilson_bg_experiment/test8_photon_space"
RUNS_DIR="$BASE/small_data_diagnostic/runs_n10"
RUN_NAME="collision_train_predict_n10_test8_${VARIANT}"
RUN_DIR="$RUNS_DIR/$RUN_NAME"
SEED=42
EXPECT_STEPS=10100
EXPECT_EPOCHS=2525
STEPS_PER_EPOCH=4
PRED_EPOCHS=(24 249 1249 2524)

echo "============================================================"
echo "TEST 8 VARIANT=$VARIANT"
echo "Host: $(hostname)   Started: $(date)   SLURM_JOB_ID: ${SLURM_JOB_ID:-none}"
echo "Commit: $(git -C "$REPO" rev-parse --short HEAD) (branch $(git -C "$REPO" branch --show-current))"
echo "CONFIG:  $CONFIG"
echo "RUN_DIR: $RUN_DIR"
echo "============================================================"

# ---------------------------------------------------------------- STEP 0
echo ""; echo "=== STEP 0: pre-flight checks ==="
for f in "$CONFIG" "$TEST8_DIR/run_test8.py" "$TEST8_DIR/photon_space_likelihood.py" \
         "$CHUNK_DIR/manifest.yaml" "$CHUNK_DIR/wilson_bg_running_sums.npy" "$CHUNK_DIR/bg_prior_1.npy"; do
    [[ -f "$f" ]] || { echo "ERROR: missing $f"; exit 1; }
done
[[ -e "$RUN_DIR" ]] && { echo "ERROR: run dir exists, refusing to overwrite: $RUN_DIR"; exit 1; }

need() { grep -qE "$1" "$CONFIG" || { echo "ERROR: $CONFIG lacks /$1/"; exit 1; }; }
need "^\s*name:\s*${EXPECT_LOSS}(\s|$)"
need '^\s*max_epochs:\s*2525(\s|$)'
need '^\s*every_n_epochs:\s*25(\s|$)'
need '^\s*wilson_bg_init:\s*cctbx\s*$'
need '^\s*wilson_bg_trainable:\s*false\s*$'
need '^\s*name:\s*foldednormal\s*$'
need '^\s*batch_size:\s*2048\s*$'
need '^\s*lr:\s*0\.001\s*$'
need '^\s*observation_likelihood:\s*normal\s*$'
if [[ -n "$EXPECT_MODE" ]]; then
    need "^\s*photon_mode:\s*${EXPECT_MODE}\s*$"
    need "^\s*gain_source:\s*${EXPECT_GAIN}\s*$"
    need '^\s*obs_min_var:\s*1\.0\s*$'
    [[ "$VARIANT" == kevin_control ]] && need '^\s*fixed_gain:\s*9\.75\s*$'
    [[ "$VARIANT" != kevin_control ]] && need '^\s*fixed_gain:\s*null\s*$'
else
    grep -qE 'photon_mode' "$CONFIG" && { echo "ERROR: baseline config must not set photon_mode"; exit 1; }
fi
echo "Pre-flight PASSED."

# ---------------------------------------------------------------- STEP 1
echo ""; echo "=== STEP 1: environment ==="
export MAMBA_ROOT_PREFIX=/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/micromamba_root
eval "$(/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/hewl_1118_tutorial/micromamba/bin/micromamba shell hook --shell bash)"
micromamba activate integrator-cuda-dev
unset PYTHONHOME
export PYTHONNOUSERSITE=1
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$REPO/src"
export PYTHONUNBUFFERED=1
cd "$TEST8_DIR"
echo "python: $(which python)"
python -c "import torch; print('cuda:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"

# ---------------------------------------------------------------- STEP 2
echo ""; echo "=== STEP 2: train (seed $SEED) ==="; echo "Started: $(date)"
T0=$(date +%s)
python run_test8.py --mode train --seed "$SEED" \
    --config "$CONFIG" --log-dir "$RUNS_DIR" --run-name "$RUN_NAME"
echo "Training finished: $(date)  ($(( ($(date +%s) - T0) / 60 )) min)"

CKPT_DIR="$RUN_DIR/files/checkpoints"
[[ -d "$CKPT_DIR" ]] || { echo "ERROR: no $CKPT_DIR"; exit 1; }
echo "n checkpoints: $(ls "$CKPT_DIR"/epoch=*.ckpt | wc -l)"

# ---------------------------------------------------------------- STEP 3
echo ""; echo "=== STEP 3: verify optimizer steps + B/G frozen ==="
PRED_CKPTS=()
for e in "${PRED_EPOCHS[@]}"; do PRED_CKPTS+=("$CKPT_DIR/epoch=$(printf %04d "$e").ckpt"); done
python - "$CHUNK_DIR/wilson_bg_running_sums.npy" "$EXPECT_STEPS" "$EXPECT_EPOCHS" "$STEPS_PER_EPOCH" "$RUN_DIR" "${PRED_CKPTS[@]}" <<'PY'
import sys, json
import numpy as np, torch, torch.nn.functional as F
art, exp_steps, exp_ep, spe, run_dir, *ckpts = sys.argv[1:]
exp_steps, exp_ep, spe = int(exp_steps), int(exp_ep), int(spe)
rec = {}
for c in ckpts:
    ck = torch.load(c, map_location="cpu", weights_only=False)
    ep, gs = int(ck["epoch"]), int(ck["global_step"])
    want = (ep + 1) * spe
    print(f"  {c.split('/')[-1]}: epoch={ep} global_step={gs} (expect {want})")
    assert gs == want, f"global_step {gs} != {want}"
    rec[c.split('/')[-1]] = {"epoch": ep, "global_step": gs}
last = torch.load(ckpts[-1], map_location="cpu", weights_only=False)
assert int(last["global_step"]) == exp_steps, last["global_step"]
assert int(last["epoch"]) + 1 == exp_ep
sd = last["state_dict"]
a = np.load(art, allow_pickle=True).item()
kB = [k for k in sd if k.endswith("raw_B_by_image.weight")][0]
kG = [k for k in sd if k.endswith("raw_G_by_image.weight")][0]
B = F.softplus(sd[kB].squeeze(-1).double()).numpy()
G = F.softplus(sd[kG].squeeze(-1).double()).numpy()
dB = np.abs(B - a["B_array"]).max(); dG = np.abs(G - a["G_array"]).max()
print(f"  max|dB|={dB:.2e} max|dG|={dG:.2e}")
assert dB < 1e-3 and dG < 1e-3 * max(1.0, float(np.abs(a["G_array"]).max())), "B/G moved"
summary = {"optimizer_steps": exp_steps, "steps_per_epoch": spe, "total_epochs": exp_ep,
           "checkpoints": rec, "B_G_frozen_max_abs_dB": float(dB), "B_G_frozen_max_abs_dG": float(dG)}
json.dump(summary, open(f"{run_dir}/test8_step_summary.json", "w"), indent=2)
print(f"  CONFIRMED: {exp_steps} optimizer steps = {exp_ep} epochs x {spe}; B/G frozen.")
PY

# ---------------------------------------------------------------- STEP 4
echo ""; echo "=== STEP 4: predict at steps 100 / 1000 / 5000 / 10100 ==="
for c in "${PRED_CKPTS[@]}"; do
    echo "--- $(basename "$c")  $(date)"
    python run_test8.py --mode predict --seed "$SEED" --run-dir "$RUN_DIR" --ckpt "$c"
done

# ---------------------------------------------------------------- STEP 5
echo ""; echo "=== STEP 5: verify predictions + save ELBO history ==="
PRED_DIR="$RUN_DIR/predictions"
python - "$PRED_DIR" "${PRED_EPOCHS[@]}" <<'PY'
import sys
import polars as pl
pred_dir, *eps = sys.argv[1:]
t = pl.read_parquet(f"{pred_dir}/test_preds_all.parquet")
print(f"  test_preds_all.parquet rows={t.height} epochs={sorted(t['epoch'].unique().to_list())}")
for e in map(int, eps):
    s = t.filter(pl.col("epoch") == e)
    assert s.height == 832, f"epoch {e}: {s.height} test rows (expect 832)"
    assert s["image_id"].n_unique() == 10
    for c in ("qi_mean", "qbg_mean", "wavelength", "background.mean", "intensity.sum.value"):
        assert c in s.columns, c
print("  CONFIRMED: 832 test rows x 4 checkpoints, 10 image_ids, unit columns present.")
PY

# loss_history.csv is written by the PlotterLogger callback in the run tree
HIST=$(find "$RUN_DIR" -name loss_history.csv | head -n 1)
if [[ -n "$HIST" ]]; then
    cp "$HIST" "$RUN_DIR/test8_loss_history.csv"
    echo "ELBO history: $RUN_DIR/test8_loss_history.csv ($(wc -l < "$HIST") lines)"
    tail -n 3 "$HIST"
else
    echo "WARNING: loss_history.csv not found under $RUN_DIR"
fi

echo ""
echo "============================================================"
echo "TEST 8 VARIANT=$VARIANT COMPLETE  $(date)"
echo "Run dir: $RUN_DIR"
echo "Compare (after all 4 runs):"
echo "  python $TEST8_DIR/compare_test8.py --runs-dir $RUNS_DIR"
echo "============================================================"
