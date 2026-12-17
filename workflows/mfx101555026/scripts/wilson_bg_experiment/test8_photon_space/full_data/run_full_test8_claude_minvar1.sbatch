#!/bin/bash
#SBATCH --account=lcls:prjlumine22
#SBATCH --partition=ampere
#SBATCH --qos=normal
#SBATCH --constraint=OS_VER:9.6
#SBATCH --nodes=1
#SBATCH --cpus-per-task=32
#SBATCH --gpus=1
#SBATCH --mem=256G
#SBATCH --time=2-00:00:00
#SBATCH --job-name=full_test8_claude_minvar1
#SBATCH --output=/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx/logs/%x_%j.out
#SBATCH --error=/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx/logs/%x_%j.err
#
# =============================================================================
# FULL-DATA TEST 8-Claude, obs_min_var = 1.0. Diagnostic, NOT production.
#
# Hardware / resources IDENTICAL to the full-data production baseline
#   sbatch/training/train_predict_cctbx_fixed_BG_sqrt_squareplus.sbatch
#   (job 37028883: 1x A100 ampere, 32 CPU, 256G, 2 days; trained 26h28m)
#
# Training goes through full_data/run_test8_full.py, which reuses the
# UNMODIFIED Test 8 runtime registry injection (../run_test8.py) and the
# isolated MonochromaticWilsonLossTest8 (../photon_space_likelihood.py).
# No production file (wilson_loss.py, monochromatic_wilson_loss.py,
# registry.py, train.py, predict.py, ...) is modified. Unseeded, like the
# baseline.
#
# Do NOT submit without the dry run:  bash dry_run_full.sh
# Submit (after approval):            sbatch run_full_test8_claude_minvar1.sbatch
# =============================================================================

set -eo pipefail
export PS1="${PS1:-}"

REPO=/sdf/home/t/thaoh/s3df_practice/integrator
BASE=/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx
CONFIG="$REPO/workflows/mfx101555026/configs/mfx_chunked_sqrt_squareplus_full_test8_claude_minvar1.yaml"
HERE="$REPO/workflows/mfx101555026/scripts/wilson_bg_experiment/test8_photon_space/full_data"
RUNS_DIR="$BASE/runs"
RUN_NAME="collision_train_predict_full_test8_claude_minvar1"
RUN_DIR="$RUNS_DIR/$RUN_NAME"
LOGS_DIR="$BASE/logs"
EXPECT_EPOCHS=25
# Predict at these epochs (0-indexed checkpoint epochs). FINAL FIRST so it is
# guaranteed inside the wall-time; each full-data predict ~1.6 h, ~250 GB.
PRED_EPOCHS=(24 0 4 12)
MIN_FREE_TB=2.0

fmt() { printf "%02d:%02d:%02d" $(($1 / 3600)) $((($1 % 3600) / 60)) $(($1 % 60)); }
JOB_T0=$(date +%s)

echo "============================================================"
echo "FULL-DATA TEST 8-CLAUDE  obs_min_var=1.0"
echo "Job: ${SLURM_JOB_ID:-none}  Host: $(hostname)  Started: $(date --iso-8601=seconds)"
echo "Commit: $(git -C "$REPO" rev-parse --short HEAD) (branch $(git -C "$REPO" branch --show-current))"
echo "Config: $CONFIG  sha256 $(sha256sum "$CONFIG" | cut -c1-16)"
echo "Run dir: $RUN_DIR"
echo "============================================================"

# ------------------------------------------------------------------ env
cd "$REPO"
export MAMBA_ROOT_PREFIX=/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/micromamba_root
eval "$(/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/hewl_1118_tutorial/micromamba/bin/micromamba shell hook --shell bash)"
micromamba activate integrator-cuda-dev
unset PYTHONHOME
export PYTHONNOUSERSITE=1
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$REPO/src"
export PYTHONUNBUFFERED=1
echo "python: $(which python)"
python -c "import torch; assert torch.cuda.is_available(); print('GPU:', torch.cuda.get_device_name(0), 'CUDA', torch.version.cuda)"
nvidia-smi

# ------------------------------------------------------------------ STEP 0
echo ""; echo "=== STEP 0: pre-flight (fatal) ==="
PREFLIGHT_JSON="$LOGS_DIR/preflight_${RUN_NAME}_${SLURM_JOB_ID:-nojob}.json"
python "$HERE/preflight_full.py" \
    --config "$CONFIG" --run-dir "$RUN_DIR" \
    --expect-epochs "$EXPECT_EPOCHS" --min-free-tb "$MIN_FREE_TB" \
    --nproc 16 --out-json "$PREFLIGHT_JSON"
STEPS_PER_EPOCH=$(python -c "import json;print(json.load(open('$PREFLIGHT_JSON'))['steps_per_epoch'])")
EXPECT_STEPS=$((STEPS_PER_EPOCH * EXPECT_EPOCHS))
echo "steps/epoch = $STEPS_PER_EPOCH   total optimizer steps = $EXPECT_STEPS"

# ------------------------------------------------------------------ STEP 1
echo ""; echo "=== STEP 1: train (25 epochs, unseeded like baseline) ==="
T0=$(date +%s); echo "Started: $(date --iso-8601=seconds)"
python "$HERE/run_test8_full.py" --mode train \
    --config "$CONFIG" --log-dir "$RUNS_DIR" --run-name "$RUN_NAME"
TRAIN_S=$(($(date +%s) - T0)); echo "Training elapsed: $(fmt $TRAIN_S)"

CKPT_DIR="$RUN_DIR/files/checkpoints"
[[ -d "$CKPT_DIR" ]] || { echo "ERROR: no $CKPT_DIR"; exit 1; }
echo "n checkpoints: $(ls "$CKPT_DIR"/epoch=*.ckpt | wc -l)"

# ------------------------------------------------------------------ STEP 2
echo ""; echo "=== STEP 2: verify optimizer steps, obs_min_var, B/G frozen ==="
CHUNK_DIR=$(python -c "import yaml;print(yaml.safe_load(open('$CONFIG'))['data_loader']['args']['chunk_dir'])")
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
    print(f"  {c.split('/')[-1]}: epoch={ep} global_step={gs} (expect {(ep + 1) * spe})")
    assert gs == (ep + 1) * spe, f"global_step {gs} != {(ep + 1) * spe}"
    rec[c.split('/')[-1]] = {"epoch": ep, "global_step": gs}
last = torch.load(ckpts[0], map_location="cpu", weights_only=False)  # PRED_EPOCHS[0] == final
assert int(last["epoch"]) + 1 == exp_ep and int(last["global_step"]) == exp_steps, (last["epoch"], last["global_step"])
def find(o, key):
    if isinstance(o, dict):
        for k, v in o.items():
            if k == key: yield v
            yield from find(v, key)
    elif isinstance(o, (list, tuple)):
        for v in o: yield from find(v, key)
hp = dict(last.get("hyper_parameters", {}) or {})
for key, want in (("obs_min_var", 1.0), ("photon_mode", "claude_latent"), ("gain_source", "wavelength")):
    vals = {str(v) for v in find(hp, key)}
    print(f"  ckpt hparams {key}: {sorted(vals) or 'not recorded'}")
    if vals: assert vals == {str(want)}, (key, vals)
sd = last["state_dict"]; a = np.load(art, allow_pickle=True).item()
kB = [k for k in sd if k.endswith("raw_B_by_image.weight")][0]
kG = [k for k in sd if k.endswith("raw_G_by_image.weight")][0]
B = F.softplus(sd[kB].squeeze(-1).double()).numpy(); G = F.softplus(sd[kG].squeeze(-1).double()).numpy()
dB = np.abs(B - a["B_array"]).max(); dG = np.abs(G - a["G_array"]).max()
print(f"  n_images={len(B)}  max|dB|={dB:.2e}  max|dG|={dG:.2e}")
assert len(B) == len(a["B_array"])
assert dB < 1e-3 and dG < 1e-3 * max(1.0, float(np.abs(a["G_array"]).max())), "B/G moved"
json.dump({"optimizer_steps": exp_steps, "steps_per_epoch": spe, "total_epochs": exp_ep, "obs_min_var": 1.0,
           "checkpoints": rec, "n_images": int(len(B)),
           "B_G_frozen_max_abs_dB": float(dB), "B_G_frozen_max_abs_dG": float(dG)},
          open(f"{run_dir}/test8_step_summary.json", "w"), indent=2)
print(f"  CONFIRMED: {exp_steps} optimizer steps = {exp_ep} x {spe}; B/G frozen.")
PY

HIST=$(find "$RUN_DIR" -name loss_history.csv -print -quit)
[[ -n "$HIST" ]] && cp "$HIST" "$RUN_DIR/test8_loss_history.csv" && echo "loss history: $RUN_DIR/test8_loss_history.csv"

# ------------------------------------------------------------------ STEP 3
# One predict call per checkpoint with its own --out-dir, so each call's
# test_preds_all.parquet aggregation scans only that checkpoint's files.
echo ""; echo "=== STEP 3: predict at epochs ${PRED_EPOCHS[*]} (final first) ==="
for c in "${PRED_CKPTS[@]}"; do
    e=$(basename "$c" .ckpt | sed 's/epoch=//')
    OUT="$RUN_DIR/predictions/ckpt_epoch_$e"
    echo "--- $(basename "$c") -> $OUT  $(date --iso-8601=seconds)"
    P0=$(date +%s)
    python "$HERE/run_test8_full.py" --mode predict \
        --run-dir "$RUN_DIR" --ckpt "$c" --out-dir "$OUT" --batch-size 2048
    echo "    elapsed $(fmt $(($(date +%s) - P0)))  size $(du -sh "$OUT" | cut -f1)  free $(df -h "$BASE" | awk 'NR==2{print $4}')"
done

# ------------------------------------------------------------------ STEP 4
echo ""; echo "=== STEP 4: verify predictions ==="
python - "$RUN_DIR/predictions" "${PRED_EPOCHS[@]}" <<'PY'
import sys, polars as pl
pdir, *eps = sys.argv[1:]
for e in map(int, eps):
    f = f"{pdir}/ckpt_epoch_{e:04d}/test_preds_all.parquet"
    lf = pl.scan_parquet(f)
    cols = lf.collect_schema().names()
    n = lf.select(pl.len()).collect().item()
    ni = lf.select(pl.col("image_id").n_unique()).collect().item()
    for c in ("qi_mean", "qbg_mean", "wavelength", "background.mean", "intensity.sum.value", "source_refl"):
        assert c in cols, (e, c)
    print(f"  epoch {e}: test rows={n:,}  unique image_id={ni:,}")
    assert n > 0
print("  CONFIRMED: test predictions written for all requested checkpoints.")
PY

TOTAL_S=$(($(date +%s) - JOB_T0))
echo ""
echo "============================================================"
echo "FULL-DATA TEST 8-CLAUDE COMPLETE  $(date --iso-8601=seconds)"
echo "Train $(fmt $TRAIN_S)   Total $(fmt $TOTAL_S)"
echo "Run dir: $RUN_DIR"
echo "Baseline for comparison: $BASE/runs/run_20260904-143040_f35f (job 37028883)"
echo "============================================================"
