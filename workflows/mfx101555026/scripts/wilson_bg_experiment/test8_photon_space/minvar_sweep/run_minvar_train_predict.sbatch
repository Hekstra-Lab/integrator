#!/usr/bin/env bash
#SBATCH --account=lcls:prjlumine22
#SBATCH --partition=ampere
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --cpus-per-task=10
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=96G
#SBATCH --time=0-06:00
#SBATCH --job-name=test8_claude_minvar
#SBATCH --output=/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx/logs/test8_minvar_%x_%j.out
#SBATCH --error=/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx/logs/test8_minvar_%x_%j.err
#
# =============================================================================
# TEST 8 Claude obs_min_var sweep. ONE script for all four values.
# Same hardware class (A100, ampere) as the original Test 8 Claude run 41414607.
#
# Submit via submit_minvar.sh, or by hand:
#   sbatch --job-name=test8_claude_minvar001 --export=ALL,TAG=minvar001 run_minvar_train_predict.sbatch
#   sbatch --job-name=test8_claude_minvar01  --export=ALL,TAG=minvar01  run_minvar_train_predict.sbatch
#   sbatch --job-name=test8_claude_minvar05  --export=ALL,TAG=minvar05  run_minvar_train_predict.sbatch
#   sbatch --job-name=test8_claude_minvar1   --export=ALL,TAG=minvar1   run_minvar_train_predict.sbatch
#
# Identical to ../run_test8_train_predict.sbatch VARIANT=claude except:
#   * config = ..._test8_claude_<TAG>.yaml (derived from the claude config by
#     make_minvar_configs.py; differs ONLY in obs_min_var)
#   * run name = collision_train_predict_n10_test8_claude_<TAG>
#   * pre-flight checks obs_min_var == expected value for TAG
#   * pre-flight re-verifies the config diff vs reference
# Reuses ../run_test8.py (runtime registry injection) and
# ../photon_space_likelihood.py (PhotonNoiseLikelihood already takes
# obs_min_var). No production file is modified.
# =============================================================================

set -eo pipefail

TAG="${TAG:-}"
case "$TAG" in
    minvar001) EXPECT_MINVAR='0\.01' ;;
    minvar01)  EXPECT_MINVAR='0\.1'  ;;
    minvar05)  EXPECT_MINVAR='0\.5'  ;;
    minvar1)   EXPECT_MINVAR='1\.0'  ;;
    *) echo "ERROR: TAG must be minvar001|minvar01|minvar05|minvar1 (got '${TAG}')"; exit 1 ;;
esac

REPO=/sdf/home/t/thaoh/s3df_practice/integrator
BASE=/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx
CONFIG="$REPO/workflows/mfx101555026/configs/mfx_chunked_sqrt_squareplus_collision_n10_test8_claude_${TAG}.yaml"
CHUNK_DIR="$BASE/small_data_diagnostic/collision_shoeboxes_n10/chunks"
TEST8_DIR="$REPO/workflows/mfx101555026/scripts/wilson_bg_experiment/test8_photon_space"
SWEEP_DIR="$TEST8_DIR/minvar_sweep"
RUNS_DIR="$BASE/small_data_diagnostic/runs_n10"
RUN_NAME="collision_train_predict_n10_test8_claude_${TAG}"
RUN_DIR="$RUNS_DIR/$RUN_NAME"
SEED=42
EXPECT_STEPS=10100
EXPECT_EPOCHS=2525
STEPS_PER_EPOCH=4
PRED_EPOCHS=(24 249 1249 2524)

echo "============================================================"
echo "TEST 8 CLAUDE SWEEP TAG=$TAG"
echo "Host: $(hostname)   Started: $(date)   SLURM_JOB_ID: ${SLURM_JOB_ID:-none}"
echo "Commit: $(git -C "$REPO" rev-parse --short HEAD) (branch $(git -C "$REPO" branch --show-current))"
echo "CONFIG:  $CONFIG  sha256 $(sha256sum "$CONFIG" | cut -c1-16)"
echo "RUN_DIR: $RUN_DIR"
echo "============================================================"

# ---------------------------------------------------------------- STEP 0
echo ""; echo "=== STEP 0: pre-flight checks ==="
for f in "$CONFIG" "$TEST8_DIR/run_test8.py" "$TEST8_DIR/photon_space_likelihood.py" \
         "$SWEEP_DIR/check_factory_minvar.py" "$SWEEP_DIR/minvar_common.py" \
         "$CHUNK_DIR/manifest.yaml" "$CHUNK_DIR/wilson_bg_running_sums.npy" "$CHUNK_DIR/bg_prior_1.npy"; do
    [[ -f "$f" ]] || { echo "ERROR: missing $f"; exit 1; }
done
[[ -e "$RUN_DIR" ]] && { echo "ERROR: run dir exists, refusing to overwrite: $RUN_DIR"; exit 1; }

need() { grep -qE "$1" "$CONFIG" || { echo "ERROR: $CONFIG lacks /$1/"; exit 1; }; }
need '^\s*name:\s*monochromatic_wilson_test8_photon(\s|$)'
need '^\s*max_epochs:\s*2525(\s|$)'
need '^\s*every_n_epochs:\s*25(\s|$)'
need '^\s*wilson_bg_init:\s*cctbx\s*$'
need '^\s*wilson_bg_trainable:\s*false\s*$'
need '^\s*name:\s*foldednormal\s*$'
need '^\s*batch_size:\s*2048\s*$'
need '^\s*lr:\s*0\.001\s*$'
need '^\s*observation_likelihood:\s*normal\s*$'
need '^\s*photon_mode:\s*claude_latent\s*$'
need '^\s*gain_source:\s*wavelength\s*$'
need '^\s*fixed_gain:\s*null\s*$'
need "^\\s*obs_min_var:\\s*${EXPECT_MINVAR}\\s*(#.*)?$"
[[ $(grep -cE '^\s*obs_min_var:' "$CONFIG") -eq 1 ]] || { echo "ERROR: need exactly one obs_min_var line"; exit 1; }

# config must differ from the reference claude config ONLY on the obs_min_var line
REF_CONFIG="$REPO/workflows/mfx101555026/configs/mfx_chunked_sqrt_squareplus_collision_n10_test8_claude.yaml"
NDIFF=$(diff <(grep -vE '^\s*obs_min_var:' "$REF_CONFIG") <(grep -vE '^\s*obs_min_var:' "$CONFIG") | wc -l)
[[ "$NDIFF" -eq 0 ]] || { echo "ERROR: $CONFIG differs from reference beyond obs_min_var:"; diff "$REF_CONFIG" "$CONFIG"; exit 1; }
echo "config diff vs reference:"; diff "$REF_CONFIG" "$CONFIG" || true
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

# Sanity check ONLY: (a) the YAML contains exactly one obs_min_var equal to
# the expected value, and (b) a standalone PhotonNoiseLikelihood accepts that
# value. This does NOT prove the training model received the YAML value;
# that is checked after training against the checkpoint hyper_parameters
# (STEP 3).
python - "$CONFIG" "$EXPECT_MINVAR" <<'PY'
import sys, yaml
cfg = yaml.safe_load(open(sys.argv[1]))
want = float(sys.argv[2].replace("\\", ""))
def find(o):
    if isinstance(o, dict):
        for k, v in o.items():
            if k == "obs_min_var":
                yield v
            yield from find(v)
    elif isinstance(o, list):
        for v in o:
            yield from find(v)
vals = list(find(cfg))
assert vals == [want] or [float(v) for v in vals] == [want], vals
from photon_space_likelihood import PhotonNoiseLikelihood
m = PhotonNoiseLikelihood(min_var=want)
assert m.min_var == want
print(f"  obs_min_var in YAML = {vals[0]}  -> sd floor {want ** 0.5:.4f} photon; "
      "standalone PhotonNoiseLikelihood accepts it  [config sanity OK]")
PY

# Factory check (fatal): build THIS config through the real integrator
# factory, exactly as train does, and assert the constructed training loss's
# observation_model.min_var equals the expected value. Read-only.
python "$SWEEP_DIR/check_factory_minvar.py" "$TAG"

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
echo ""; echo "=== STEP 3: verify optimizer steps + B/G frozen + loss floor ==="
PRED_CKPTS=()
for e in "${PRED_EPOCHS[@]}"; do PRED_CKPTS+=("$CKPT_DIR/epoch=$(printf %04d "$e").ckpt"); done
python - "$CHUNK_DIR/wilson_bg_running_sums.npy" "$EXPECT_STEPS" "$EXPECT_EPOCHS" "$STEPS_PER_EPOCH" "$RUN_DIR" "$EXPECT_MINVAR" "${PRED_CKPTS[@]}" <<'PY'
import sys, json
import numpy as np, torch, torch.nn.functional as F
art, exp_steps, exp_ep, spe, run_dir, minvar, *ckpts = sys.argv[1:]
exp_steps, exp_ep, spe = int(exp_steps), int(exp_ep), int(spe)
minvar = float(minvar.replace("\\", ""))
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
hp = last.get("hyper_parameters", {})
hp_minvar = None
def find(o):
    if isinstance(o, dict):
        for k, v in o.items():
            if k == "obs_min_var":
                yield v
            yield from find(v)
    elif isinstance(o, (list, tuple)):
        for v in o:
            yield from find(v)
try:
    vals = list(find(dict(hp)))
except (TypeError, ValueError):
    vals = []
if vals:
    distinct = sorted({float(v) for v in vals})
    assert len(distinct) == 1, f"checkpoint hparams contain conflicting obs_min_var values {distinct}"
    hp_minvar = distinct[0]
if hp_minvar is not None:
    assert hp_minvar == minvar, (
        f"checkpoint hparams obs_min_var={hp_minvar} != expected {minvar}"
    )
    print(f"  checkpoint hparams obs_min_var = {hp_minvar} == expected {minvar}  [OK]")
else:
    print("WARNING: checkpoint does not record obs_min_var")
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
           "obs_min_var": minvar, "obs_min_var_in_ckpt_hparams": hp_minvar,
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

HIST=$(find "$RUN_DIR" -name loss_history.csv -print -quit)
if [[ -n "$HIST" ]]; then
    cp "$HIST" "$RUN_DIR/test8_loss_history.csv"
    echo "ELBO history: $RUN_DIR/test8_loss_history.csv ($(wc -l < "$HIST") lines)"
    tail -n 3 "$HIST"
else
    echo "WARNING: loss_history.csv not found under $RUN_DIR"
fi

echo ""
echo "============================================================"
echo "TEST 8 CLAUDE SWEEP TAG=$TAG COMPLETE  $(date)"
echo "Run dir: $RUN_DIR"
echo "Compare (after all 4 runs):"
echo "  python $SWEEP_DIR/compare_minvar.py"
echo "============================================================"
