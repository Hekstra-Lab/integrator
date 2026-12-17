#!/usr/bin/env bash
# TEST 9 SMOKE TEST (CPU, small). Submits NO full-data job.
#
# Runs on ONE milano CPU node via srun (interactive, ~15-30 min):
#   A. validate_test9_cpu.py          synthetic unit checks
#   B. preflight_test9.py on the n10  corrected-image_id collision chunks
#      (--chunk-dir-override; real factory build + real batch + finite loss)
#   C. tiny train on n10: 3 epochs x 4 steps, CPU, via run_test9.py
#   D. select_checkpoints.py by STORED epoch (+ filename == stored epoch)
#   E. predict true epoch 2 via run_test9.py; verify epoch label + qi columns
#
# Outputs go to $BASE/smoke/test9_normal_qi_n10_<timestamp>/ (scratch only).
# The full-data config is NOT modified; a derived smoke YAML (chunk_dir ->
# n10, max_epochs 3, accelerator cpu, num_workers 2) is written into the
# smoke directory only.
#
#   bash run_smoke_cpu.sh
set -o pipefail
REPO=/sdf/home/t/thaoh/s3df_practice/integrator
T9="$REPO/workflows/mfx101555026/scripts/wilson_bg_experiment/test9_normal_qi"
CONFIG="$REPO/workflows/mfx101555026/configs/mfx_chunked_sqrt_squareplus_full_test9_normal_qi.yaml"
BASE=/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx
N10=$BASE/small_data_diagnostic/collision_shoeboxes_n10/chunks
ENV=/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/micromamba_root/envs/integrator-dev
TS=$(date +%Y%m%d-%H%M%S)
SMOKE=$BASE/smoke/test9_normal_qi_n10_$TS

srun -A lcls:prjlumine22 -p milano -n1 -c8 --mem=48G -t 90 ${SRUN_EXTRA:-} bash -s <<EOF
set -eo pipefail
export LD_LIBRARY_PATH=$ENV/lib PYTHONNOUSERSITE=1 PYTHONPATH=$REPO/src PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export PATH=$ENV/bin:\$PATH
PY=$ENV/bin/python
echo "host \$(hostname)  python \$(\$PY -c 'import sys;print(sys.executable)')"
mkdir -p "$SMOKE"
cd "$T9"

echo; echo "################ A. validate_test9_cpu.py"
\$PY validate_test9_cpu.py

echo; echo "################ B. preflight_test9.py on n10 (override)"
\$PY full_data/preflight_test9.py --config "$CONFIG" --run-dir "$SMOKE/nonexistent_run_dir" \
    --expect-epochs 25 --min-free-tb 0.1 --nproc 4 \
    --chunk-dir-override "$N10" --out-json "$SMOKE/preflight_n10.json"

echo; echo "################ C. tiny train on n10 (3 epochs, CPU)"
\$PY - "$CONFIG" "$N10" "$SMOKE/smoke_n10.yaml" <<'PYCFG'
import sys, yaml
src, n10, out = sys.argv[1:]
c = yaml.safe_load(open(src))
c["data_loader"]["args"]["chunk_dir"] = n10
c["data_loader"]["args"]["num_workers"] = 2
c["trainer"]["max_epochs"] = 3
c["trainer"]["accelerator"] = "cpu"
yaml.safe_dump(c, open(out, "w"), sort_keys=False)
print("smoke yaml:", out)
PYCFG
\$PY run_test9.py --mode train --config "$SMOKE/smoke_n10.yaml" \
    --log-dir "$SMOKE/runs" --run-name train_n10
RUN_DIR="$SMOKE/runs/train_n10"
ls -l "\$RUN_DIR/files/checkpoints"

echo; echo "################ D. select checkpoints by STORED epoch"
SPE=\$(\$PY -c "import json;print(json.load(open('$SMOKE/preflight_n10.json'))['steps_per_epoch'])")
echo "steps/epoch (n10) = \$SPE"
mapfile -t CK < <(\$PY select_checkpoints.py --ckpt-dir "\$RUN_DIR/files/checkpoints" \
    --link-dir "\$RUN_DIR/files/checkpoints_true_epoch" --epochs 2 0 1 \
    --steps-per-epoch "\$SPE" --expect-epochs 3 \
    --bg-artifact "$N10/wilson_bg_running_sums.npy" \
    --summary-json "\$RUN_DIR/test9_step_summary.json")
printf '  %s\n' "\${CK[@]}"
[[ \${#CK[@]} -eq 3 ]]
\$PY -c "import json;s=json.load(open('\$RUN_DIR/test9_step_summary.json'));print('filename mismatches:', s['filename_mismatches']);assert not s['filename_mismatches']"

echo; echo "################ E. predict true epoch 2"
\$PY run_test9.py --mode predict --run-dir "\$RUN_DIR" --ckpt "\${CK[0]}" \
    --out-dir "\$RUN_DIR/predictions/ckpt_epoch_0002" --batch-size 2048
\$PY - "\$RUN_DIR/predictions/ckpt_epoch_0002/test_preds_all.parquet" <<'PYV'
import sys, polars as pl
df = pl.read_parquet(sys.argv[1])
for c in ("qi_mean", "qi_var", "qbg_mean", "epoch", "image_id", "wavelength"):
    assert c in df.columns, c
ep = df["epoch"].unique().to_list()
q = df["qi_mean"]
print(f"  rows={df.height} epoch={ep} qi_mean min={q.min():.3g} median={q.median():.3g} max={q.max():.3g} frac<0={(q < 0).mean():.4f}")
print(f"  qi_var min={df['qi_var'].min():.3g}  finite qi_mean={q.is_finite().all()}")
assert ep == [2] and q.is_finite().all()
print("  PREDICT OK")
PYV
echo; echo "SMOKE TEST PASSED -> $SMOKE"
EOF
echo "srun exit code: $?"
