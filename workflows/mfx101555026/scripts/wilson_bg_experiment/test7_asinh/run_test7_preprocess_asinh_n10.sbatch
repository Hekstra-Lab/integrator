#!/usr/bin/env bash
#SBATCH --account=lcls:prjlumine22
#SBATCH --partition=milano
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=0-01:00
#SBATCH --job-name=test7_preprocess_asinh_n10
#SBATCH --output=/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx/logs/test7_preprocess_asinh_n10_%j.out
#SBATCH --error=/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx/logs/test7_preprocess_asinh_n10_%j.err
#
# =============================================================================
# TEST 7 -- STAGE A: RE-PREPROCESS THE n10 COLLISION DATASET WITH asinh
# =============================================================================
# NOT YET SUBMITTED -- pending explicit approval.
#
# Single-variable change vs Test 1's preprocessing
# (run_collision_smoke_test_n10.sbatch, STEP 5):
#     --transform sqrt_squareplus  ->  --transform asinh
# Every other preprocess argument is copied verbatim from Test 1:
#     --validation-split 0.2 --split-seed 42 --chunk-size 50000
#     --n-bins 1 --min-valid-pixels 10 -v
# Same --data-dir (the SAME raw n10 make_shoeboxes output Test 1 used:
# small_data_diagnostic/collision_shoeboxes_n10/), so source_refl ->
# image_id, counts, masks, metadata, and dataset.yaml stats are shared.
#
# asinh implementation (src/integrator/cli/preprocess.py:251-254, UNMODIFIED):
#     scale   = max(sqrt(var), 1e-8)       var = dataset.yaml stats.raw[1]
#     shoebox = arcsinh(counts / scale) * mask      (raw counts, no clamp)
#
# Steps:
#   0  pre-flight: inputs exist; new chunk dir does NOT exist; refuse
#      production paths; record sha256 of every Test 1 chunk file (to
#      prove at the end that Test 1's chunks/ were not touched).
#   1  activate integrator-cuda-dev.
#   2  integrator.preprocess --transform asinh  -> NEW chunk dir.
#   3  fit_wilson_bg_from_chunks() on the NEW chunk dir (same production
#      call path and cfg as Test 1 STEP 6). B/G depend only on
#      metadata.npz (image_id, d, intensity.sum.value), not the transform.
#   4  EQUIVALENCE CHECK vs Test 1 chunks (read-only on Test 1):
#        identical: counts.npy, mask.npy, every metadata.npz array,
#                   strings.parquet, train/val_labels.csv, bg_prior_1.npy,
#                   wilson_bg_running_sums.npy (B_array, G_array, n_images),
#                   manifest.yaml except the 'transform' key
#        differs:   shoebox.npy only; asinh shoebox re-derived
#                   independently from counts/mask/dataset.yaml and matched.
#   5  re-hash Test 1 chunk files; must equal STEP 0 hashes.
#
# Writes ONLY under:
#   small_data_diagnostic/collision_chunks_n10_asinh/          (new)
# Reads (never writes):
#   small_data_diagnostic/collision_shoeboxes_n10/              (raw n10 input)
#   small_data_diagnostic/collision_shoeboxes_n10/chunks/       (Test 1 chunks)
# No source file is modified. No training or prediction is run.
# =============================================================================

set -eo pipefail

echo "============================================================"
echo "TEST 7 stage A: preprocess n10 with --transform asinh"
echo "Host: $(hostname)   Started: $(date)"
echo "SLURM_JOB_ID: ${SLURM_JOB_ID:-<not running under slurm>}"
echo "============================================================"

REPO=/sdf/home/t/thaoh/s3df_practice/integrator
BASE=/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx
DIAG="$BASE/small_data_diagnostic"

RAW_DIR="$DIAG/collision_shoeboxes_n10"            # SAME input as Test 1
T1_CHUNK_DIR="$RAW_DIR/chunks"                     # Test 1 chunks (read-only)
T7_CHUNK_DIR="$DIAG/collision_chunks_n10_asinh"    # NEW
HASH_FILE="/tmp/test7_t1_chunk_hashes_${SLURM_JOB_ID:-$$}.txt"

mkdir -p "$BASE/logs"

echo "RAW_DIR (read-only):        $RAW_DIR"
echo "T1_CHUNK_DIR (read-only):   $T1_CHUNK_DIR"
echo "T7_CHUNK_DIR (new):         $T7_CHUNK_DIR"

# =========================================================================
# STEP 0 -- pre-flight
# =========================================================================
echo ""
echo "=== STEP 0: pre-flight ==="
for f in counts.npy masks.npy metadata.npy dataset.yaml; do
    [[ -f "$RAW_DIR/$f" ]] || { echo "ERROR: missing $RAW_DIR/$f"; exit 1; }
done
for f in manifest.yaml wilson_bg_running_sums.npy; do
    [[ -f "$T1_CHUNK_DIR/$f" ]] || { echo "ERROR: missing $T1_CHUNK_DIR/$f"; exit 1; }
done
if [[ -e "$T7_CHUNK_DIR" ]]; then
    echo "ERROR: $T7_CHUNK_DIR already exists, refusing to overwrite."
    exit 1
fi
# Never let the new dir resolve into Test 1's chunks, the raw dir root, or production.
case "$T7_CHUNK_DIR" in
    "$T1_CHUNK_DIR"|"$T1_CHUNK_DIR"/*|"$RAW_DIR"|*mfx_shoebox_allruns_269_289_no275_024_rg101*|*wilson_bg_experiment/chunks_sqrt_squareplus_fixed_image_id*)
        echo "ERROR: T7_CHUNK_DIR points at a protected path: $T7_CHUNK_DIR"; exit 1 ;;
esac
grep -qE '^transform:\s*sqrt_squareplus\s*$' "$T1_CHUNK_DIR/manifest.yaml" || {
    echo "ERROR: Test 1 manifest is not transform: sqrt_squareplus -- wrong baseline?"; exit 1; }

( cd "$T1_CHUNK_DIR" && find . -type f -print0 | sort -z | xargs -0 sha256sum ) > "$HASH_FILE"
echo "Recorded sha256 of $(wc -l < "$HASH_FILE") Test 1 chunk files -> $HASH_FILE"
echo "Pre-flight PASSED."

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
echo "python:                $(which python)"
echo "integrator.preprocess: $(which integrator.preprocess)"
echo "git branch: $(git -C "$REPO" branch --show-current)   commit: $(git -C "$REPO" rev-parse HEAD)"
echo "preprocess.py uncommitted changes (expect none):"
git -C "$REPO" diff --stat HEAD -- src/integrator/cli/preprocess.py src/integrator/utils/prepare_wilson_bg.py || true

# =========================================================================
# STEP 2 -- integrator.preprocess (ONLY --transform and --out-dir differ)
# =========================================================================
echo ""
echo "=== STEP 2: integrator.preprocess --transform asinh ==="
integrator.preprocess \
  --data-dir "$RAW_DIR" \
  --out-dir "$T7_CHUNK_DIR" \
  --validation-split 0.2 \
  --split-seed 42 \
  --transform asinh \
  --chunk-size 50000 \
  --n-bins 1 \
  --min-valid-pixels 10 \
  -v
[[ -f "$T7_CHUNK_DIR/manifest.yaml" ]] || { echo "ERROR: no manifest written"; exit 1; }
echo "integrator.preprocess PASSED."

# =========================================================================
# STEP 3 -- Wilson B/G from the new chunks (same call as Test 1 STEP 6)
# =========================================================================
echo ""
echo "=== STEP 3: fit_wilson_bg_from_chunks() on new chunk dir ==="
python3 - "$T7_CHUNK_DIR" <<'PY'
import sys
from integrator.utils.prepare_wilson_bg import fit_wilson_bg_from_chunks
cfg = {
    "loss": {"name": "monochromatic_wilson",
             "args": {"image_level_wilson": True, "wilson_bg_init": "cctbx"}},
    "data_loader": {"args": {"chunk_dir": sys.argv[1]}},
}
fit_wilson_bg_from_chunks(cfg)
print("fit_wilson_bg_from_chunks() completed.")
PY

# =========================================================================
# STEP 4 -- equivalence check vs Test 1 chunks
# =========================================================================
echo ""
echo "=== STEP 4: verify Test 7 chunks == Test 1 chunks except shoebox.npy ==="
python3 - "$T1_CHUNK_DIR" "$T7_CHUNK_DIR" "$RAW_DIR" <<'PY'
import sys
from pathlib import Path
import numpy as np
import yaml

t1, t7, raw = map(Path, sys.argv[1:4])
fail = []

def check(cond, msg):
    print(("  OK    " if cond else "  FAIL  ") + msg)
    if not cond:
        fail.append(msg)

m1 = yaml.safe_load((t1 / "manifest.yaml").read_text())
m7 = yaml.safe_load((t7 / "manifest.yaml").read_text())
check(m1["transform"] == "sqrt_squareplus", f"Test1 manifest transform = {m1['transform']}")
check(m7["transform"] == "asinh", f"Test7 manifest transform = {m7['transform']}")
k1 = {k: v for k, v in m1.items() if k != "transform"}
k7 = {k: v for k, v in m7.items() if k != "transform"}
diff_keys = sorted(k for k in set(k1) | set(k7) if k1.get(k) != k7.get(k))
check(not diff_keys, f"manifest identical except 'transform' (differing keys: {diff_keys})")
check(m7["n_images"] == 10, f"n_images = {m7['n_images']}")
print(f"  info  n_valid={m7['n_valid_rows']} train={m7['n_train']} val={m7['n_val']} "
      f"chunks={m7['n_chunks']} source_data_dir={m7['source_data_dir']}")

spec = yaml.safe_load((raw / "dataset.yaml").read_text())
var = float(spec["stats"]["raw"][1])
scale = max(float(np.sqrt(var)), 1e-8)
print(f"  info  asinh scale = sqrt(stats.raw[1]) = sqrt({var:.6g}) = {scale:.6g}")

for e in m1["chunks"]:
    c1, c7 = t1 / e["dir"], t7 / e["dir"]
    print(f"  [{e['dir']}]")
    cnt1, cnt7 = np.load(c1 / "counts.npy"), np.load(c7 / "counts.npy")
    msk1, msk7 = np.load(c1 / "mask.npy"), np.load(c7 / "mask.npy")
    check(np.array_equal(cnt1, cnt7), "counts.npy identical")
    check(np.array_equal(msk1, msk7), "mask.npy identical")

    z1, z7 = np.load(c1 / "metadata.npz"), np.load(c7 / "metadata.npz")
    check(sorted(z1.files) == sorted(z7.files), "metadata.npz same keys")
    bad = [k for k in z1.files if not np.array_equal(z1[k], z7[k], equal_nan=z1[k].dtype.kind == "f")]
    check(not bad, f"metadata.npz all arrays identical (mismatch: {bad}) "
                   "-- incl. image_id, is_train, is_val, refl_ids, d, intensity.sum.value")

    s1p, s7p = c1 / "strings.parquet", c7 / "strings.parquet"
    if s1p.exists() or s7p.exists():
        import polars as pl
        same = (s1p.exists() and s7p.exists()
                and pl.read_parquet(s1p).equals(pl.read_parquet(s7p)))
        check(same, "strings.parquet identical (source_refl, source_expt)")

    sb1, sb7 = np.load(c1 / "shoebox.npy"), np.load(c7 / "shoebox.npy")
    check(sb1.shape == sb7.shape, f"shoebox.npy same shape {sb7.shape}")
    check(not np.array_equal(sb1, sb7), "shoebox.npy DIFFERS (expected: transform changed)")
    m = msk7.astype(np.float32)
    exp7 = (np.arcsinh(cnt7.astype(np.float32) / scale) * m).astype(np.float32)
    check(np.allclose(sb7, exp7, rtol=1e-6, atol=1e-6),
          f"Test7 shoebox == arcsinh(counts/{scale:.4g})*mask (max|d|={np.abs(sb7-exp7).max():.3g})")
    b = 4.0
    x = cnt1.astype(np.float32)
    exp1 = (np.sqrt(0.5 * (x + np.sqrt(x * x + b)) + 1e-8) * msk1.astype(np.float32)).astype(np.float32)
    check(np.allclose(sb1, exp1, rtol=1e-5, atol=1e-5),
          f"Test1 shoebox == sqrt_squareplus(counts)*mask (max|d|={np.abs(sb1-exp1).max():.3g})")
    v1, v7 = sb1[msk1], sb7[msk7]
    for name, v in (("Test1 sqrt_squareplus", v1), ("Test7 asinh", v7)):
        p = np.percentile(v, [0, 1, 50, 99, 100])
        print(f"  info  {name:<22} valid-pixel input: min={p[0]:.3f} p1={p[1]:.3f} "
              f"median={p[2]:.3f} p99={p[3]:.3f} max={p[4]:.3f}")

for f in ("train_labels.csv", "val_labels.csv"):
    check((t1 / f).read_bytes() == (t7 / f).read_bytes(), f"{f} byte-identical (same split)")

bp = sorted(p.name for p in t1.glob("bg_prior*.npy"))
for name in bp:
    a = np.load(t1 / name, allow_pickle=True).item()
    c = np.load(t7 / name, allow_pickle=True).item() if (t7 / name).exists() else None
    check(c is not None and a.keys() == c.keys()
          and all(np.array_equal(np.asarray(a[k]), np.asarray(c[k])) for k in a),
          f"{name} identical")

w1 = np.load(t1 / "wilson_bg_running_sums.npy", allow_pickle=True).item()
w7 = np.load(t7 / "wilson_bg_running_sums.npy", allow_pickle=True).item()
check(np.array_equal(w1["B_array"], w7["B_array"]), "Wilson B_array identical to Test 1")
check(np.array_equal(w1["G_array"], w7["G_array"]), "Wilson G_array identical to Test 1")
check(int(w1["n_images"]) == int(w7["n_images"]) == 10, "Wilson n_images == 10 in both")

if fail:
    print(f"\nEQUIVALENCE CHECK FAILED ({len(fail)} item(s)) -- do NOT run Test 7 training.")
    sys.exit(1)
print("\nEQUIVALENCE CHECK PASSED: Test 7 chunks differ from Test 1 ONLY in shoebox.npy "
      "(and manifest 'transform').")
PY

# =========================================================================
# STEP 5 -- Test 1 chunk dir untouched
# =========================================================================
echo ""
echo "=== STEP 5: confirm Test 1 chunk files unchanged (sha256) ==="
( cd "$T1_CHUNK_DIR" && sha256sum --quiet -c "$HASH_FILE" ) \
    && echo "CONFIRMED: all Test 1 chunk files byte-identical to pre-run hashes." \
    || { echo "ERROR: Test 1 chunk files changed!"; exit 1; }
N_NOW=$(cd "$T1_CHUNK_DIR" && find . -type f | wc -l)
N_BEFORE=$(wc -l < "$HASH_FILE")
[[ "$N_NOW" == "$N_BEFORE" ]] || { echo "ERROR: Test 1 file count changed $N_BEFORE -> $N_NOW"; exit 1; }
echo "Test 1 file count unchanged: $N_NOW"

echo ""
echo "============================================================"
echo "TEST 7 stage A COMPLETE -- new chunks: $T7_CHUNK_DIR"
echo "Finished: $(date)"
echo "Next (separate approval): run_test7_train_predict_asinh_n10.sbatch"
echo "============================================================"
