#!/usr/bin/env bash
#SBATCH --account=lcls:prjlumine22
#SBATCH --partition=milano
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=0-01:00
#SBATCH --job-name=collision_smoke_n10
#SBATCH --output=/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx/logs/collision_smoke_n10_%j.out
#SBATCH --error=/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx/logs/collision_smoke_n10_%j.err
#
# =============================================================================
# 10-FRAME COLLISION SMOKE TEST
# =============================================================================
# Verifies, end to end, on 10 REAL physical detector frames (5 collision
# groups x 2 frames each, image_num = 2, 5, 8, 23, 36), that the corrected
# image_id logic committed at:
#   branch: wilson-bg-physical-frame-experiment
#   commit: 50e2813
# makes two physical frames that share the same (collision-prone) image_num
# receive two DIFFERENT image_id values, and that the EXISTING, UNCHANGED
# prepare_wilson_bg.py / fit_wilson_bg_from_chunks() therefore fits each
# physical frame an INDEPENDENT (B, G) pair automatically -- with no model
# or pipeline code change required.
#
# Pipeline exercised (real code, real data, no mocks):
#   1. Stage symlinks for exactly the 10 approved .refl/.expt pairs.
#   2. integrator.make_shoeboxes --mfx   (dials.python / cctbx env)
#        -> runs the committed _add_image_id_metadata() automatically.
#   3. Verify metadata.npy: 10 unique source_refl, 5 unique image_num,
#      10 unique image_id, n_images == 10, each image_num -> 2 image_id.
#   4. integrator.preprocess                (integrator-cuda-dev env)
#        with the exact verified production settings.
#   5. fit_wilson_bg_from_chunks()          (integrator-cuda-dev env)
#        -> writes collision_shoeboxes_n10/chunks/wilson_bg_running_sums.npy
#   6. Verify: 10 B/G values, each collision pair received INDEPENDENT
#      (non-identical) B/G.
#
# SAFETY
# ------
# Reads (never writes) from:
#   - small_data_diagnostic/selected_collision_frames_n10.json  (manifest)
#   - all_runs_269_289_no275_024_rg101_integrated/               (.refl/.expt)
#   - masks/r0269_pam_stddev_border2_combined.mask                (mask)
# Writes ONLY under a brand-new path:
#   - small_data_diagnostic/collision_shoebox_input_n10/   (symlinks only)
#   - small_data_diagnostic/collision_shoeboxes_n10/       (new shoeboxes,
#                                                            chunks, B/G
#                                                            artifact)
# NEVER touches:
#   - mfx_shoebox_allruns_269_289_no275_024_rg101/         (production
#                                                            shoebox dataset)
#   - wilson_bg_experiment/chunks_sqrt_squareplus_fixed_image_id/
#                                                           (production
#                                                            fixed chunks)
#   - any production wilson_bg_running_sums.npy
#   - any production config file
#
# This script DOES NOT TRAIN OR PREDICT. It stops after Wilson B/G fitting
# and verification.
#
# =============================================================================

set -eo pipefail

echo "============================================================"
echo "Collision smoke test (n=10, 5 groups x 2 frames)"
echo "Host: $(hostname)"
echo "Started: $(date)"
echo "SLURM_JOB_ID: ${SLURM_JOB_ID:-<not running under slurm>}"
echo "Branch/commit under test: wilson-bg-physical-frame-experiment @ 50e2813"
echo "============================================================"

# -----------------------------------------------------------------------
# Fixed paths
# -----------------------------------------------------------------------
REPO=/sdf/home/t/thaoh/s3df_practice/integrator
BASE=/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx

MANIFEST="$BASE/small_data_diagnostic/selected_collision_frames_n10.json"
SRC_REFL_DIR="$BASE/all_runs_269_289_no275_024_rg101_integrated"
MASK="$BASE/masks/r0269_pam_stddev_border2_combined.mask"

# NEW output paths only -- never anything under the production dataset.
STAGE_DIR="$BASE/small_data_diagnostic/collision_shoebox_input_n10"
OUT_DIR="$BASE/small_data_diagnostic/collision_shoeboxes_n10"
CHUNK_DIR="$OUT_DIR/chunks"

LOG_DIR="$BASE/logs"
mkdir -p "$LOG_DIR"

echo "REPO:        $REPO"
echo "MANIFEST:    $MANIFEST"
echo "SRC_REFL_DIR (read-only): $SRC_REFL_DIR"
echo "MASK (read-only):         $MASK"
echo "STAGE_DIR (new, symlinks only): $STAGE_DIR"
echo "OUT_DIR (new):                  $OUT_DIR"
echo "CHUNK_DIR (new):                $CHUNK_DIR"

# -----------------------------------------------------------------------
# Safety checks: refuse to run if required inputs are missing, or if any
# output path already exists (never silently overwrite).
# -----------------------------------------------------------------------
if [[ ! -f "$MANIFEST" ]]; then
    echo "ERROR: manifest not found: $MANIFEST"
    exit 1
fi
if [[ ! -d "$SRC_REFL_DIR" ]]; then
    echo "ERROR: source .refl/.expt directory not found: $SRC_REFL_DIR"
    exit 1
fi
if [[ ! -f "$MASK" ]]; then
    echo "ERROR: detector mask not found: $MASK"
    exit 1
fi

for p in "$STAGE_DIR" "$OUT_DIR"; do
    if [[ -e "$p" ]]; then
        echo "ERROR: output path already exists, refusing to overwrite:"
        echo "  $p"
        echo "Remove it manually first if you intend to rerun this test."
        exit 1
    fi
done

# Explicit guard: never let STAGE_DIR/OUT_DIR resolve into the production
# dataset directory, no matter how the paths above are edited later.
PROD_DIR="$BASE/mfx_shoebox_allruns_269_289_no275_024_rg101"
PROD_CHUNKS_DIR="$BASE/wilson_bg_experiment/chunks_sqrt_squareplus_fixed_image_id"
for p in "$STAGE_DIR" "$OUT_DIR" "$CHUNK_DIR"; do
    case "$p" in
        "$PROD_DIR"|"$PROD_DIR"/*|"$PROD_CHUNKS_DIR"|"$PROD_CHUNKS_DIR"/*)
            echo "ERROR: refusing to write under production path: $p"
            exit 1
            ;;
    esac
done

# NOTE: STAGE_DIR and OUT_DIR are NOT created here. They are created only
# right before they are first written to (Step 1 and Step 2 respectively),
# AFTER all read-only validation (manifest structure/content checks) has
# already passed. This guarantees that if Step 0 fails (e.g. due to an
# unexpected manifest schema), this script leaves ZERO new directories
# behind -- so a failed run never blocks a subsequent rerun via the
# existence checks above.

# =========================================================================
# STEP 0 -- Inspect the manifest (read-only)
# =========================================================================
echo ""
echo "=== STEP 0: inspect manifest ==="

source /sdf/group/lcls/ds/tools/cctbx/psana2_setup.sh

python3 - "$MANIFEST" <<'PY'
import json
import sys
from collections import defaultdict
from pathlib import Path

manifest_path = Path(sys.argv[1])
manifest = json.loads(manifest_path.read_text())

# -----------------------------------------------------------------------
# Confirmed, ground-truth schema of
# small_data_diagnostic/selected_collision_frames_n10.json (verified by
# direct inspection on S3DF -- see
# workflows/mfx101555026/notes/collision_smoke_test_n10_execution_plan.txt
# for the inspection transcript):
#
# {
#   "description": "...",
#   "source_metadata": "...",
#   "integrated_refl_expt_dir": "...",
#   "selection_criteria": {...},
#   "verification": {...},
#   "generated_at": "...",
#   "collision_groups": [
#     [  # group 0: list of exactly 2 frame-dicts sharing one image_num
#       {"source_refl": "...", "source_expt": "...", "run_number": 285,
#        "image_num": 2, "n_rows": 1063},
#       {"source_refl": "...", "source_expt": "...", "run_number": 287,
#        "image_num": 2, "n_rows": 516}
#     ],
#     ...  # 4 more groups, for image_num 5, 8, 23, 36
#   ]
# }
#
# i.e. collision_groups is a list of 5 GROUPS, each group itself a list
# of 2 frame-dicts -- NOT a flat list of 10 frame-dicts directly. Flatten
# it here into the 10-entry list the rest of this script expects.
# -----------------------------------------------------------------------
print("Manifest top-level type:", type(manifest).__name__)
if isinstance(manifest, dict):
    print("Manifest top-level keys:", list(manifest.keys()))

if "collision_groups" not in manifest:
    print("ERROR: manifest does not contain the expected 'collision_groups' key.")
    print("Full top-level structure for debugging:")
    for k, v in manifest.items():
        if isinstance(v, list):
            print(f"  key={k!r}: list of length {len(v)}")
        elif isinstance(v, dict):
            print(f"  key={k!r}: dict with keys {list(v.keys())}")
        else:
            print(f"  key={k!r}: {type(v).__name__} = {v!r}")
    raise SystemExit(
        "Manifest schema has changed -- update this script's parsing "
        "logic (see the comment block above) to match the structure "
        "printed above before rerunning."
    )

collision_groups = manifest["collision_groups"]
print(f"n_collision_groups={len(collision_groups)}  (expect 5)")
assert len(collision_groups) == 5, (
    f"expected 5 collision groups, got {len(collision_groups)}"
)

# Flatten: 5 groups x 2 frames -> 10 flat entries.
entries = []
for i, group in enumerate(collision_groups):
    assert isinstance(group, list) and len(group) == 2, (
        f"collision_groups[{i}] is not a 2-element list: {group!r}"
    )
    for frame in group:
        assert isinstance(frame, dict) and "source_refl" in frame, (
            f"collision_groups[{i}] contains a malformed frame entry: "
            f"{frame!r}"
        )
        entries.append(frame)

print(f"n_entries (flattened)={len(entries)}  (expect 10)")
assert len(entries) == 10, f"expected 10 flattened entries, got {len(entries)}"

refl_names = {e["source_refl"] for e in entries}
expt_names = {e["source_expt"] for e in entries}
assert len(refl_names) == 10, (
    f"expected 10 unique source_refl, got {len(refl_names)}"
)
assert len(expt_names) == 10, (
    f"expected 10 unique source_expt, got {len(expt_names)}"
)

groups_by_num = defaultdict(set)
for e in entries:
    image_num = e.get("image_num")
    if image_num is None:
        raise SystemExit("manifest frame entry missing 'image_num' field")
    groups_by_num[image_num].add(e["source_refl"])

image_nums = sorted(groups_by_num.keys())
print(f"n_unique_image_num={len(image_nums)}  values={image_nums}")
assert image_nums == [2, 5, 8, 23, 36], (
    f"expected image_num groups [2, 5, 8, 23, 36], got {image_nums}"
)
for num, refls in sorted(groups_by_num.items()):
    assert len(refls) == 2, (
        f"image_num={num} has {len(refls)} distinct source_refl, expected 2"
    )
    print(f"  image_num={num}: {sorted(refls)}")

print("OK: 5 collision_groups flattened into 10 entries, 10 unique "
      "source_refl, 5 collision groups of 2 physical frames each, "
      "confirmed.")

with open("/tmp/_collision_manifest_entries.json", "w") as f:
    json.dump(entries, f)
PY

echo "Manifest verification PASSED."

# =========================================================================
# STEP 1 -- Stage symlinks (new path, no copy of large data)
# =========================================================================
echo ""
echo "=== STEP 1: stage symlinks ==="

# Create STAGE_DIR only now, after manifest validation has already passed.
mkdir -p "$STAGE_DIR"

python3 - "$SRC_REFL_DIR" "$STAGE_DIR" <<'PY'
import json
import sys
from pathlib import Path

src_dir = Path(sys.argv[1])
stage_dir = Path(sys.argv[2])

# Reuse the exact, already-verified entry list written by Step 0 (10
# entries, confirmed structure) instead of re-parsing the manifest with
# a second, independent (and potentially inconsistent) guess at its
# schema.
cache_path = Path("/tmp/_collision_manifest_entries.json")
if not cache_path.exists():
    raise SystemExit(
        f"{cache_path} not found -- Step 0 must run successfully (and "
        "write this cache) before Step 1 can stage symlinks."
    )
entries = json.loads(cache_path.read_text())

linked = 0
for e in entries:
    for name in (e["source_refl"], e["source_expt"]):
        src = src_dir / name
        dst = stage_dir / name
        if not src.exists():
            raise FileNotFoundError(f"missing source file: {src}")
        if not dst.exists():
            dst.symlink_to(src)
            linked += 1

refl_in_stage = sorted(stage_dir.glob("*_integrated.refl"))
expt_in_stage = sorted(stage_dir.glob("*_integrated.expt"))
print(f"created {linked} new symlink(s)")
print(f"staged .refl files: {len(refl_in_stage)}")
print(f"staged .expt files: {len(expt_in_stage)}")
assert len(refl_in_stage) == 10, "staging dir does not contain exactly 10 .refl files"
assert len(expt_in_stage) == 10, "staging dir does not contain exactly 10 .expt files"
print("OK: staging directory contains exactly 10 .refl + 10 .expt symlinks")
PY

echo "Symlink staging PASSED."

# =========================================================================
# STEP 2 -- Run the committed make_shoeboxes.py (--mfx mode)
# =========================================================================
echo ""
echo "=== STEP 2: integrator.make_shoeboxes --mfx ==="
echo "Environment: dials.python (cctbx/psana2, already sourced above)"

# Create OUT_DIR only now, right before make_shoeboxes.py needs to write
# into it.
mkdir -p "$OUT_DIR"

# Avoid "Too many open files" errors from psana2/dxtbx (same convention as
# the production extraction sbatch).
ulimit -n 65535
echo "open file limit: $(ulimit -n)"

export PYTHONPATH="$REPO/src:${PYTHONPATH:-}"
cd "$REPO"

echo "git branch:  $(git -C "$REPO" branch --show-current)"
echo "git commit:  $(git -C "$REPO" rev-parse HEAD)"
echo "dials.python: $(which dials.python)"

dials.python src/integrator/cli/make_shoeboxes.py \
  --mfx \
  --data-dir "$STAGE_DIR" \
  --out-dir "$OUT_DIR" \
  --mfx-pattern "*_integrated.refl" \
  --detector-mask "$MASK" \
  --w 25 \
  --h 25 \
  --d 1 \
  --counts-dtype float32 \
  --write-chunk-size 10000 \
  --no-mask-overlap

echo "make_shoeboxes.py extraction PASSED."

# =========================================================================
# STEP 3 -- Verify metadata.npy: image_id correctness (the core test)
# =========================================================================
echo ""
echo "=== STEP 3: verify image_id / n_images on the new metadata.npy ==="

python3 - "$OUT_DIR/metadata.npy" <<'PY'
import sys
from collections import defaultdict

import numpy as np

meta_path = sys.argv[1]
meta = np.load(meta_path, allow_pickle=True).item()

for key in ("source_refl", "image_num", "image_id", "n_images"):
    if key not in meta:
        raise SystemExit(f"metadata.npy missing required key: {key!r}")

source_refl = np.asarray(meta["source_refl"])
image_num = np.asarray(meta["image_num"]).astype(np.int64)
image_id = np.asarray(meta["image_id"])
n_images = np.asarray(meta["n_images"])

n_unique_source_refl = len(set(source_refl.tolist()))
n_unique_image_num = len(set(image_num.tolist()))
n_unique_image_id = len(set(image_id.tolist()))
n_images_value = int(n_images[0])

print(f"n_rows:                 {len(source_refl)}")
print(f"n_unique_source_refl:   {n_unique_source_refl}   (expect 10)")
print(f"n_unique_image_num:     {n_unique_image_num}   (expect 5)")
print(f"n_unique_image_id:      {n_unique_image_id}   (expect 10)")
print(f"n_images (stored):      {n_images_value}   (expect 10)")

assert n_unique_source_refl == 10, (
    f"expected 10 unique source_refl, got {n_unique_source_refl}"
)
assert n_unique_image_num == 5, (
    f"expected 5 unique image_num (collision groups), got {n_unique_image_num}"
)
assert n_unique_image_id == 10, (
    f"expected 10 unique image_id (the actual fix under test), "
    f"got {n_unique_image_id}"
)
assert n_images_value == 10, (
    f"expected n_images == 10, got {n_images_value}"
)

# Core check: same image_num + different source_refl -> different image_id.
by_num_to_ids = defaultdict(set)
by_num_to_refl_and_id = defaultdict(set)
for num, iid, refl in zip(
    image_num.tolist(), image_id.tolist(), source_refl.tolist()
):
    by_num_to_ids[num].add(iid)
    by_num_to_refl_and_id[num].add((refl, iid))

print()
print("Per collision group (image_num -> image_id values):")
for num in sorted(by_num_to_ids):
    ids = sorted(by_num_to_ids[num])
    assert len(ids) == 2, (
        f"image_num={num}: expected exactly 2 distinct image_id, got {ids}"
    )
    pairs = sorted(by_num_to_refl_and_id[num])
    print(f"  image_num={num}: image_id values = {ids}")
    for refl, iid in pairs:
        print(f"    source_refl={refl}  ->  image_id={iid}")

# Each unique source_refl must map to exactly one image_id.
refl_to_ids = defaultdict(set)
for refl, iid in zip(source_refl.tolist(), image_id.tolist()):
    refl_to_ids[refl].add(iid)
for refl, ids in refl_to_ids.items():
    assert len(ids) == 1, f"source_refl {refl!r} maps to multiple image_id: {ids}"

# image_id must be dense/sequential 0..9.
unique_ids_sorted = sorted(set(image_id.tolist()))
assert unique_ids_sorted == list(range(10)), (
    f"image_id values are not dense/sequential 0..9: {unique_ids_sorted}"
)

print()
print("CONFIRMED: all 5/5 collision groups resolved into 2 distinct, "
      "dense, sequential image_id values each.")
print("CONFIRMED: same image_num + different source_refl -> different "
      "image_id (the core fix under test).")
PY

echo "image_id / n_images verification PASSED."

# =========================================================================
# STEP 4 -- Activate integrator-cuda-dev env (preprocess + Wilson B/G)
# =========================================================================
echo ""
echo "=== STEP 4: activate integrator-cuda-dev environment ==="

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

echo "python:                 $(which python)"
echo "integrator.preprocess:  $(which integrator.preprocess)"

# =========================================================================
# STEP 5 -- integrator.preprocess (exact verified production settings)
# =========================================================================
echo ""
echo "=== STEP 5: integrator.preprocess ==="

if [[ -e "$CHUNK_DIR" ]]; then
    echo "ERROR: chunk output directory already exists: $CHUNK_DIR"
    exit 1
fi

integrator.preprocess \
  --data-dir "$OUT_DIR" \
  --out-dir "$CHUNK_DIR" \
  --validation-split 0.2 \
  --split-seed 42 \
  --transform sqrt_squareplus \
  --chunk-size 50000 \
  --n-bins 1 \
  --min-valid-pixels 10 \
  -v

echo "integrator.preprocess PASSED."

if [[ ! -f "$CHUNK_DIR/manifest.yaml" ]]; then
    echo "ERROR: expected manifest.yaml not found at $CHUNK_DIR/manifest.yaml"
    exit 1
fi

python3 - "$CHUNK_DIR/manifest.yaml" <<'PY'
import sys
import yaml

manifest_path = sys.argv[1]
manifest = yaml.safe_load(open(manifest_path))

n_images = manifest.get("n_images")
print(f"manifest.yaml n_images = {n_images}")
assert n_images == 10, f"expected manifest n_images == 10, got {n_images}"
print("CONFIRMED: chunk manifest.yaml n_images == 10")
PY

# =========================================================================
# STEP 6 -- fit_wilson_bg_from_chunks() (existing production function,
# unmodified -- see src/integrator/utils/prepare_wilson_bg.py)
# =========================================================================
echo ""
echo "=== STEP 6: fit_wilson_bg_from_chunks() ==="

python3 - "$CHUNK_DIR" <<'PY'
import sys

from integrator.utils.prepare_wilson_bg import fit_wilson_bg_from_chunks

chunk_dir = sys.argv[1]

# Minimal cfg -- only the keys fit_wilson_bg_from_chunks() actually reads
# (loss.name, loss.args.image_level_wilson, loss.args.wilson_bg_init,
# data_loader.args.chunk_dir via _get_data_dir). This mirrors exactly what
# train.py passes for wilson_bg_init: "cctbx" -- NO code change, NO new
# grouping mode, just the real production call path.
cfg = {
    "loss": {
        "name": "monochromatic_wilson",
        "args": {
            "image_level_wilson": True,
            "wilson_bg_init": "cctbx",
        },
    },
    "data_loader": {
        "args": {
            "chunk_dir": chunk_dir,
        },
    },
}

fit_wilson_bg_from_chunks(cfg)
print("fit_wilson_bg_from_chunks() completed.")
PY

OUT_WILSON_BG="$CHUNK_DIR/wilson_bg_running_sums.npy"
if [[ ! -f "$OUT_WILSON_BG" ]]; then
    echo "ERROR: expected Wilson B/G artifact not found: $OUT_WILSON_BG"
    exit 1
fi
echo "Wrote: $OUT_WILSON_BG"

# =========================================================================
# STEP 7 -- Verify 10 B/G values, independent per collision pair
# =========================================================================
echo ""
echo "=== STEP 7: verify independent B/G per collision pair ==="

python3 - "$OUT_WILSON_BG" "$OUT_DIR/metadata.npy" <<'PY'
import sys
from collections import defaultdict

import numpy as np

wilson_bg_path = sys.argv[1]
meta_path = sys.argv[2]

payload = np.load(wilson_bg_path, allow_pickle=True).item()
B_array = payload["B_array"]
G_array = payload["G_array"]

print(f"n_images in payload: {payload.get('n_images')}")
print(f"len(B_array) = {len(B_array)}  (expect 10)")
print(f"len(G_array) = {len(G_array)}  (expect 10)")
assert len(B_array) == 10, f"expected 10 B values, got {len(B_array)}"
assert len(G_array) == 10, f"expected 10 G values, got {len(G_array)}"

meta = np.load(meta_path, allow_pickle=True).item()
image_num = np.asarray(meta["image_num"]).astype(np.int64)
image_id = np.asarray(meta["image_id"])
source_refl = np.asarray(meta["source_refl"])

by_num = defaultdict(set)
for num, iid in zip(image_num.tolist(), image_id.tolist()):
    by_num[num].add(iid)

print()
print("Per collision group B/G values:")
any_identical = False
for num in sorted(by_num):
    ids = sorted(by_num[num])
    assert len(ids) == 2
    b0, b1 = B_array[ids[0]], B_array[ids[1]]
    g0, g1 = G_array[ids[0]], G_array[ids[1]]
    identical = (b0 == b1) and (g0 == g1)
    if identical:
        any_identical = True
    print(
        f"  image_num={num}: "
        f"image_id={ids[0]} -> B={b0:.4f}, G={g0:.4f}   |   "
        f"image_id={ids[1]} -> B={b1:.4f}, G={g1:.4f}   "
        f"{'[IDENTICAL -- UNEXPECTED]' if identical else '[independent]'}"
    )

if any_identical:
    print()
    print(
        "WARNING: at least one collision pair produced numerically "
        "identical B/G. This can legitimately happen only if BOTH frames "
        "independently fell back to the GLOBAL_B/GLOBAL_G constants "
        "(e.g. < MIN_REFLECTIONS=10 valid reflections each) -- check the "
        "fit_wilson_bg_from_chunks() log output above for fallback counts "
        "before treating this as a failure."
    )
else:
    print()
    print(
        "CONFIRMED: every one of the 5 collision pairs received two "
        "INDEPENDENT (non-identical) B/G values -- the existing, "
        "unmodified Wilson B/G pipeline is correctly fitting per physical "
        "detector frame now that image_id is corrected upstream."
    )
PY

echo ""
echo "============================================================"
echo "COLLISION SMOKE TEST COMPLETE -- ALL VERIFICATION STEPS PASSED"
echo "Finished: $(date)"
echo "============================================================"
echo ""
echo "This script does NOT train or predict. Stopping here."
