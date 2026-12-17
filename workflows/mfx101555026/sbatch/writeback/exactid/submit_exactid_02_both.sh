#!/bin/bash
# Submit exact-ID write-back (stage 2) for Test 8 and Test 9, with no typing.
# Reads mapping_sha256 from both stage-1 reports, requires them to be equal,
# 64 hex, and equal to the hash from the passing compare check (EXPECTED).
# Refuses if any output already exists. Usage:  bash submit_exactid_02_both.sh
set -euo pipefail

BASE=/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SBATCH_FILE=$HERE/exactid_02_writeback.sbatch
EXPECTED=198726b705984319d8e868b63d9df9993640be4a7abf8a020490499f157cef12  # compare check, 2026-12-13

T8=full_test8_claude_minvar1_p13defect8
T9=full_test9_normal_qi_p13defect8

get_sha() {
  local rep=$BASE/runs/collision_train_predict_$1/predictions/preds_epoch_0024_exactid.mapping_report.json
  [[ -f "$rep" ]] || { echo "ERROR: missing $rep" >&2; exit 1; }
  grep -o '"mapping_sha256": "[0-9a-f]*"' "$rep" | grep -o '[0-9a-f]\{64\}'
}

[[ -s "$SBATCH_FILE" ]] || { echo "ERROR: $SBATCH_FILE missing or empty"; exit 1; }
bash -n "$SBATCH_FILE"

S8=$(get_sha $T8); S9=$(get_sha $T9)
echo "test8 sha: $S8"
echo "test9 sha: $S9"
[[ "$S8" =~ ^[0-9a-f]{64}$ ]] || { echo "ERROR: bad test8 sha"; exit 1; }
[[ "$S8" == "$S9" ]] || { echo "ERROR: test8 and test9 mapping differ"; exit 1; }
[[ "$S8" == "$EXPECTED" ]] || { echo "ERROR: sha != compare-check sha $EXPECTED"; exit 1; }

for t in $T8 $T9; do
  out=$BASE/runs/collision_train_predict_$t/predictions/mfx_refl_writeback_epoch_0024_exactid
  for p in "$out" "$out.writeback_report.json"; do
    [[ -e "$p" ]] && { echo "ERROR: $p exists (refusing to overwrite)"; exit 1; }
  done
done

echo "All checks OK. Submitting:"
sbatch --export=ALL,TEST=test8,MAPPING_SHA=$S8 "$SBATCH_FILE"
sbatch --export=ALL,TEST=test9,MAPPING_SHA=$S8 "$SBATCH_FILE"
