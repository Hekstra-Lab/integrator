#!/usr/bin/env bash
# Submit the four Test 8 Claude obs_min_var runs. Refuses if any run dir
# already exists or the configs do not verify. Does NOT write configs.
#
#   bash submit_minvar.sh            # dry run: checks only, prints sbatch commands
#   bash submit_minvar.sh --submit   # actually submit
set -eo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUNS_DIR=/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx/small_data_diagnostic/runs_n10
TAGS=(minvar001 minvar01 minvar05 minvar1)

python3 "$HERE/make_minvar_configs.py" --verify

for t in "${TAGS[@]}"; do
    d="$RUNS_DIR/collision_train_predict_n10_test8_claude_$t"
    [[ -e "$d" ]] && { echo "ERROR: $d exists; refusing"; exit 1; }
done
echo "no target run dir exists: OK"

LOG="$HERE/submitted_jobs.txt"
# Chain the jobs so only one trains at a time:
#   minvar001 -> minvar01 -> minvar05 -> minvar1
# Each job starts only after the previous one exits successfully (afterok).
previous=""

for t in "${TAGS[@]}"; do
    if [[ -n "$previous" ]]; then
        cmd=(sbatch --dependency=afterok:"$previous" \
            --job-name="test8_claude_$t" \
            --export=ALL,TAG="$t" \
            "$HERE/run_minvar_train_predict.sbatch")
    else
        cmd=(sbatch \
            --job-name="test8_claude_$t" \
            --export=ALL,TAG="$t" \
            "$HERE/run_minvar_train_predict.sbatch")
    fi

    if [[ "$1" == "--submit" ]]; then
        out=$("${cmd[@]}")
        echo "$t: $out" | tee -a "$LOG"
        previous=$(echo "$out" | awk '{print $4}')
        if ! [[ "$previous" =~ ^[0-9]+$ ]]; then
            echo "ERROR: could not parse job id from sbatch output: '$out'; stopping chain"
            exit 1
        fi
    else
        echo "[dry-run] ${cmd[*]}"
        previous="<jobid_of_$t>"
    fi
done
[[ "$1" == "--submit" ]] && date >> "$LOG"
[[ "$1" == "--submit" ]] || echo "Dry run only. Re-run with --submit."
