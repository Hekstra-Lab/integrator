#!/bin/bash
# Submit the four 1000-domain mosaicity datasets on Perlmutter: a GPU array (datsimx) and a CPU array
# (noise, truth table, manifest) where CPU task i starts when GPU task i succeeds.
#
#   bash submit.sh                 # all four datasets
#   ROWS=3 bash submit.sh          # one dataset (array index into datasets.tsv: 0 mos005 ... 3 mos050)
#   TEST=1 ROWS=3 bash submit.sh   # one shot per GPU of mos050 into $OUT_ROOT/_test, debug qos: measures
#                                  # the seconds per shot (datsimx.log "Ave time to sim a shot")
#   DRY=1 bash submit.sh           # print the sbatch commands only
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE"
source config.sh
left=$(grep -n '<SET_ME' config.sh | grep -v '^[0-9]*:#' || true)
[[ -z "$left" ]] || { echo "config.sh still has placeholders:" >&2; echo "$left" >&2; exit 1; }
[[ -L truth_table.py && ! -e truth_table.py ]] && { echo "truth_table.py is a dangling link: rsync with -L (--copy-links)" >&2; exit 1; }
for f in "$DATSIMX_ENV_SH" "$HERE/$SPEC_FILE" "$HERE/truth_table.py"; do [[ -r "$f" ]] || { echo "missing $f" >&2; exit 1; }; done
[[ "$(md5sum "$HERE/$SPEC_FILE" | cut -d' ' -f1)" == c3453d34536060f3717138782ce94088 ]] || { echo "$SPEC_FILE differs from the Cannon spectrum" >&2; exit 1; }
( source "$DATSIMX_ENV_SH"; command -v datsimx.sim >/dev/null && command -v braggaddnoise >/dev/null ) \
  || { echo "datsimx.sim or braggaddnoise not on PATH after sourcing $DATSIMX_ENV_SH" >&2; exit 1; }

NROWS=$(grep -v '^#' datasets.tsv | tail -n +2 | grep -cv '^[[:space:]]*$')
ROWS="${ROWS:-0-$((NROWS - 1))}"
TEST="${TEST:-0}"
gq="$GPU_QOS"; gt="$GPU_TIME"; ct="$CPU_TIME"
[[ "$TEST" == 1 ]] && { gq=debug; gt="00:30:00"; ct="01:00:00"; }
mkdir -p "$OUT_ROOT/logs"
gpu=(sbatch --parsable -A "$GPU_ACCOUNT" -q "$gq" -N "$GPU_NODES" -t "$gt" --array="$ROWS"
     -o "$OUT_ROOT/logs/%x_%A_%a.out" --export=ALL,TEST="$TEST" simulate_gpu.sbatch)
cpu=(sbatch --parsable -A "$CPU_ACCOUNT" -q "$CPU_QOS" -c "$CPU_CORES" --mem="$CPU_MEM" -t "$ct" --array="$ROWS"
     -o "$OUT_ROOT/logs/%x_%A_%a.out" --export=ALL,TEST="$TEST")
if [[ "${DRY:-0}" == 1 ]]; then
  echo "${gpu[*]}"; echo "${cpu[*]} --dependency=aftercorr:<gpu job> postprocess_cpu.sbatch"; exit 0
fi
g=$("${gpu[@]}")
c=$("${cpu[@]}" --dependency=aftercorr:"$g" postprocess_cpu.sbatch)
echo "rows $ROWS: GPU array $g -> CPU array $c; logs in $OUT_ROOT/logs"
