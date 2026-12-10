#!/bin/bash
# Tutorial-faithful PDZ2 EF-X reference run: laue-dials tutorial scripts, adapted only
# for env/partition. Mirrors process-slurm.sh block 1 -> block 2 using SLURM
# dependencies instead of waiting by hand, then expt_concat -> careless -> stats.
# Deviations from the tutorial:
#   - pass d runs the standard one_pass-from_off.sh; the tutorial's pass-d script needs
#     stills built with dials 3.14 / laue-dials 0.3.dev48 (laue-dials issue #49).
#   - block 2 does not re-run `off`: process-slurm.sh would overwrite the reindexed
#     pass-e off geometry while the delay jobs are reading it.
#
# Rebuild options, all off by default so the call above is unchanged:
#   REF_ROOT=dir       run directory (default laue_runs/pdz2_ref)
#   DATA_SRC=dir       images directory; a job after FETCH links its e35*.mccd into
#                      REF_ROOT/data, which is where one_pass-from_off.sh reads them
#   LINK_SCRIPTS=1     link this directory's scripts into REF_ROOT/scripts, from
#                      the checkout this file is in
#   PASS_D_START=0     pass d's start angle; 0 is what produced the reported numbers
#                      (rerun_pass_d.sh), 92 hits the sequence_to_stills bug
#   STAGES=integrate   stop after the 16 sweeps (skip expt_concat, careless, stats)
# The 16 sweeps then leave predicted.refl and poly_refined.expt per sweep, which
# ../cut_pdz2.sbatch cuts into shoeboxes.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REF_ROOT=${REF_ROOT:-/n/netscratch/hekstra_lab/Lab/laldama/laue_runs/pdz2_ref}
mkdir -p "$REF_ROOT/logs" "$REF_ROOT/data" "$REF_ROOT/scripts"
cd "$REF_ROOT"
FETCH=${1:?usage: run_pdz2_ref.sh FETCH_JOBID}
if [[ "${LINK_SCRIPTS:-0}" == 1 ]]; then
  for f in "$HERE"/*; do [[ -f $f ]] && ln -sfn "$f" "scripts/$(basename "$f")"; done
fi
if [[ -n "${DATA_SRC:-}" ]]; then
  FETCH=$(sbatch --parsable -p test -c 1 --mem=1G -t 00:20:00 -o logs/link_%j.out \
    --dependency=afterok:$FETCH --wrap "ln -sfn $DATA_SRC/e35*.mccd $REF_ROOT/data/ && ls $REF_ROOT/data | wc -l")
  echo "link images -> $FETCH"
fi
declare -A START_ANGLES=( ["c"]=0 ["d"]=${PASS_D_START:-92} ["e"]=181 ["f"]=361.5)
declare -A OSCS=( ["c"]=2 ["d"]=2 ["e"]=2 ["f"]=1)
gain=0.3
declare -A OFFJ
all=()
for pass in c d e f; do
  cb=x,y,z; [[ $pass == e ]] && cb=-x,y,-z
  j=$(sbatch --parsable --dependency=afterok:$FETCH scripts/one_pass-from_off.sh $pass off ${START_ANGLES[$pass]} ${OSCS[$pass]} $gain $cb)
  OFFJ[$pass]=$j; all+=("$j"); echo "off   $pass cb=$cb -> $j"
done
for delay in 50ns 100ns 200ns; do
  for pass in c d e f; do
    j=$(sbatch --parsable --dependency=afterok:${OFFJ[$pass]} scripts/one_pass-from_off.sh $pass $delay ${START_ANGLES[$pass]} ${OSCS[$pass]} $gain x,y,z)
    all+=("$j"); echo "$delay $pass -> $j"
  done
done
dep=$(IFS=:; echo "${all[*]}")
echo "sweeps: $dep"
[[ "${STAGES:-all}" == integrate ]] && exit 0
jc=$(sbatch --parsable --dependency=afterany:$dep scripts/concat.sbatch); echo "expt_concat -> $jc"
jl=$(sbatch --parsable --dependency=afterok:$jc scripts/careless-cdef-ohp-mlpw.sh $gain); echo "careless    -> $jl"
js=$(sbatch --parsable --dependency=afterok:$jl scripts/stats.sbatch); echo "stats       -> $js"
