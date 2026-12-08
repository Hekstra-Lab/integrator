#!/bin/bash
# GPU step: datsimx renders one dataset (array task = row of datasets.tsv), one MPI rank per GPU.
# Submitted by submit.sh, which passes account, qos, nodes, time and the array range.
#SBATCH -C gpu
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-task=1
#SBATCH -c 32
#SBATCH -J dsx_gpu
set -euo pipefail
HERE="${SLURM_SUBMIT_DIR:?submit with submit.sh from this directory}"
source "$HERE/config.sh"
source "$DATSIMX_ENV_SH"
source "$HERE/common.sh"
row_fields "${SLURM_ARRAY_TASK_ID:?run as an array job}"

TEST="${TEST:-0}"
if [[ "$TEST" == 1 ]]; then D="$OUT_ROOT/_test/$NAME"; test_flag=(--testShot); else D="$OUT_ROOT/$NAME"; test_flag=(); fi
T="$D/truth"
if [[ -f "$D/datsimx.done" ]]; then echo "== $NAME: datsimx already finished ($D/datsimx.done)"; exit 0; fi
if [[ -e "$T" ]]; then
  # a killed run leaves partial shots_*_rank*.h5; a rerun with another rank count would leave stale ones
  # that every later step globs, so nothing is reused or deleted automatically
  echo "== $NAME: $T exists without datsimx.done (a killed or running job). Remove it, then resubmit." >&2
  exit 1
fi
mkdir -p "$T"

# each rank must see the others; without a working mpi4py every rank is rank 0 and they overwrite one file
n=$(srun python -c 'from libtbx.mpi4py import MPI; c = MPI.COMM_WORLD; print(c.size)' | sort -u)
[[ "$n" == "$SLURM_NTASKS" ]] || { echo "MPI check failed: ranks report size '$n', expected $SLURM_NTASKS (see README, mpi4py)" >&2; exit 1; }

TOTALDEG=$(python -c "print($NUMIMG * $DEG_PER_IMG)")
cmd=(datsimx.sim "$T" --noNoise --waveImg --writeMtz --static --cuda --ndev 1
     --specFile "$HERE/$SPEC_FILE" --Nabc $NABC --run "$RUN" --mosSpread "$MOS" --mosDoms "$DOMS"
     --enSteps "$EN" --xtalSize "$XTAL" --numimg "$NUMIMG" --totalDeg "$TOTALDEG" "${test_flag[@]}" $EXTRA)
echo "== $NAME on $SLURM_NTASKS GPUs ($SLURM_JOB_NODELIST): ${cmd[*]}"
t0=$(date +%s)
srun --cpu-bind=cores "${cmd[@]}" > "$D/datsimx.log" 2>&1
t1=$(date +%s)
grep -E "Ave time to sim a shot" "$D/datsimx.log" || true
echo "{\"datsimx_seconds\": $((t1 - t0)), \"ranks\": $SLURM_NTASKS, \"job\": \"$SLURM_JOB_ID\", \"nodes\": \"$SLURM_JOB_NODELIST\", \"gpu\": \"$(nvidia-smi -L | head -1)\"}" > "$D/datsimx.done"
echo "== $NAME: datsimx done in $((t1 - t0)) s"
