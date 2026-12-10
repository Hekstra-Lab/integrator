#!/bin/bash
# One command for the whole mono chain: preflight -> train -> predict/DIALS/
# phenix/peaks/merging_stats -> per-run figures -> comparison plots.
#
# Each stage is its own SLURM job, chained with --dependency=afterok, because
# training wants its own GPU allocation for hours and a single job would hold a
# GPU idle through DIALS/phenix. Submitting the chain up front means one command,
# everything queued, each stage starting when its input exists, and a failure
# stopping the rest instead of cascading garbage.
#
#   ./run_all.sh                          # the full chain, new run
#   ./run_all.sh --from pipeline          # training already done
#   ./run_all.sh --from figures --run-name mono_hewl9b7c
#   ./run_all.sh --only plots
#   ./run_all.sh --dry-run                # print the sbatch calls, submit nothing
#
# Options:
#   --run-name NAME   run directory under $OUT (default: mono_hewl9b7c_<date>)
#   --from STAGE      start here (train | pipeline | figures | plots)
#   --to STAGE        stop after here
#   --only STAGE      exactly one stage
#   --epochs N        training epochs (default 40)
#   --score-epochs S  which checkpoints the downstream chain scores:
#                     last | every:<n> | all | <int>. Default every:5 --
#                     mono scales with DIALS and refines with phenix on
#                     CPU, so a trajectory is affordable here.
#   --config FILE     training config (default configs/mono/hewl9b7c_mono.yaml)
#   --process-cfg F   downstream DIALS/phenix config (default from env.sh)
#   --merged          the model merges internally: score its merged.mtz
#                     through phenix (I and F) with no DIALS step
#   --cpu-scoring     split the pipeline stage: predict on the GPU
#                     (PREDICT_ONLY=1, PREDICT_WALLTIME, default 02:00:00), then
#                     DIALS/phenix/peaks as a CPU job on $CPU_PARTITION
#                     (SKIP_PREDICT=1, SCORE_WALLTIME, default 08:00:00), so
#                     the GPU is not held through CPU work. Not with --merged.
#                     PREDICT_DONE=1 in the environment skips the GPU predict
#                     and submits the CPU job alone, for a run whose predict
#                     succeeded and whose scoring failed:
#                     PREDICT_DONE=1 ./run_all.sh --from pipeline --cpu-scoring ...
#   --no-preflight    skip the pre-submission validation
#
# RB_EXPORT=1 in the environment is passed to the pipeline stage (03_pipeline.sh).
#   --dry-run         print, submit nothing

set -euo pipefail
cd "$(dirname "$0")"
source ./env.sh

STAGES=(train pipeline figures plots)
FROM=train
TO=plots
EPOCHS="${EPOCHS:-40}"
SCORE_EPOCHS="${SCORE_EPOCHS:-every:5}"
DRY=0
MERGED="${MERGED:-0}"
PREFLIGHT=1
CPU_SCORING=0
RUN_NAME="${RUN_NAME:-mono_hewl9b7c_$(date +%Y%m%d)}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --run-name)      RUN_NAME="$2"; shift 2;;
        --from)          FROM="$2"; shift 2;;
        --to)            TO="$2"; shift 2;;
        --only)          FROM="$2"; TO="$2"; shift 2;;
        --epochs)        EPOCHS="$2"; shift 2;;
        --score-epochs)  SCORE_EPOCHS="$2"; shift 2;;
        --config)        CONFIG="$2"; shift 2;;
        --process-cfg)   PROCESS_CFG="$2"; shift 2;;
        --merged)        MERGED=1; shift;;
        --cpu-scoring)   CPU_SCORING=1; shift;;
        --no-preflight)  PREFLIGHT=0; shift;;
        --dry-run)       DRY=1; shift;;
        -h|--help)       sed -n '2,30p' "$0"; exit 0;;
        *) echo "ERROR: unknown argument '$1'" >&2; exit 1;;
    esac
done

index_of() {
    local want="$1" i=0
    for s in "${STAGES[@]}"; do
        [[ "$s" == "$want" ]] && { echo "$i"; return; }
        i=$((i + 1))
    done
    echo "ERROR: unknown stage '$want' (want one of ${STAGES[*]})" >&2
    exit 1
}
from_i=$(index_of "$FROM")
to_i=$(index_of "$TO")
[[ "$from_i" -le "$to_i" ]] || { echo "ERROR: --from is after --to" >&2; exit 1; }

run_dir="$OUT/$RUN_NAME"
echo "run name : $RUN_NAME"
echo "run dir  : $run_dir"
echo "stages   : ${STAGES[*]:$from_i:$((to_i - from_i + 1))}"
echo "config   : $CONFIG"
[[ -n "${WB_PROJECT:-}" ]] && echo "wandb    : $WB_PROJECT"
echo

# Validate before anything is queued: a bad path should cost seconds, not a
# place in the queue followed by an immediate failure.
if [[ "$PREFLIGHT" == "1" && "$DRY" == "0" && "$from_i" -eq 0 ]]; then
    source "$MAMBA_SH"
    micromamba activate "$ENV_TRAIN"
    python "$INTEGRATOR_ROOT/scripts/preflight.py" --config "$CONFIG"
    echo
fi

submit() {  # submit <name> <dependency-or-empty> <sbatch args...>
    local name="$1" dep="$2"; shift 2
    local depflag=()
    [[ -n "$dep" ]] && depflag=(--dependency="afterok:$dep")
    if [[ "$DRY" == "1" ]]; then
        echo "[$name] sbatch ${depflag[*]} $*" >&2
        echo "<${name}_jobid>"
        return
    fi
    local id
    # `|| return 1`: errexit does not reach inside $(...), so without it a
    # rejected sbatch returned an empty id and the next stage was submitted
    # with no dependency at all; the caller's assignment now fails and stops
    # the script.
    id=$(sbatch --parsable "${depflag[@]}" "$@") || { echo "ERROR: sbatch rejected the $name job" >&2; return 1; }
    echo "  $name -> job $id${dep:+ (after $dep)}" >&2
    echo "$id"
}

# gpu_test caps a one-GPU job at under 8 cores and under ~64 GB per GPU.
# PARTITION=gpu MEM=110G for a dataset that does not fit: hewl_9b7c loads
# ~30 GB of counts and masks as float32 before the model (see CLAUDE.md).
GPU_ARGS=(-p "${PARTITION:-gpu_test}" --gres=gpu:1 -t "${WALLTIME:-12:00:00}" -c 7 --mem="${MEM:-60G}")
CPU_ARGS=(-p "${CPU_PARTITION:-shared}" -t 02:00:00 -c 4 --mem=32G)

dep=""
declare -A jobs

if [[ "$from_i" -le 0 && "$to_i" -ge 0 ]]; then
    jobs[train]=$(RUN_NAME="$RUN_NAME" EPOCHS="$EPOCHS" CONFIG="$CONFIG" \
        NUM_WORKERS="${NUM_WORKERS:-6}" \
        submit train "$dep" "${GPU_ARGS[@]}" ./02b_train_requeue.sh)
    dep="${jobs[train]}"
fi

if [[ "$from_i" -le 1 && "$to_i" -ge 1 ]]; then
    pipe_env="RUN_DIR=$run_dir PROCESS_CFG=$PROCESS_CFG SCORE_EPOCHS=$SCORE_EPOCHS MERGED=$MERGED RB_EXPORT=${RB_EXPORT:-0}"
    if [[ "$CPU_SCORING" == "1" ]]; then
        [[ "$MERGED" == "1" ]] && { echo "ERROR: --cpu-scoring is for the DIALS chain, not --merged" >&2; exit 1; }
        if [[ "${PREDICT_DONE:-0}" == "1" ]]; then
            # the predictions are already on disk (a scoring job failed after
            # its predict succeeded): submit the CPU stage alone, no GPU
            jobs[predict]="$dep"
        else
            jobs[predict]=$(submit predict "$dep" "${GPU_ARGS[@]}" -t "${PREDICT_WALLTIME:-02:00:00}" \
                -J predict -o "predict_%j.out" -e "predict_%j.err" \
                --wrap "cd $KIT_DIR && $pipe_env PREDICT_ONLY=1 ./03_pipeline.sh")
        fi
        jobs[pipeline]=$(submit pipeline "${jobs[predict]}" \
            -p "${CPU_PARTITION:-shared}" -t "${SCORE_WALLTIME:-08:00:00}" -c 4 --mem=32G \
            -J pipeline -o "pipeline_%j.out" -e "pipeline_%j.err" \
            --wrap "cd $KIT_DIR && $pipe_env SKIP_PREDICT=1 ./03_pipeline.sh")
    else
        jobs[pipeline]=$(submit pipeline "$dep" "${GPU_ARGS[@]}" \
            -J pipeline -o "pipeline_%j.out" -e "pipeline_%j.err" \
            --wrap "cd $KIT_DIR && $pipe_env ./03_pipeline.sh")
    fi
    dep="${jobs[pipeline]}"
fi

if [[ "$from_i" -le 2 && "$to_i" -ge 2 ]]; then
    jobs[figures]=$(submit figures "$dep" "${CPU_ARGS[@]}" \
        -J figures -o "figures_%j.out" -e "figures_%j.err" \
        --wrap "cd $KIT_DIR && ./04_figures.sh $run_dir")
    dep="${jobs[figures]}"
fi

if [[ "$from_i" -le 3 && "$to_i" -ge 3 ]]; then
    jobs[plots]=$(submit plots "$dep" "${CPU_ARGS[@]}" \
        -J plots -o "plots_%j.out" -e "plots_%j.err" \
        --wrap "cd $KIT_DIR && ./05_plots.sh")
fi

echo
if [[ "$DRY" == "1" ]]; then
    echo "dry run: nothing submitted"
else
    echo "chain submitted. watch with:  squeue -u \$USER"
    echo "cancel the rest with:        scancel ${jobs[*]}"
fi
