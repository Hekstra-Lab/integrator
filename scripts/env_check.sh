# require_env: end a SLURM job whose Python environment does not start, so a GPU allocation is not held idle.
#
# Sourced by the job scripts before they activate the environment:
#
#   source "$INTEGRATOR_ROOT/scripts/env_check.sh"
#   require_env "$MAMBA_ROOT" "$ENV_TRAIN"
#
# It runs `<mamba root>/envs/<env>/bin/python -c "import torch"` under
# `timeout`, and exits the job with status 75 if that does not finish within
# ENV_CHECK_TIMEOUT seconds (default 300). On 7-8 December 2026 lab_storage,
# which holds the environments, served single files but stalled the
# interpreter's site-packages scan; every GPU job sat at 0% utilisation from its
# first line until its wall time (17 GPU-hours, reported by FASRC). The check
# bounds that to ENV_CHECK_TIMEOUT per job.
#
# It does nothing outside a SLURM job, and ENV_CHECK_TIMEOUT=0 turns it off.

require_env() {  # require_env <mamba root> <env name>
    [[ -n "${SLURM_JOB_ID:-}" ]] || return 0
    local t="${ENV_CHECK_TIMEOUT:-300}"
    [[ "$t" == "0" ]] && return 0
    local py="$1/envs/$2/bin/python" s=$SECONDS
    if timeout "$t" "$py" -c "import torch"; then
        echo "===== env check: $py imports torch in $((SECONDS - s)) s (node $(hostname -s))"
    else
        echo "ERROR: $py did not import torch within $t s on $(hostname -s);" \
             "the environment's storage is slow or stalled. Exiting so the allocation is released." >&2
        exit 75
    fi
}
