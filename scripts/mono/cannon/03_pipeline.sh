#!/bin/bash
# Mono downstream: predict -> DIALS scale+merge -> phenix.refine -> rs.find_peaks
# -> merging_stats.csv, for one trained run. This is the mono analog of poly's
# pipeline.slurm; it diverges because mono scales/merges with DIALS and refines
# with phenix (process_single.py), where poly uses careless.
#
# Predict needs the GPU; DIALS/phenix run inline on the same node.
#
# SCORE_EPOCHS selects which checkpoints are scored, through the same
# `integrator.utils.checkpoints` the polychromatic driver uses:
#
#   last       the final checkpoint only
#   every:<n>  every n-th epoch, and always the last
#   all        every checkpoint
#   <int>      that one epoch
#
# The monochromatic chain is DIALS and phenix on CPU, so a trajectory is
# affordable here in a way it is not for careless; `every:5` is the usual
# choice. post_config.py then globs every `preds*.refl` that predict wrote,
# so the loop below picks up each epoch without further argument.
#
# MERGED=1 is for a model that merges internally (svae_merging,
# svae_difference_merging): predict writes its merged.mtz instead of a
# per-observation .refl, and each one is refined through the same .eff with no
# DIALS step, on its intensities AND its amplitudes (French-Wilson on for the
# first, off for the second). The two must agree; a gap between them is an
# export defect (docs/exporting.md). merging_stats.csv is DIALS's and is
# skipped. MERGED=0, the default, is the chain above unchanged.
#
#   RUN_DIR=/scratch/.../mono_hewl9b7c ./03_pipeline.sh
#   SCORE_EPOCHS=every:5 ./03_pipeline.sh /scratch/.../mono_hewl9b7c
#   MERGED=1 SCORE_EPOCHS=every:5 ./03_pipeline.sh /scratch/.../svae_difference
set -euo pipefail
cd "$(dirname "$0")"
source ./env.sh

RUN_DIR="${RUN_DIR:-${1:?Usage: RUN_DIR=<run> ./03_pipeline.sh  (or pass it as \$1)}}"
SCORE_EPOCHS="${SCORE_EPOCHS:-last}"
MERGED="${MERGED:-0}"

source "$MAMBA_SH"
micromamba activate "$ENV_TRAIN"

mapfile -t ckpts < <(python -m integrator.utils.checkpoints "$RUN_DIR" --scope "$SCORE_EPOCHS")
[[ ${#ckpts[@]} -gt 0 ]] || { echo "ERROR: no checkpoint matched SCORE_EPOCHS=$SCORE_EPOCHS in $RUN_DIR" >&2; exit 1; }

if [[ "$MERGED" == "1" ]]; then
    echo "===== merged MTZ ($SCORE_EPOCHS -> ${#ckpts[@]} checkpoint(s)) ====="
    for ckpt in "${ckpts[@]}"; do
        echo "--- $(basename "$ckpt") ---"
        python -m integrator.cli.pred -v --run-dir "$RUN_DIR" --ckpt "$ckpt" \
            --write-merged-mtz merged.mtz
    done
    for columns in intensity amplitude; do
        cfg="$RUN_DIR/dials_phenix_cfg_merged_${columns}.yaml"
        python "$INTEGRATOR_ROOT/scripts/mono/post_config.py" \
            --run-dir "$RUN_DIR" --process-cfg "$PROCESS_CFG" \
            --merged --columns "$columns" --out "$cfg"
        n=$(python -c 'import sys,yaml; print(len(yaml.safe_load(open(sys.argv[1]))["merged_mtz"]))' "$cfg")
        echo "===== phenix/peaks, $columns, over $n merged MTZ(s) ====="
        for ((i = 0; i < n; i++)); do
            python "$INTEGRATOR_ROOT/scripts/mono/process_single.py" \
                --config "$cfg" --index "$i" --merged
        done
    done
    echo "===== done: $RUN_DIR ====="
    exit 0
fi

echo "===== predict ($SCORE_EPOCHS -> ${#ckpts[@]} checkpoint(s)) ====="
for ckpt in "${ckpts[@]}"; do
    echo "--- $(basename "$ckpt") ---"
    integrator.predict -v --run-dir "$RUN_DIR" --ckpt "$ckpt" --write-refl
done

echo "===== post_config: write dials_phenix_cfg.yaml ====="
python "$INTEGRATOR_ROOT/scripts/mono/post_config.py" \
    --run-dir "$RUN_DIR" --process-cfg "$PROCESS_CFG"

cfg="$RUN_DIR/dials_phenix_cfg.yaml"
[[ -f "$cfg" ]] || { echo "ERROR: post_config did not write $cfg" >&2; exit 1; }
n=$(python -c 'import sys,yaml; print(len(yaml.safe_load(open(sys.argv[1]))["refl_files"]))' "$cfg")
echo "===== DIALS/phenix/peaks over $n refl file(s) ====="
for ((i = 0; i < n; i++)); do
    echo "--- process_single index $i ---"
    python "$INTEGRATOR_ROOT/scripts/mono/process_single.py" --config "$cfg" --index "$i"
done

echo "===== emit merging_stats.csv ====="
python "$INTEGRATOR_ROOT/scripts/mono/emit_merging_stats.py" --run-dir "$RUN_DIR"

echo "===== done: $RUN_DIR ====="
