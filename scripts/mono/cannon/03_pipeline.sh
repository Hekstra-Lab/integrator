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
#
# Two further options for MERGED=1, both off by default:
#
#   SKIP_PREDICT=1   reuse the merged.mtz files predict already wrote (no GPU)
#   ICE_RANGE="LO HI"  write each merged.mtz without the reflections in
#                    LO <= d <= HI (scripts/postprocess_merged.py --ice-range)
#                    to epoch_*/noice/merged.mtz and score those instead;
#                    phenix and the peaks land in epoch_*/noice/phenix_*.
#
#   MERGED=1 SKIP_PREDICT=1 ICE_RANGE="1.34 1.42" ./03_pipeline.sh /scratch/.../svaemerge
#
# SKIP_PREDICT=1 with MERGED=0 scores the preds*.refl files already under the
# run's predictions_dir and needs no checkpoint: a reference run holding DIALS's
# own integrated.refl (scripts/mono/subset_frames.py writes one) goes through
# the identical scale -> merge -> phenix -> peaks chain.
#
#   SKIP_PREDICT=1 PROCESS_CFG=<subset>/processing_config.yaml ./03_pipeline.sh <subset>/dials_ref/run
#
# RB_EXPORT=1 (MERGED=0) writes the Rao-Blackwellized profile fit i_rb/var_rb as
# the .refl intensity and variance in place of qi_mean/qi_var (predict
# --rb-export). Predictions go to <predictions_dir>/rb/epoch_*, so the
# posterior-mean outputs are left as they are, and only the .refl files under
# rb/ are scored, through dials_phenix_cfg_rb.yaml; DIALS, phenix and the peaks
# land in rb/epoch_*/dials. merging_stats.csv is not emitted for them.
#
#   RB_EXPORT=1 SCORE_EPOCHS=49 PROCESS_CFG=... ./03_pipeline.sh /scratch/.../run
#
# PREDICT_ONLY=1 (MERGED=0) stops after predict. DIALS and phenix use no GPU,
# so run_all.sh --cpu-scoring runs this on the GPU and the scoring as a second,
# CPU-only job with SKIP_PREDICT=1, rather than holding the GPU through both.
set -euo pipefail
cd "$(dirname "$0")"
source ./env.sh

RUN_DIR="${RUN_DIR:-${1:?Usage: RUN_DIR=<run> ./03_pipeline.sh  (or pass it as \$1)}}"
SCORE_EPOCHS="${SCORE_EPOCHS:-last}"
MERGED="${MERGED:-0}"
SKIP_PREDICT="${SKIP_PREDICT:-0}"
ICE_RANGE="${ICE_RANGE:-}"
RB_EXPORT="${RB_EXPORT:-0}"
PREDICT_ONLY="${PREDICT_ONLY:-0}"

source "$INTEGRATOR_ROOT/scripts/env_check.sh"
require_env "${MAMBA_SH%/etc/profile.d/mamba.sh}" "$ENV_TRAIN"
source "$MAMBA_SH"
micromamba activate "$ENV_TRAIN"

ckpts=()
if [[ "$SKIP_PREDICT" != "1" || "$MERGED" == "1" ]]; then
    mapfile -t ckpts < <(python -m integrator.utils.checkpoints "$RUN_DIR" --scope "$SCORE_EPOCHS")
    [[ ${#ckpts[@]} -gt 0 ]] || { echo "ERROR: no checkpoint matched SCORE_EPOCHS=$SCORE_EPOCHS in $RUN_DIR" >&2; exit 1; }
fi

if [[ "$MERGED" == "1" ]]; then
    echo "===== merged MTZ ($SCORE_EPOCHS -> ${#ckpts[@]} checkpoint(s)) ====="
    if [[ "$SKIP_PREDICT" != "1" ]]; then
        for ckpt in "${ckpts[@]}"; do
            echo "--- $(basename "$ckpt") ---"
            python -m integrator.cli.pred -v --run-dir "$RUN_DIR" --ckpt "$ckpt" \
                --write-merged-mtz merged.mtz
        done
    fi
    if [[ -n "$ICE_RANGE" ]]; then
        read -r ice_lo ice_hi <<< "$ICE_RANGE"
        pred_dir=$(python -c 'import sys,yaml; print(yaml.safe_load(open(sys.argv[1]))["predictions_dir"])' "$RUN_DIR/run_paths.yaml")
        for mtz in "$pred_dir"/epoch_*/merged.mtz; do
            out="$(dirname "$mtz")/noice/merged.mtz"
            mkdir -p "$(dirname "$out")"
            python "$INTEGRATOR_ROOT/scripts/postprocess_merged.py" \
                --learned-mtz "$mtz" --ice-range "$ice_lo" "$ice_hi" --out "$out"
            for columns in intensity amplitude; do
                cfg="$(dirname "$out")/dials_phenix_cfg_merged_${columns}.yaml"
                python "$INTEGRATOR_ROOT/scripts/mono/post_config.py" \
                    --run-dir "$RUN_DIR" --process-cfg "$PROCESS_CFG" \
                    --merged --merged-mtz "$out" --columns "$columns" --out "$cfg"
                python "$INTEGRATOR_ROOT/scripts/mono/process_single.py" \
                    --config "$cfg" --index 0 --merged
            done
        done
        echo "===== done (ice range $ICE_RANGE removed): $RUN_DIR ====="
        exit 0
    fi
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

if [[ "$SKIP_PREDICT" == "1" ]]; then
    echo "===== predict skipped (SKIP_PREDICT=1): scoring the preds*.refl already present ====="
else
    echo "===== predict ($SCORE_EPOCHS -> ${#ckpts[@]} checkpoint(s)) ====="
    for ckpt in "${ckpts[@]}"; do
        echo "--- $(basename "$ckpt") ---"
        if [[ "$RB_EXPORT" == "1" ]]; then
            pred_dir=$(python -c 'import sys,yaml; print(yaml.safe_load(open(sys.argv[1]))["predictions_dir"])' "$RUN_DIR/run_paths.yaml")
            integrator.predict -v --run-dir "$RUN_DIR" --ckpt "$ckpt" --write-refl \
                --rb-export --out-dir "$pred_dir/rb"
        else
            integrator.predict -v --run-dir "$RUN_DIR" --ckpt "$ckpt" --write-refl
        fi
    done
fi

if [[ "$PREDICT_ONLY" == "1" ]]; then
    echo "===== done (PREDICT_ONLY=1): predictions written, scoring left to a CPU job ====="
    exit 0
fi

if [[ "$RB_EXPORT" == "1" ]]; then
    cfg="$RUN_DIR/dials_phenix_cfg_rb.yaml"
    echo "===== post_config: write $(basename "$cfg") ====="
    python "$INTEGRATOR_ROOT/scripts/mono/post_config.py" \
        --run-dir "$RUN_DIR" --process-cfg "$PROCESS_CFG" \
        --refl-glob "rb/**/preds*.refl" --out "$cfg"
else
    echo "===== post_config: write dials_phenix_cfg.yaml ====="
    python "$INTEGRATOR_ROOT/scripts/mono/post_config.py" \
        --run-dir "$RUN_DIR" --process-cfg "$PROCESS_CFG"
    cfg="$RUN_DIR/dials_phenix_cfg.yaml"
fi
[[ -f "$cfg" ]] || { echo "ERROR: post_config did not write $cfg" >&2; exit 1; }
n=$(python -c 'import sys,yaml; print(len(yaml.safe_load(open(sys.argv[1]))["refl_files"]))' "$cfg")
echo "===== DIALS/phenix/peaks over $n refl file(s) ====="
for ((i = 0; i < n; i++)); do
    echo "--- process_single index $i ---"
    python "$INTEGRATOR_ROOT/scripts/mono/process_single.py" --config "$cfg" --index "$i"
done

if [[ "$RB_EXPORT" != "1" ]]; then
    echo "===== emit merging_stats.csv ====="
    python "$INTEGRATOR_ROOT/scripts/mono/emit_merging_stats.py" --run-dir "$RUN_DIR"
fi

echo "===== done: $RUN_DIR ====="
