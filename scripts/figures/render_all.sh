#!/bin/bash
# Re-render every reported figure from docs/figures/data/, then rebuild the
# gallery. This is the command to run after a change to figTeX, a colour
# scheme or the mydesign LaTeX styles: it is the only way to see what such a
# change did to the whole set rather than to one figure.
#
#   bash scripts/figures/render_all.sh                 # all of it
#   bash scripts/figures/render_all.sh merging peaks    # two targets
#   OUT=/tmp/try bash scripts/figures/render_all.sh     # somewhere else
#   TEMPLATE=slides bash scripts/figures/render_all.sh  # the PDZ2 set, sized
#                                                        # for one template
#
# With TEMPLATE set, the default targets are the PDZ2 set (ccsym pdz2 refine
# basis basiscmp cost), every one is drawn with `--template "$TEMPLATE"` into
# OUT_DIR (default docs/figures/templates/$TEMPLATE), the basis figures are
# limited to the PDZ2 arms, and the gallery is not rebuilt: the template
# copies are the same figures at other sizes. Without TEMPLATE nothing here
# differs from before it existed.
#
# Rendering is local by necessity: the documents are set in Minion Pro with
# mtpro2 maths through LuaLaTeX and those fonts are on this laptop only. The
# tables these read are small and already here, so a full run costs minutes
# and no cluster time -- `pull_figdata.sh` is what goes to Cannon.
set -u
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$HERE"
DATA=${DATA:-$HERE/docs/figures/data}
OUT=${OUT:-$HERE/docs/figures/m9}
CFG=${CFG:-$DATA/cfg_9b7c.yaml}
FIGTEX=${FIGTEX:-/Users/luis/master/software/figtex}
PY=(uv run --with-editable "$FIGTEX" python)

PDZ2_OUT=${PDZ2_OUT:-$HERE/docs/figures/pdz2}
TEMPLATE=${TEMPLATE:-}
# per-template arguments; empty, and expanded to nothing, without TEMPLATE.
# Written `${A[@]+"${A[@]}"}` below because bash 3.2, which is /bin/bash on
# this laptop, calls an empty array unbound under `set -u`
TPL=()      # --template, for every step
TOUT=()     # --out-dir, for the steps that otherwise choose their own
BASIS=()    # the PDZ2 arms only
SPLIT=()    # basis_convergence one row per quantity: the grid is too tall
            # for a slide frame
if [ -n "$TEMPLATE" ]; then
  OUT_DIR=${OUT_DIR:-$HERE/docs/figures/templates/$TEMPLATE}
  PDZ2_OUT=$OUT_DIR
  TPL=(--template "$TEMPLATE")
  TOUT=(--out-dir "$OUT_DIR")
  BASIS=(--dataset pdz2_1116)
  [ "$TEMPLATE" = slides ] && SPLIT=(--split)
  mkdir -p "$OUT_DIR"
else
  mkdir -p "$OUT" "$OUT/peaks" "$OUT/scatter" "$PDZ2_OUT"
fi

want=("$@")
if [ ${#want[@]} -eq 0 ]; then
  if [ -n "$TEMPLATE" ]; then
    want=(ccsym pdz2 refine basis basiscmp cost)
  else
    want=(shoebox loss wilson basis basiscmp cost scatter merging peaks spectrum careless ccsym pdz2 refine shape patch arms simsampling simimage simtruth simshoebox simtruthpc simprofile simcmp simsbc simprior simcrps simprofcmp hewl1118profiles simmosaic simtruth025 simtruth025b simtruth005 simtruth010 simtruth010b simtruth050 simtruth050b simbias simefficiency simkmixtrain simasym simmosaiccc simwindow simwindow050 simpresent simcomet simgeneration simrefine simpose simsvaemerge simstreakpose)
  fi
fi
has() { printf '%s\n' "${want[@]}" | grep -qx "$1"; }

failed=()
step() {  # step <name> <command...>
  local name=$1; shift
  echo "===== $name ====="
  if ! "$@"; then
    echo "!!!!! $name failed" >&2
    failed+=("$name")
  fi
}

# input shoeboxes against the predicted profiles
has shoebox && step shoebox "${PY[@]}" plot_profile_grid.py \
  --data "$DATA/shoebox_profiles.npz" --out "$OUT/shoebox_profiles.png"

# the ELBO and its parts, train against validation
has loss && step loss "${PY[@]}" plot_loss.py \
  --plot-cfg "$CFG" --out-dir "$OUT"

# model against the reference integrator, per reflection
has scatter && step scatter "${PY[@]}" plot_compare.py \
  --data "$DATA" --out-dir "$OUT/scatter" --dataset hewl_9b7c

# merging statistics by resolution shell, one line per checkpoint
has merging && step merging "${PY[@]}" plot_merging.py \
  --plot-cfg "$CFG" --out-dir "$OUT"

# refinement R-factors and anomalous peak heights over training
has peaks && step peaks "${PY[@]}" plot_peaks.py \
  --plot-cfg "$CFG" --out-dir "$OUT/peaks"

# polychromatic: the learned spectrum
has spectrum && step spectrum "${PY[@]}" scripts/visualize_spectrum.py \
  --data "$DATA/spectrum.csv" --out "$OUT/spectrum.png"

# polychromatic: whatever careless.stats reported, by shell. The table is
# written by `scripts/poly/run_pipeline.py --steps stats` on the cluster and
# is absent until a polychromatic run has been scored, so this target is
# skipped rather than failed when it is not there.
if has careless; then
  if [ -s "$DATA/careless_stats.csv" ]; then
    step careless "${PY[@]}" scripts/figures/fig_careless_stats.py \
      --data "$DATA/careless_stats.csv" --out-dir "$OUT"
  else
    echo "===== careless ====="
    echo "careless: no $DATA/careless_stats.csv yet (poly stats step)"
  fi
fi

# the Wilson prior's learned scale and B-factor over training
if has wilson; then
  if [ -s "$DATA/wilson_params.csv" ]; then
    step wilson "${PY[@]}" scripts/figures/fig_wilson_params.py \
      --data "$DATA/wilson_params.csv" --out-dir "$OUT"
  else
    echo "===== wilson ====="
    echo "wilson: no $DATA/wilson_params.csv yet (pull_figdata.sh mono)"
  fi
fi

# every component of the learned profile basis, and how it settled. The
# figure routes each arm to its own dataset's directory, so no --out-dir
if has basis; then
  if [ -d "$DATA/basis" ]; then
    step basis "${PY[@]}" scripts/figures/fig_profile_basis.py \
      --data "$DATA/basis" ${TPL[@]+"${TPL[@]}"} ${TOUT[@]+"${TOUT[@]}"} \
      ${BASIS[@]+"${BASIS[@]}"}
  else
    echo "===== basis ====="
    echo "basis: no $DATA/basis yet (pull_figdata.sh basis)"
  fi
fi

# PDZ2: CCsym by shell, one panel per pump delay
if has ccsym; then
  if [ -s "$DATA/pdz2_ccsym.csv" ]; then
    step ccsym "${PY[@]}" scripts/figures/fig_ccsym.py \
      --data "$DATA/pdz2_ccsym.csv" --out-dir "$PDZ2_OUT" \
      ${TPL[@]+"${TPL[@]}"}
  else
    echo "===== ccsym ====="
    echo "ccsym: no $DATA/pdz2_ccsym.csv yet (pull_figdata.sh pdz2)"
  fi
fi

# PDZ2: what careless reports per shell, drawn by the same script as 1118
if has pdz2; then
  if [ -s "$DATA/careless_stats_pdz2.csv" ]; then
    step pdz2 "${PY[@]}" scripts/figures/fig_careless_stats.py \
      --data "$DATA/careless_stats_pdz2.csv" --out-dir "$PDZ2_OUT" \
      ${TPL[@]+"${TPL[@]}"}
  else
    echo "===== pdz2 ====="
    echo "pdz2: no $DATA/careless_stats_pdz2.csv yet (pull_figdata.sh pdz2)"
  fi
fi

# svae against hierarchical: the matched pairs, and what the families cost
if has basiscmp; then
  if [ -d "$DATA/basis_cmp" ]; then
    step basiscmp "${PY[@]}" scripts/figures/fig_basis_convergence.py \
      ${TPL[@]+"${TPL[@]}"} ${TOUT[@]+"${TOUT[@]}"} ${SPLIT[@]+"${SPLIT[@]}"}
  else
    echo "===== basiscmp ====="
    echo "basiscmp: no $DATA/basis_cmp yet (pull_figdata.sh basis)"
  fi
fi

if has cost; then
  if ls "$DATA"/cmp_*.csv >/dev/null 2>&1; then
    step cost "${PY[@]}" scripts/figures/fig_model_cost.py \
      ${TPL[@]+"${TPL[@]}"} ${TOUT[@]+"${TOUT[@]}"}
  else
    echo "===== cost ====="
    echo "cost: no $DATA/cmp_*.csv yet (pull_figdata.sh models)"
  fi
fi

# PDZ2 refinement against the deposited model, per arm
if has refine; then
  if [ -s "$DATA/pdz2_refinement.csv" ]; then
    step refine "${PY[@]}" scripts/figures/fig_pdz2_refinement.py \
      --out-dir "$PDZ2_OUT" ${TPL[@]+"${TPL[@]}"}
  else
    echo "===== refine ====="
    echo "refine: no $DATA/pdz2_refinement.csv yet (pull_figdata.sh pdz2)"
  fi
fi

# kept from the geometry investigation
has shape && step shape "${PY[@]}" scripts/figures/fig_profile_shape.py
has patch && step patch "${PY[@]}" scripts/figures/fig_detector_patch.py

# datsimx sampling check (docs/sim_truth.md)
has simsampling && [ -f "$DATA/sim_sampling_patches.npz" ] && step simsampling "${PY[@]}" scripts/figures/fig_sim_sampling.py
has simimage && [ -f "$DATA/sim_image_view.npz" ] && step simimage "${PY[@]}" scripts/figures/fig_sim_image.py
# one datsimx shot at the four mosaic spreads, noiseless and photon counting, crops of 200 to 2400 px, one file per panel
for c in 200px 400px 800px 1600px 2400px 3200px_beam 4000px_beam; do
  has simimage && [ -f "$DATA/sim_patch_mosaic_${c}.npz" ] && step simimage "${PY[@]}" scripts/figures/fig_sim_image.py \
    --src "$DATA/sim_patch_mosaic_${c}.npz" --out sim_patch_mosaic_${c} --shared-noiseless --individual --grid pc --grid truth
done
# how the data are generated: background, noiseless Bragg and photon counts of mos010 shot_1_00009, under sim/generation/
for c in 400px 800px 1600px 4000px_beam; do f="$DATA/sim_generation_mos010_${c}.npz"
  has simgeneration && [ -f "$f" ] && step simgeneration "${PY[@]}" scripts/figures/fig_sim_image.py --src "$f" --generation "mos010_${c%_beam}" \
    $([ "$c" = 4000px_beam ] && echo --native-scale 1); done
has simgeneration && [ -f "$DATA/sim_generation_mos010_400px.npz" ] && step simgeneration "${PY[@]}" scripts/figures/fig_sim_image.py \
  --src "$DATA/sim_generation_mos010_400px.npz" --generation mos010_whole --whole
has simtruth && [ -f "$DATA/sim_truth_joined_mos010.csv" ] && step simtruth "${PY[@]}" scripts/figures/fig_sim_truth_scatter.py
has simshoebox && [ -f "$DATA/shoebox_examples.npz" ] && step simshoebox "${PY[@]}" scripts/figures/fig_sim_shoeboxes.py
# the same reflections under mosaic spread 0.10 and 0.25 (mos010, mos025)
has simmosaic && [ -f "$DATA/shoebox_examples_mosaic.npz" ] && step simmosaic "${PY[@]}" scripts/figures/fig_sim_shoeboxes.py \
  --src "$DATA/shoebox_examples_mosaic.npz" --out sim_shoeboxes_mosaic
# mos010 photon-counting: laue.integrate and the svae arms, both estimators, against truth
SIMPC="$DATA/sim_truth_joined_mos010_pc.csv.gz"
has simtruthpc && [ -f "$SIMPC" ] && step simtruthpc "${PY[@]}" scripts/figures/fig_sim_truth_scatter.py --src "$SIMPC" --psf-fraction 0
has simtruthpc && [ -f "$DATA/sim_truth_scores_mos010_pc.csv" ] && step simtruthpc "${PY[@]}" scripts/figures/fig_sim_truth_scores.py
has simtruthpc && [ -f "$DATA/sim_truth_scores_by_d_mos010_pc.csv" ] && step simtruthpc "${PY[@]}" scripts/figures/fig_sim_truth_scores.py --by-d "$DATA/sim_truth_scores_by_d_mos010_pc.csv"
# one mosaic row against truth, as simtruthpc / simcrps / simcmp do for mos010:
# sim_truth_set TARGET FILE_TAG DATASET -- reads sim_truth_{joined,scores,scores_by_d}_<FILE_TAG>_pc and sim_crps_<FILE_TAG>_pc
# (mos005, mos025, mos050: laue-dials n_macrocycles=0; the _41 tags are the same reflections on 41x41 shoeboxes)
sim_truth_set() {
  local target=$1 tag=$2 ds=$3 j="$DATA/sim_truth_joined_$2_pc.csv.gz"
  has "$target" && [ -f "$j" ] || return 0
  step "$target" "${PY[@]}" scripts/figures/fig_sim_truth_scatter.py --src "$j" --psf-fraction 0 --tag "$tag"
  step "$target" "${PY[@]}" scripts/figures/fig_sim_truth_scores.py --src "$DATA/sim_truth_scores_${tag}_pc.csv" --tag "$tag"
  step "$target" "${PY[@]}" scripts/figures/fig_sim_truth_scores.py --src "$DATA/sim_truth_scores_${tag}_pc.csv" \
    --by-d "$DATA/sim_truth_scores_by_d_${tag}_pc.csv" --tag "$tag"
  step "$target" "${PY[@]}" scripts/figures/fig_sim_crps.py --src "$DATA/sim_crps_${tag}_pc.csv" --base b1_rb
  for est in rb posterior; do
    step "$target" "${PY[@]}" scripts/figures/fig_intensity_scatter.py --data "$j" --id shot,h,k,l --value i_hat --in-domain \
      --dataset "$ds" --methods laue_integrate,svae_bg_$est,t0_$est,p2_$est,b1_$est,geom_both_$est \
      --out-dir docs/figures/sim/cmp --prefix "${ds}_$est"
  done
}
sim_truth_set simtruth025 mos025 mos025_pc_m0_default
sim_truth_set simtruth025b mos025_41 mos025_pc_m0_default41
sim_truth_set simtruth005 mos005 mos005_pc_m0_default
sim_truth_set simtruth010 mos010_default mos010_pc_default
sim_truth_set simtruth010b mos010_default_41 mos010_pc_default41
sim_truth_set simtruth050 mos050 mos050_pc_m0_default
sim_truth_set simtruth050b mos050_41 mos050_pc_m0_default41
# the median and sd of the relative deviation from truth per bin of truth intensity, one column per mosaic spread
# (25x25 shoeboxes), and the same for 25x25 against 41x41 at 0.25 and 0.50
if has simbias; then
  MT=() ; for t in mos005:0.05 mos010_default:0.10 mos025:0.25 mos050:0.50; do f="$DATA/sim_truth_scores_${t%%:*}_pc.csv"; [ -f "$f" ] && MT+=("mosaic ${t#*:}°=$f"); done
  BM=laue_integrate,svae_bg_rb,t0_rb,p2_rb,b1_rb,geom_both_rb
  [ ${#MT[@]} -gt 0 ] && step simbias "${PY[@]}" scripts/figures/fig_sim_truth_scores.py --mosaic "${MT[@]}" --methods $BM --out sim_truth_bias_mosaic
  [ ${#MT[@]} -gt 0 ] && step simbias "${PY[@]}" scripts/figures/fig_sim_truth_scores.py --mosaic "${MT[@]}" \
    --methods laue_integrate,svae_bg_posterior,t0_posterior,p2_posterior,b1_posterior,geom_both_posterior --out sim_truth_bias_mosaic_posterior
  # the same with the interquartile range / 1.349 in place of the sd, from the joined tables: a few reflections every
  # method misses (shot 13 (0 0 22), integrated with (0 0 24) in its window) set the sd of whichever bin they land in
  MJ=(); for t in mos005:0.05 mos010_default:0.10 mos025:0.25 mos050:0.50; do f="$DATA/sim_truth_joined_${t%%:*}_pc.csv.gz"; [ -f "$f" ] && MJ+=("mosaic ${t#*:}°=$f"); done
  [ ${#MJ[@]} -gt 0 ] && step simbias "${PY[@]}" scripts/figures/fig_sim_truth_scores.py --mosaic "${MJ[@]}" --spread iqr --methods $BM --out sim_truth_bias_mosaic_iqr
  WT=(); for t in mos010_default:0.10 mos025:0.25 mos050:0.50; do for w in "":25x25 _41:41x41; do f="$DATA/sim_truth_scores_${t%%:*}${w%%:*}_pc.csv"; [ -f "$f" ] && WT+=("${t#*:}°, ${w#*:}=$f"); done; done
  [ ${#WT[@]} -gt 0 ] && step simbias "${PY[@]}" scripts/figures/fig_sim_truth_scores.py --mosaic "${WT[@]}" --methods $BM --out sim_truth_bias_window
fi
# each method's profile against the truth profile through one fit with the true background: cos^2(p, p_true)
# (efficiency at matched expectation) and kappa, one column per mosaic spread, 41x41 dashed
if has simkmixtrain; then
  for ds in mos025_pc_m0_default; do
    [ -f "$DATA/kmix_training_$ds.npz" ] && step simkmixtrain "${PY[@]}" scripts/figures/fig_sim_kmix_training.py --dataset $ds
    [ -f "$DATA/kmix_training_$ds.npz" ] && step simkmixtrain "${PY[@]}" scripts/figures/fig_sim_kmix_construction.py --dataset $ds
  done
fi
if has simasym && [ -f "$DATA/profile_compare_mos025_pc_m0_default.npz" ]; then
  step simasym "${PY[@]}" scripts/figures/fig_sim_profile_asymmetry.py
  AS=(); for t in mos005_pc_m0_default41:0.05 mos010_pc_default41:0.10 mos025_pc_m0_default41:0.25 mos050_pc_m0_default41:0.50; do
    f="$DATA/profile_sample_full_${t%%:*}.npz"; [ -f "$f" ] && AS+=(--set "mosaic ${t#*:}°=$f"); done
  [ ${#AS[@]} -gt 0 ] && step simasym "${PY[@]}" scripts/figures/fig_sim_profile_asymmetry.py "${AS[@]}" --out sim_profile_asymmetry_41
fi
if has simefficiency; then
  ES=(); for t in mos005_pc_m0_default:0.05 mos010_pc_default:0.10 mos025_pc_m0_default:0.25 mos050_pc_m0_default:0.50; do
    ds=${t%%:*}; [ -f "$DATA/profile_fit_vs_truth_$ds.csv" ] || continue
    s="mosaic ${t#*:}°=$ds"; [ -f "$DATA/profile_fit_vs_truth_${ds}41.csv" ] && s="$s:${ds}41"; ES+=(--set "$s"); done
  [ ${#ES[@]} -gt 0 ] && step simefficiency "${PY[@]}" scripts/figures/fig_sim_profile_efficiency.py "${ES[@]}" --out sim_profile_efficiency_mosaic
fi
# careless.stats (every tool) and phenix's per-shell R-work / R-free, mos010 against mos025, careless seed 1:
# per model with a line per mosaic spread (--facet method) and per mosaic spread with a line per model (--facet dataset)
if has simmosaiccc && [ -f "$DATA/sim_downstream_mos025/downstream_careless_stats.csv" ]; then
  for f in dataset method overlay; do
    step simmosaiccc "${PY[@]}" scripts/figures/fig_careless_stats.py --data "$DATA/sim_downstream/downstream_careless_stats.csv" \
      --extra-data "$DATA/sim_downstream_mos025/downstream_careless_stats.csv" \
      --refine-shells "$DATA/sim_downstream/downstream_refine_shells.csv" "$DATA/sim_downstream_mos025/downstream_refine_shells.csv" \
      --seed 1 --facet $f --tool cchalf,ccanom,ccpred,rsplit,isigi,completeness,phenix --correlation pearson \
      --method laue_integrate,svae_bg_rb,t0_rb,p2_rb,b1_rb \
      --dataset-label "mos010_pc_default=mosaic 0.10°" --dataset-label "mos025_pc_m0_default=mosaic 0.25°" \
      --out-dir docs/figures/sim/mosaic --prefix sim_mosaic
  done
fi
# mos025 on 25x25 against 41x41 shoeboxes: photons recovered, relative deviation and CRPS per method
has simwindow && [ -f "$DATA/profile_fit_vs_truth_mos025_pc_m0_default41.csv" ] && step simwindow "${PY[@]}" scripts/figures/fig_sim_window_compare.py \
  --window "25x25=mos025_pc_m0_default:sim_truth_scores_mos025_pc.csv:sim_crps_mos025_pc.csv" \
  --window "41x41=mos025_pc_m0_default41:sim_truth_scores_mos025_41_pc.csv:sim_crps_mos025_41_pc.csv" --out sim_window_mos025
if has simwindow && [ -f "$DATA/sim_truth_joined_mos025_41_pc.csv.gz" ]; then
  for est in rb posterior; do
    step simwindow "${PY[@]}" scripts/figures/fig_sim_truth_scatter.py --src "$DATA/sim_truth_joined_mos025_pc.csv.gz" \
      --compare "$DATA/sim_truth_joined_mos025_41_pc.csv.gz" --labels "25x25,41x41" --psf-fraction 0 \
      --methods laue_integrate,svae_bg_$est,t0_$est,p2_$est,b1_$est,geom_both_$est --tag mos025_window_$est
  done
fi
# careless.stats and phenix R-work / R-free of mos025 on 25x25 against 41x41 shoeboxes, careless seed 1, three layouts
if has simwindow && [ -f "$DATA/sim_downstream_mos025_41/downstream_careless_stats.csv" ]; then
  for f in method dataset overlay; do
    step simwindow "${PY[@]}" scripts/figures/fig_careless_stats.py --data "$DATA/sim_downstream_mos025/downstream_careless_stats.csv" \
      --extra-data "$DATA/sim_downstream_mos025_41/downstream_careless_stats.csv" \
      --refine-shells "$DATA/sim_downstream_mos025/downstream_refine_shells.csv" "$DATA/sim_downstream_mos025_41/downstream_refine_shells.csv" \
      --seed 1 --facet $f --tool cchalf,ccanom,ccpred,rsplit,isigi,completeness,phenix --correlation pearson \
      --method laue_integrate,svae_bg_rb,t0_rb,p2_rb,b1_rb,geom_both_rb \
      --dataset-label "mos025_pc_m0_default=25x25" --dataset-label "mos025_pc_m0_default41=41x41" \
      --out-dir docs/figures/sim/window --prefix sim_window
  done
fi
# careless.stats and phenix R-work / R-free across every mosaic row on the averaged-checkpoint protocol, careless seed 1
# DIR:DATASET=LABEL, DIR the sim_downstream_<DIR> directory (mos010 keeps its default-macrocycle laue-dials run)
MOSROWS=(mos005:mos005_pc_m0_default="mosaic 0.05°" mos010_default:mos010_pc_default="mosaic 0.10°" mos025:mos025_pc_m0_default="mosaic 0.25°" mos050:mos050_pc_m0_default="mosaic 0.50°")
if has simmosaiccc && [ -f "$DATA/sim_downstream_mos005/downstream_careless_stats.csv" ]; then
  CS=(); RS=(); LB=()
  for r in "${MOSROWS[@]}"; do k=${r%%:*}; r=${r#*:}; [ -f "$DATA/sim_downstream_$k/downstream_careless_stats.csv" ] || continue
    CS+=("$DATA/sim_downstream_$k/downstream_careless_stats.csv"); RS+=("$DATA/sim_downstream_$k/downstream_refine_shells.csv"); LB+=(--dataset-label "$r"); done
  # --facet overlay takes exactly two datasets; with three, --facet method draws a line per mosaic spread
  for f in dataset method; do
    step simmosaiccc "${PY[@]}" scripts/figures/fig_careless_stats.py --data "${CS[0]}" --extra-data "${CS[@]:1}" \
      --refine-shells "${RS[@]}" --seed 1 --facet $f --tool cchalf,ccanom,ccpred,rsplit,isigi,completeness,phenix --correlation pearson \
      --method laue_integrate,svae_bg_rb,t0_rb,p2_rb,b1_rb,geom_both_rb "${LB[@]}" \
      --out-dir docs/figures/sim/mosaic --prefix sim_mosaic_all
  done
fi
# presentation set: laue-dials, learned profile (svae_bg) and geometry profile (t0) only, under sim/presentation/
if has simpresent; then
  PRES=docs/figures/sim/presentation
  for t in mos005 mos010_default mos025 mos050; do f="$DATA/sim_truth_joined_${t}_pc.csv.gz"; [ -f "$f" ] && step simpresent "${PY[@]}" scripts/figures/fig_sim_truth_scatter.py \
    --src "$f" --psf-fraction 0 --methods laue_integrate,svae_bg_rb,t0_rb --presentation --out-dir $PRES --tag presentation; done
  step simpresent "${PY[@]}" scripts/figures/fig_sim_mosaic_refinement.py --presentation --out-dir $PRES --out refinement_rfree
  CS=(); RS=(); LB=()
  for r in "${MOSROWS[@]}"; do k=${r%%:*}; r=${r#*:}; [ -f "$DATA/sim_downstream_$k/downstream_careless_stats.csv" ] || continue
    CS+=("$DATA/sim_downstream_$k/downstream_careless_stats.csv"); RS+=("$DATA/sim_downstream_$k/downstream_refine_shells.csv"); LB+=(--dataset-label "$r"); done
  [ ${#CS[@]} -gt 0 ] && step simpresent "${PY[@]}" scripts/figures/fig_careless_stats.py --data "${CS[0]}" --extra-data "${CS[@]:1}" \
    --refine-shells "${RS[@]}" --seed 1 --facet dataset --tool cchalf,ccanom,ccpred,rsplit,isigi,completeness,phenix --correlation pearson \
    --method laue_integrate,svae_bg_rb,t0_rb "${LB[@]}" --presentation --out-dir $PRES --prefix careless
  [ -f "$DATA/sim_spectrum_mos010/spectrum_vs_truth.csv" ] && step simpresent "${PY[@]}" scripts/figures/fig_sim_learned_spectrum.py \
    --src "$DATA/sim_spectrum_mos010" --presentation --out-dir $PRES
fi
# streak_kmix_comet_profile on mos025 41x41 beside T0 and laue-dials (same reflections), under sim/comet/ and sim/
C="$DATA/comet41"
if has simpose && [ -f "$DATA/pose_mos010/downstream_refine.csv" ]; then
  # streak_kmix_pose_profile on mos005 and mos010 against T0 (pose_<row>/ from figdata_pose, downstream_pose, scores_*_pose)
  PO=docs/figures/sim/pose
  step simpose "${PY[@]}" scripts/figures/fig_pose_profile_schematic.py
  for spec in "mos005 mos005_pc_m0_default mos005" "mos010 mos010_pc_default mos010_default"; do set -- $spec
    E="$DATA/pose_$1/profile_truth_examples_$2_pose.npz"
    step simpose "${PY[@]}" scripts/figures/fig_profile_truth_examples.py --data "$DATA/profile_truth_examples_$2.npz" --extra "$E" \
      --minimal --minimal-arms "laue_integrate=laue-dials,t0=geometry profile,pose=pose profile" --tag pose
    step simpose "${PY[@]}" scripts/figures/fig_profile_truth_examples.py --data "$DATA/profile_truth_examples_$2.npz" --extra "$E" \
      --minimal --minimal-arms "laue_integrate=laue-dials,svae_bg=learned profile,t0=geometry profile,pose=pose profile" --tag pose_all
    step simpose "${PY[@]}" scripts/figures/fig_profile_truth_examples.py --data "$DATA/profile_truth_examples_$2.npz" --extra "$E" \
      --minimal --minimal-arms "laue_integrate=laue-dials,t0=geometry profile,pose=pose profile" --minimal-diff "t0,pose,pose − geometry" --tag pose_diff
    step simpose "${PY[@]}" scripts/figures/fig_sim_truth_scatter.py --src "$DATA/sim_truth_joined_$3_pc.csv.gz" --extra-src "$DATA/pose_$1/sim_truth_joined_pose.csv.gz" \
      --psf-fraction 0 --methods laue_integrate,t0_rb,pose_rb --presentation --out-dir $PO --tag pose
  done
  ADD=(--add "$DATA/pose_mos005/profile_fit_vs_truth_mos005_pc_m0_default_pose.csv" --add "$DATA/pose_mos010/profile_fit_vs_truth_mos010_pc_default_pose.csv")
  step simpose "${PY[@]}" scripts/figures/fig_sim_profile_efficiency.py --set "mosaic 0.05°=mos005_pc_m0_default" --set "mosaic 0.10°=mos010_pc_default" \
    "${ADD[@]}" --methods laue_integrate,t0,b1,pose --out pose/profile_efficiency_pose
  step simpose "${PY[@]}" scripts/figures/fig_sim_profile_efficiency.py --set "mosaic 0.05°=mos005_pc_m0_default" --set "mosaic 0.10°=mos010_pc_default" \
    "${ADD[@]}" --methods t0,b1,pose --diff-from t0 --out pose/profile_efficiency_pose_minus_t0
  step simpose "${PY[@]}" scripts/figures/fig_sim_mosaic_refinement.py --methods laue_integrate,t0_rb,pose_rb \
    --add "$DATA/pose_mos005/downstream_refine.csv" --add "$DATA/pose_mos010/downstream_refine.csv" --mosaics 0.05,0.10 --presentation --out-dir $PO --out refinement_pose
fi

if has simstreakpose && [ -f "$DATA/streak_pose_mos010/profile_fit_vs_truth_mos010_pc_default_streak_pose.csv" ]; then
  # streak_pose_profile beside streak_kmix_pose_profile and T0 on mos005 and mos010 (streak_pose_<row>/ from pull_figdata.sh streak_pose)
  PO=docs/figures/sim/pose
  for spec in "mos005 mos005_pc_m0_default mos005" "mos010 mos010_pc_default mos010_default"; do set -- $spec
    E=("$DATA/pose_$1/profile_truth_examples_$2_pose.npz" "$DATA/streak_pose_$1/profile_truth_examples_$2_streak_pose.npz")
    step simstreakpose "${PY[@]}" scripts/figures/fig_profile_truth_examples.py --data "$DATA/profile_truth_examples_$2.npz" --extra "${E[@]}" \
      --minimal --minimal-arms "laue_integrate=laue-dials,t0=geometry profile,pose=pose profile,streak_pose=streak_pose profile" --tag streak_pose
    step simstreakpose "${PY[@]}" scripts/figures/fig_profile_truth_examples.py --data "$DATA/profile_truth_examples_$2.npz" --extra "${E[@]}" \
      --minimal --minimal-arms "laue_integrate=laue-dials,pose=pose profile,streak_pose=streak_pose profile" --minimal-diff "pose,streak_pose,streak_pose − pose" --tag streak_pose_diff
    step simstreakpose "${PY[@]}" scripts/figures/fig_sim_truth_scatter.py --src "$DATA/sim_truth_joined_$3_pc.csv.gz" \
      --extra-src "$DATA/pose_$1/sim_truth_joined_pose.csv.gz" "$DATA/streak_pose_$1/sim_truth_joined_streak_pose.csv.gz" \
      --psf-fraction 0 --methods laue_integrate,t0_rb,pose_rb,streak_pose_rb --presentation --out-dir $PO --tag streak_pose
  done
  ADD=(--add "$DATA/pose_mos005/profile_fit_vs_truth_mos005_pc_m0_default_pose.csv" --add "$DATA/pose_mos010/profile_fit_vs_truth_mos010_pc_default_pose.csv"
       --add "$DATA/streak_pose_mos005/profile_fit_vs_truth_mos005_pc_m0_default_streak_pose.csv" --add "$DATA/streak_pose_mos010/profile_fit_vs_truth_mos010_pc_default_streak_pose.csv")
  step simstreakpose "${PY[@]}" scripts/figures/fig_sim_profile_efficiency.py --set "mosaic 0.05°=mos005_pc_m0_default" --set "mosaic 0.10°=mos010_pc_default" \
    "${ADD[@]}" --methods laue_integrate,t0,pose,streak_pose --out pose/profile_efficiency_streak_pose
  step simstreakpose "${PY[@]}" scripts/figures/fig_sim_profile_efficiency.py --set "mosaic 0.05°=mos005_pc_m0_default" --set "mosaic 0.10°=mos010_pc_default" \
    "${ADD[@]}" --methods t0,pose,streak_pose --diff-from pose --out pose/profile_efficiency_streak_pose_minus_pose
fi
if has simcomet && [ -f "$C/profile_truth_examples_mos025_pc_m0_default41_comet.npz" ]; then
  T="$DATA/profile_truth_examples_mos025_pc_m0_default41.npz"
  step simcomet "${PY[@]}" scripts/figures/fig_profile_truth_examples.py --data "$T" --extra "$C/profile_truth_examples_mos025_pc_m0_default41_comet.npz" \
    --minimal --minimal-arms "laue_integrate=laue-dials,svae_bg=learned profile,t0=geometry profile,comet=comet profile" --tag comet
  step simcomet "${PY[@]}" scripts/figures/fig_profile_truth_examples.py --data "$T" --extra "$C/profile_truth_examples_mos025_pc_m0_default41_comet.npz" \
    --minimal --minimal-arms "laue_integrate=laue-dials,t0=geometry profile,comet=comet profile" --minimal-diff "t0,comet,comet − geometry" --tag comet_diff
  step simcomet "${PY[@]}" scripts/figures/fig_sim_profile_efficiency.py --set "mosaic 0.25°, 41×41=mos025_pc_m0_default41" \
    --add "$C/profile_fit_vs_truth_mos025_pc_m0_default41_comet.csv" --methods laue_integrate,svae_bg,t0,b1,comet --out comet/profile_efficiency_mos025_41_comet
  step simcomet "${PY[@]}" scripts/figures/fig_sim_truth_scatter.py --src "$DATA/sim_truth_joined_mos025_41_pc.csv.gz" --extra-src "$C/sim_truth_joined_comet.csv.gz" \
    --psf-fraction 0 --methods laue_integrate,t0_rb,comet_rb --presentation --out-dir docs/figures/sim/comet --tag comet
fi
# mos050 on 25x25 against 41x41 shoeboxes, as simwindow does for mos025
has simwindow050 && [ -f "$DATA/profile_fit_vs_truth_mos050_pc_m0_default41.csv" ] && step simwindow050 "${PY[@]}" scripts/figures/fig_sim_window_compare.py \
  --window "25x25=mos050_pc_m0_default:sim_truth_scores_mos050_pc.csv:sim_crps_mos050_pc.csv" \
  --window "41x41=mos050_pc_m0_default41:sim_truth_scores_mos050_41_pc.csv:sim_crps_mos050_41_pc.csv" --out sim_window_mos050
if has simwindow050 && [ -f "$DATA/sim_truth_joined_mos050_41_pc.csv.gz" ]; then
  for est in rb posterior; do
    step simwindow050 "${PY[@]}" scripts/figures/fig_sim_truth_scatter.py --src "$DATA/sim_truth_joined_mos050_pc.csv.gz" \
      --compare "$DATA/sim_truth_joined_mos050_41_pc.csv.gz" --labels "25x25,41x41" --psf-fraction 0 \
      --methods laue_integrate,svae_bg_$est,t0_$est,p2_$est,b1_$est,geom_both_$est --tag mos050_window_$est
  done
fi
if has simwindow050 && [ -f "$DATA/sim_downstream_mos050_41/downstream_careless_stats.csv" ]; then
  for f in method dataset overlay; do
    step simwindow050 "${PY[@]}" scripts/figures/fig_careless_stats.py --data "$DATA/sim_downstream_mos050/downstream_careless_stats.csv" \
      --extra-data "$DATA/sim_downstream_mos050_41/downstream_careless_stats.csv" \
      --refine-shells "$DATA/sim_downstream_mos050/downstream_refine_shells.csv" "$DATA/sim_downstream_mos050_41/downstream_refine_shells.csv" \
      --seed 1 --facet $f --tool cchalf,ccanom,ccpred,rsplit,isigi,completeness,phenix --correlation pearson \
      --method svae_bg_rb,t0_rb,p2_rb,b1_rb,geom_both_rb \
      --dataset-label "mos050_pc_m0_default=25x25" --dataset-label "mos050_pc_m0_default41=41x41" \
      --out-dir docs/figures/sim/window --prefix sim_window_mos050
  done
fi
has simprofile && ls "$DATA"/profile_truth_examples_*.npz >/dev/null 2>&1 && step simprofile "${PY[@]}" scripts/figures/fig_profile_truth_examples.py
# svae_refinement's atomic model over training, rendered with PyMOL (its own env, not figtex)
PYMOL_PY=${PYMOL_PY:-$HOME/micromamba/envs/pymol/bin/python}
has simrefine && [ -f "$DATA/refinement_trajectory/refinement_trajectory.csv" ] && \
  step simrefine "${PY[@]}" scripts/figures/fig_sim_refinement_trajectory.py
if has simrefine && [ -x "$PYMOL_PY" ]; then
  for f in "$DATA"/refinement_trajectory/trajectory_*.pdb; do [ -f "$f" ] || continue
    m=$(basename "$f" .pdb); m=${m#trajectory_}
    step simrefine "$PYMOL_PY" scripts/figures/fig_refinement_pymol.py --method "$m"
  done
fi
has simprofile && ls "$DATA"/profile_truth_examples_*.npz >/dev/null 2>&1 && step simprofile "${PY[@]}" scripts/figures/fig_profile_truth_examples.py --minimal
# simulation-based calibration, one directory per scored run (scripts/sim_truth/sbc_ranks.py)
has simsbc && ls "$DATA"/sbc/*/sbc_ecdf.csv >/dev/null 2>&1 && step simsbc "${PY[0]}" "${PY[1]}" --with "arviz<1" "${PY[@]:2}" scripts/figures/fig_sim_sbc.py --src "$DATA"/sbc/*/
# prior checks of the Wilson intensity prior (scripts/sim_truth/prior_check.py)
has simprior && [ -f "$DATA/prior_check/prior_check_summary.csv" ] && step simprior "${PY[@]}" scripts/figures/fig_sim_prior_check.py --src "$DATA/prior_check"
# CRPS of every export against the truth (scripts/sim_truth/crps_against_truth.py)
has simcrps && [ -f "$DATA/sim_crps_mos010_pc.csv" ] && step simcrps "${PY[@]}" scripts/figures/fig_sim_crps.py --src "$DATA/sim_crps_mos010_pc.csv"
# hewl_1118: counts and each arm's profile for the named reflections, and the mean profile per
# detector region, with laue.integrate (upstream main) as a column when its reduced profiles are here
# (laue_profiles.py --reduce-from; pull_figdata.sh hewl1118_profiles)
H1118_LAUE=()
[ -f "$DATA/laue_profiles_hewl1118_main.npz" ] && H1118_LAUE=(--laue-profiles "$DATA/laue_profiles_hewl1118_main.npz" --laue-label "laue-dials")
has hewl1118profiles && [ -f "$DATA/profile_maps_hewl1118.npz" ] && step hewl1118profiles "${PY[@]}" scripts/figures/fig_profile_gate_examples.py \
  --data "$DATA/profile_maps_hewl1118.npz" --out-dir "$HERE/docs/figures/hewl1118" --prefix profiles_hewl1118 \
  --profiles-only --regions --labels hewl1118_svae="learned basis" hewl1118_kmix_base=T0 \
  hewl1118_kmix_h128_grid05=P2 hewl1118_kmixv2_post=B1 ${H1118_LAUE[@]+"${H1118_LAUE[@]}"}
# true profiles beside prior and Laplace-mode profiles (scripts/sim_truth/dump_profile_compare.py)
has simprofcmp && ls "$DATA"/profile_compare_*.npz >/dev/null 2>&1 && for f in "$DATA"/profile_compare_*.npz; do step simprofcmp "${PY[@]}" scripts/figures/fig_sim_profile_compare.py --src "$f"; done
if has simcmp && [ -f "$SIMPC" ]; then
  for ds in mos010_pc_default mos010_pc_permissive; do for est in rb posterior; do
    step simcmp "${PY[@]}" scripts/figures/fig_intensity_scatter.py --data "$SIMPC" --id shot,h,k,l --value i_hat \
      --in-domain --dataset $ds --methods laue_integrate,svae_$est,svae_bg_$est,svae_conjugate_$est \
      --out-dir docs/figures/sim/cmp --prefix ${ds}_$est
  done; done
fi

# a diagnostic, not a reported figure
has arms && step arms "${PY[@]}" scripts/figures/fig_arm_metrics.py

# svae_merging scale arms on mos005 (merged rb export) beside careless's merges of the same
# shoeboxes: scale and fit errors against the truth, merged F against the truth, CChalf and CCanom
if has simsvaemerge && [ -f "$DATA/sim_svaemerge/scale_errors.csv" ]; then
  SVM=(laue_integrate geom_both_rb b1_rb svaemerge_pol_rb svaemerge_pol_d2_rb svaemerge_mlp_rb
       svaemerge_mlpphi_pol_d2_rb svaemerge_mlpxy_pol_d2_rb)
  step simsvaemerge "${PY[@]}" scripts/figures/fig_sim_scale_errors.py --src "$DATA/sim_svaemerge"
  step simsvaemerge "${PY[@]}" scripts/figures/fig_sim_merged_vs_truth.py --src "$DATA/sim_svaemerge" --tag _svaemerge \
    --methods "$(IFS=,; echo "${SVM[*]}")" --hist-method svaemerge_pol_d2_rb
  step simsvaemerge "${PY[@]}" scripts/figures/fig_careless_stats.py --data "$DATA/sim_svaemerge/careless_stats.csv" \
    --seed 1 --tool cchalf,ccanom --correlation pearson --method "$(IFS=,; echo "${SVM[*]}")" \
    --out-dir docs/figures/sim/svaemerge --prefix sim_svaemerge
  # the rb merge as Gaussian GLS against Student-t, beside careless (Student-t, nu = 64)
  SVT=(laue_integrate b1_rb svaemerge_pol_d2_rb svaemerge_pol_d2_t64_rb svaemerge_pol_d2_t4_rb
       svaemerge_mlp_rb svaemerge_mlp_t4_rb)
  if grep -q svaemerge_pol_d2_t4_rb "$DATA/sim_svaemerge/careless_stats.csv"; then
    step simsvaemerge "${PY[@]}" scripts/figures/fig_careless_stats.py --data "$DATA/sim_svaemerge/careless_stats.csv" \
      --seed 1 --tool cchalf,ccanom --method "$(IFS=,; echo "${SVT[*]}")" \
      --out-dir docs/figures/sim/svaemerge --prefix sim_svaemerge_studentt
    step simsvaemerge "${PY[@]}" scripts/figures/fig_sim_merged_vs_truth.py --src "$DATA/sim_svaemerge" \
      --tag _svaemerge_studentt --methods "$(IFS=,; echo "${SVT[*]}")" --hist-method svaemerge_pol_d2_t4_rb
  fi
fi

if [ -n "$TEMPLATE" ]; then
  echo "===== gallery: skipped for TEMPLATE=$TEMPLATE ====="
else
echo "===== gallery ====="
# over docs/figures rather than $OUT: the set now spans two dataset
# directories and a gallery of one of them is not the whole set
uv run python scripts/figures/build_gallery.py \
  "${GALLERY_BASE:-$HERE/docs/figures}" "$HERE/docs/figures/gallery.html"
fi

if [ ${#failed[@]} -gt 0 ]; then
  echo
  echo "failed: ${failed[*]}" >&2
  exit 1
fi
