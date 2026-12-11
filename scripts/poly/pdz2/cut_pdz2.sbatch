#!/bin/bash
#SBATCH -p shared
#SBATCH -c 16
#SBATCH --mem=64G
#SBATCH -t 0-02:00
#SBATCH --array=0-15
#SBATCH -J cut_pdz2
# Step 2 of the PDZ2 chain: cut one sweep's shoeboxes with refltorch.mksbox-laue
# from the reference run's predicted.refl and poly_refined.expt (no integrated.refl
# needed), 25x25x1 by default (W=21 for the box the reported PDZ2 results used), uint16. One array task per sweep, in pool_pdz2.py's order.
# The original invocation was purged with the shoeboxes on 2026-12-09 and was never
# committed; the arguments are the ones docs/methods.md records.
#
#   REF_ROOT=.../pdz2_ref OUT_ROOT=/n/holylabs/.../data/pdz2_1116 sbatch cut_pdz2.sbatch
#   then: python pool_pdz2.py --root $OUT_ROOT --sbox sbox25 --out pooled25 --hw 25
#
# Output goes to sbox<W> (sbox for W=21, the name the reported results used).
set -euo pipefail
REF_ROOT=${REF_ROOT:?REF_ROOT must be set (the laue-dials reference run directory)}
OUT_ROOT=${OUT_ROOT:?OUT_ROOT must be set}
W=${W:-25}
if [[ $W == 21 ]]; then OUT_SUB=${OUT_SUB:-sbox}; else OUT_SUB=${OUT_SUB:-sbox$W}; fi
GAIN_STR=${GAIN_STR:-0,3}
SWEEPS=($(for p in c d e f; do for t in off 50ns 100ns 200ns; do echo ${p}_${t}; done; done))
s=${SWEEPS[$SLURM_ARRAY_TASK_ID]}
p=${s%%_*}; t=${s#*_}
src=$REF_ROOT/gain_${GAIN_STR}_from_stills/dials_files_${s}
n_img=$(ls $REF_ROOT/data/e35${p}_${t}_*.mccd | wc -l)
mkdir -p $OUT_ROOT/$OUT_SUB/$s
source /n/lab_storage/hekstra_lab/people/aldama/micromamba/etc/profile.d/mamba.sh
micromamba activate refltorch
# the env's refltorch.pth names the pre-migration /n/hekstra_lab checkout, so
# the package is not importable without this
export PYTHONPATH=${REFLTORCH_SRC:-/n/lab_storage/hekstra_lab/people/aldama/refltorch/src}${PYTHONPATH:+:$PYTHONPATH}
echo "sweep $s: $n_img images, $src -> $OUT_ROOT/$OUT_SUB/$s"
# Through the interpreter: the console script's shebang still names the
# pre-migration /n/hekstra_lab path and fails with "bad interpreter".
python "$(command -v refltorch.mksbox-laue)" \
  --data-dir "$src" \
  --refl predicted.refl \
  --expt poly_refined.expt \
  --out-dir "$OUT_ROOT/$OUT_SUB/$s" \
  --w $W --h $W --d 1 \
  --counts-dtype uint16 \
  --max-workers 16 \
  --max-images $((n_img + 1)) \
  --save-as-pt
