#!/usr/bin/env bash
# TEST 8 -- CPU pre-flight validation wrapper. READ-ONLY (writes only to stdout
# and the /tmp sha256 snapshot passed in). Run from a login node:
#
#   bash run_validate_test8_cpu.sh
#
# 1) snapshots sha256 of every tracked production src/ file (login node)
# 2) runs validate_test8_cpu.py on a milano CPU node (needs /sdf/scratch)
# 3) re-hashes src/ and confirms byte-identity
set -eo pipefail

REPO=/sdf/home/t/thaoh/s3df_practice/integrator
HERE="$REPO/workflows/mfx101555026/scripts/wilson_bg_experiment/test8_photon_space"
ENV=/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/micromamba_root/envs/integrator-dev
SNAP_BEFORE=$(mktemp /tmp/t8_sha_before.XXXX)
SNAP_AFTER=$(mktemp /tmp/t8_sha_after.XXXX)

cd "$REPO"
git ls-files src | grep -E '\.py$' | grep -v ipynb_checkpoints | xargs sha256sum > "$SNAP_BEFORE"
echo "production src files hashed: $(wc -l < "$SNAP_BEFORE")"
echo "git diff --stat src/integrator/model src/integrator/registry.py src/integrator/cli/train.py src/integrator/cli/predict.py:"
git diff --stat -- src/integrator/model src/integrator/registry.py src/integrator/cli/train.py src/integrator/cli/predict.py
echo "(empty above == loss/model/registry/train/predict identical to HEAD)"

srun -A lcls:prjlumine22 -p milano -n1 -c4 --mem=16G -t 30 ${SRUN_EXTRA:-} bash -s <<EOF
export LD_LIBRARY_PATH=$ENV/lib
export PYTHONNOUSERSITE=1
export PYTHONPATH=$REPO/src
export PYTHONDONTWRITEBYTECODE=1
cd "$HERE"
$ENV/bin/python validate_test8_cpu.py
EOF
RC=$?

git ls-files src | grep -E '\.py$' | grep -v ipynb_checkpoints | xargs sha256sum > "$SNAP_AFTER"
if cmp -s "$SNAP_BEFORE" "$SNAP_AFTER"; then
    echo "[PASS] V5 production src/ byte-identical before/after validation ($(wc -l < "$SNAP_AFTER") files)"
else
    echo "[FAIL] V5 production src/ changed:"; diff "$SNAP_BEFORE" "$SNAP_AFTER"; RC=1
fi
rm -f "$SNAP_BEFORE" "$SNAP_AFTER"
exit $RC
