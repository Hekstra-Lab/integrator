#!/usr/bin/env bash
#SBATCH --account=lcls:prjlumine22
#SBATCH --partition=milano
#SBATCH --qos=normal
#SBATCH --constraint=OS_VER:8.6
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=480G
#SBATCH --time=0-8:00
#SBATCH --job-name=merge_mfx_boxes
#SBATCH --output=/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx/logs/merge_allruns_024_rg101_%j.out
#SBATCH --error=/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx/logs/merge_allruns_024_rg101_%j.err

# Usage (all three variables required; nothing is overwritten):
#   sbatch --export=ALL,CHUNKS_DIR=<extraction OUT_BASE>,OUT_DIR=<NEW data dir>,CHUNK_ORDER=lexicographic \
#       merge_allruns_024_rg101_shoebox_chunks.sbatch
# CHUNK_ORDER=lexicographic reproduces the row order of the July 2026 full-data
# merge (mfx_shoebox_allruns_269_289_no275_024_rg101). See the script docstring.
set -eo pipefail
: "${CHUNKS_DIR:?set CHUNKS_DIR}" "${OUT_DIR:?set OUT_DIR}" "${CHUNK_ORDER:?set CHUNK_ORDER (lexicographic|numeric)}"
EXPECTED_N_IMAGES=${EXPECTED_N_IMAGES:-124975}

source /sdf/group/lcls/ds/tools/cctbx/psana2_setup.sh
export PYTHONPATH=/sdf/home/t/thaoh/s3df_practice/integrator/src:$PYTHONPATH

cd /sdf/home/t/thaoh/s3df_practice/integrator

time dials.python workflows/mfx101555026/scripts/extraction/merge_allruns_024_rg101_shoebox_chunks.py \
  --chunks-dir "$CHUNKS_DIR" \
  --out-dir "$OUT_DIR" \
  --chunk-order "$CHUNK_ORDER" \
  --expected-tasks 16 \
  --expected-n-images "$EXPECTED_N_IMAGES"
