#!/bin/bash
#SBATCH -p shared
#SBATCH -c 2
#SBATCH --mem=32G
#SBATCH -t 0-02:00
#SBATCH -o logs/concat_%j.out
#SBATCH -e logs/concat_%j.err
# expt_concat.py over the 16 sweeps' integrated.mtz, as reduce-slurm.sh calls it.
# RECONSTRUCTED 2026-12-10: the original was purged from pdz2_ref/scripts on Dec 9
# and never committed; this is the one line reduce-slurm.sh runs, in the env the
# other deposited scripts use. Runs from the reference directory.
set -euo pipefail
source /n/lab_storage/hekstra_lab/people/aldama/micromamba/etc/profile.d/mamba.sh
micromamba activate integrator-cuda-dev
python scripts/expt_concat.py ${1:-0.3}
