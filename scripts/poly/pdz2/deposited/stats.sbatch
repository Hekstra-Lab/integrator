#!/bin/bash
#SBATCH -p shared
#SBATCH -c 2
#SBATCH --mem=16G
#SBATCH -t 0-01:00
#SBATCH -o logs/stats_%j.out
#SBATCH -e logs/stats_%j.err
# stats_for_production.sh (CCpred, CCsym) on the careless output.
# RECONSTRUCTED 2026-12-10: the original was purged from pdz2_ref/scripts on Dec 9
# and never committed. Runs from the reference directory.
set -euo pipefail
sh scripts/stats_for_production.sh ${1:-0.3}
