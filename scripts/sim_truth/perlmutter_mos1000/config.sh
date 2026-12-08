# Settings for the Perlmutter mosaicity datasets. Replace every <SET_ME ...> before submitting;
# submit.sh refuses to run while one is left.

# --- NERSC accounts and queues ----------------------------------------------
GPU_ACCOUNT="<SET_ME: NERSC GPU allocation, e.g. m1234_g>"
CPU_ACCOUNT="<SET_ME: NERSC CPU allocation, e.g. m1234>"
GPU_QOS="regular"          # regular: up to 48 h; debug: 30 min (for TEST=1)
CPU_QOS="shared"           # shared: part of a CPU node, enough for noise + truth table

# --- paths --------------------------------------------------------------------
# where the datasets are written; ~65 GB per dataset (truth 43 GB + noisy_pc 21 GB), ~260 GB for all four
OUT_ROOT="<SET_ME: output directory on \$SCRATCH, e.g. /pscratch/sd/u/user/sims/mos1000>"
# the env file install_datsimx.sh wrote (<src>/datsimx_env.sh); sourcing it must put datsimx.sim on PATH
DATSIMX_ENV_SH="<SET_ME: path to datsimx_env.sh>"
# the source checkouts install_datsimx.sh cloned (its --src), recorded in each manifest
DATSIMX_SRC="<SET_ME: path to the datsimx checkout>"
EASYBRAGG_SRC="<SET_ME: path to the easyBragg checkout>"

# --- job shape ------------------------------------------------------------------
# datsimx deals shots round-robin to MPI ranks, one rank per GPU. 180 shots over 4 GPUs = 45 shots each.
GPU_NODES=1                # 4 A100s per node; 2 nodes halves the wall time
GPU_TIME="16:00:00"        # projected ~9 h per dataset on one node at 1000 domains; measure with TEST=1 first
CPU_TIME="03:00:00"        # noise + truth table took 12-28 min per dataset on Cannon
CPU_CORES=32
CPU_MEM="96G"

# --- simulation settings shared by all four datasets (as paper_full on Cannon, except domains) ---
SPEC_FILE="e080_2.lam"     # relative to this directory
NABC="100 100 100"
DEG_PER_IMG=1
# photon-counting noise, integer counts (Cannon decision 2026-11-22)
NOISE_GAIN=1
NOISE_READOUT=0
NOISE_CALIB=0
NOISY_NAME="noisy_pc"
