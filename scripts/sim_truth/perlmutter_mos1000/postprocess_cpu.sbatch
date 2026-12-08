#!/bin/bash
# CPU step, after the GPU step of the same array index: noisy_pc copy (braggaddnoise, photon counting),
# truth_reflections.csv (truth_table.py), manifest.json. Same steps as scripts/sim_truth/simulate.sbatch on Cannon.
#SBATCH -C cpu
#SBATCH -J dsx_cpu
set -euo pipefail
HERE="${SLURM_SUBMIT_DIR:?submit with submit.sh from this directory}"
source "$HERE/config.sh"
source "$DATSIMX_ENV_SH"
source "$HERE/common.sh"
row_fields "${SLURM_ARRAY_TASK_ID:?run as an array job}"
export HDF5_USE_FILE_LOCKING=FALSE
TEST="${TEST:-0}"
if [[ "$TEST" == 1 ]]; then D="$OUT_ROOT/_test/$NAME"; else D="$OUT_ROOT/$NAME"; fi
T="$D/truth"; N="$D/$NOISY_NAME"
[[ -f "$D/datsimx.done" ]] || { echo "== $NAME: no $D/datsimx.done; the GPU step did not finish" >&2; exit 1; }
if [[ -s "$T/truth_reflections.csv" && -f "$D/manifest.json" ]]; then echo "== $NAME: already post-processed"; exit 0; fi
[[ -e "$N" ]] && { echo "== $NAME: $N exists from an earlier attempt; remove it, then resubmit" >&2; exit 1; }
mkdir -p "$N"

# noisy copy: geometry, master and background as they are; shots files with sim_image only
t0=$(date +%s)
python - "$T" "$N" "$RUN" <<'EOF'
import glob, os, shutil, sys
import h5py
src, dst, run = sys.argv[1], sys.argv[2], sys.argv[3]
for f in (f"run_{run}_master.h5", f"geom_run{run}.expt", f"background_{run}.h5", f"commandline_run{run}.txt"):
    shutil.copy2(os.path.join(src, f), dst)
paths = sorted(glob.glob(os.path.join(src, f"shots_{run}_*.h5")))
print(f"{len(paths)} shots files")
for path in paths:
    with h5py.File(path, "r") as fi, h5py.File(os.path.join(dst, os.path.basename(path)), "w") as fo:
        for g in ("sim_image", "Umat", "Bmat", "delta_phi", "mos_spread"):
            fi.copy(g, fo)
EOF
braggaddnoise --dirname "$N" --run "$RUN" --nj "${SLURM_CPUS_PER_TASK:-8}" \
  --gain "$NOISE_GAIN" --readout "$NOISE_READOUT" --calib "$NOISE_CALIB" > "$D/braggaddnoise.log" 2>&1
t1=$(date +%s)
python "$HERE/truth_table.py" "$T" --run "$RUN" | tee "$D/truth_table.log"
t2=$(date +%s)

python - "$D" <<EOF
import json, platform, subprocess
from importlib.metadata import version
sh = lambda c: subprocess.run(c, shell=True, capture_output=True, text=True).stdout.strip()
git = lambda p: dict(commit=sh(f"git -C {p} rev-parse HEAD"),
                     dirty_tracked=bool(sh(f"git -C {p} status --porcelain --untracked-files=no")))
gpu = json.load(open("$D/datsimx.done"))
m = dict(
    name="$NAME", datasets_tsv="$HERE/datasets.tsv", run=$RUN, test_shots_only=("$TEST" == "1"),
    datsimx_command=open("$T/commandline_run$RUN.txt").read().strip(),
    params=dict(mos_spread=$MOS, en_steps=$EN, mos_doms=$DOMS, xtal_size=$XTAL, numimg=$NUMIMG,
                total_deg=$NUMIMG * $DEG_PER_IMG, nabc="$NABC", spec_file="$HERE/$SPEC_FILE",
                spec_md5=sh("md5sum $HERE/$SPEC_FILE | cut -d' ' -f1"), mode="laue"),
    extra_datsimx_args="$EXTRA",
    noise=dict(tool="braggaddnoise", noisy_dir="$NOISY_NAME", gain=$NOISE_GAIN, readout=$NOISE_READOUT,
               calib=$NOISE_CALIB, psf_mm=None, adc=0, seeds="shot number (braggaddnoise default)"),
    code=dict(datsimx=git("$DATSIMX_SRC"), easyBragg=git("$EASYBRAGG_SRC"),
              nanoBragg_noise=version("nanoBragg_noise"),
              truth_table_md5=sh("md5sum $HERE/truth_table.py | cut -d' ' -f1")),
    host_gpu_step=gpu, host_cpu_step=platform.node(), slurm_job_cpu_step="${SLURM_JOB_ID:-}",
    seconds=dict(datsimx=gpu["datsimx_seconds"], noise=$t1 - $t0, truth_table=$t2 - $t1),
    disk=dict(truth=sh("du -sh $T | cut -f1"), noisy=sh("du -sh $N | cut -f1")),
)
json.dump(m, open("$D/manifest.json", "w"), indent=1)
print(json.dumps(m["seconds"]), m["disk"])
EOF
echo "== $NAME: done"
