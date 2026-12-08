# Mosaicity datasets with 1000 mosaic domains (Perlmutter)

Four datsimx Laue datasets at the laue-dials paper settings, mosaic spread 0.05°, 0.1°, 0.25° and 0.5°, each 180 still shots at 1° steps.
They repeat Cannon's `scripts/sim_truth/grids/paper_full.tsv` rows (`mos005`, `mos010`, `mos025`, `mos050`) with `--mosDoms 1000` in place of 100, on Derek Mendez's recommendation (2026-12-08).
Every other setting is unchanged:

```
datsimx.sim OUT/truth --noNoise --waveImg --writeMtz --static --cuda \
  --specFile e080_2.lam --Nabc 100 100 100 --run 1 \
  --mosSpread {0.05,0.1,0.25,0.5} --mosDoms 1000 --enSteps 322 --xtalSize 0.031 \
  --numimg 180 --totalDeg 180 --dist 169.8
```

followed by photon-counting noise, `braggaddnoise --gain 1 --readout 0 --calib 0`, into `noisy_pc/`.
Code on Cannon: datsimx `b960044`, easyBragg `4c45fab`, nanoBragg-noise 1.9 (the defaults of `install_datsimx.sh`).

## Files

| file | what |
|---|---|
| `config.sh` | every site-specific setting; the `<SET_ME ...>` placeholders must be filled |
| `datasets.tsv` | the four datasets, one per array task |
| `submit.sh` | checks the setup and submits a GPU array and a dependent CPU array |
| `simulate_gpu.sbatch` | datsimx, one MPI rank per GPU |
| `postprocess_cpu.sbatch` | noisy copy with `braggaddnoise`, `truth_reflections.csv`, `manifest.json` |
| `common.sh` | reads a row of `datasets.tsv` |
| `e080_2.lam` | the spectrum (laue-dials paper; github.com/dermen/e080_laue `9f0f5c7`, md5 `c3453d34536060f3717138782ce94088`) |
| `truth_table.py` | per-reflection truth from the noiseless images (copy of `scripts/sim_truth/truth_table.py`) |
| `install_datsimx.sh` | installs the simulation stack |

The structure (`7lvc.pdb`) and air scatter (`air.stol`) ship inside the datsimx checkout; water scatter is built into nanoBragg.
No other input file is needed.

## Copy to Perlmutter

`truth_table.py` and `install_datsimx.sh` are symbolic links in the repository, so copy with `-L`:

```bash
rsync -avL scripts/sim_truth/perlmutter_mos1000/ perlmutter:<destination>/perlmutter_mos1000/
```

## Steps on Perlmutter

1. **Environment** (skip if already installed).
   On a login node:

   ```bash
   module load cudatoolkit
   bash install_datsimx.sh --gpu --cuda-home "$CUDA_HOME" --prefix <env path> --src <source dir>
   ```

   datsimx splits the shots over MPI ranks through `libtbx.mpi4py`, which needs an `mpi4py` built against Cray MPICH.
   Without it every rank believes it is rank 0 of 1 and all of them write the same file; `simulate_gpu.sbatch` checks the rank count and stops if it is wrong.

   ```bash
   module load PrgEnv-gnu cray-mpich
   MPICC="cc -shared" <env path>/bin/python -m pip install --force-reinstall --no-cache-dir --no-binary=mpi4py mpi4py
   srun -C gpu -q debug -A <gpu account> -N 1 -n 4 --gpus-per-task=1 -t 5 \
     <env path>/bin/python -c 'from libtbx.mpi4py import MPI; c = MPI.COMM_WORLD; print(c.rank, c.size)'
   ```

   The last command must print ranks 0-3, each with size 4.

2. **Fill in `config.sh`**: GPU and CPU accounts, `OUT_ROOT` (on `$SCRATCH`; about 65 GB per dataset, 260 GB in all), the `datsimx_env.sh` that `install_datsimx.sh` wrote, and the two source checkouts.
   `submit.sh` refuses to run while a placeholder is left.

3. **Time one shot per GPU** on the debug queue:

   ```bash
   TEST=1 ROWS=3 bash submit.sh
   ```

   This renders 4 shots of the 0.5° dataset into `$OUT_ROOT/_test/mos050_d1000/`.
   `datsimx.log` ends with `Ave time to sim a shot=<s>`; the full dataset takes about `45 x <s>` on one node (180 shots over 4 GPUs) plus about 1 min of setup.
   On Cannon at 100 domains it was 73 s per shot on an A100; if the time grows in proportion to the domain count, 1000 domains take about 12 min per shot, about 9 h per dataset on one node.
   Set `GPU_TIME` (or `GPU_NODES=2`) from the measurement; the regular queue allows 48 h.

4. **Submit all four**:

   ```bash
   bash submit.sh              # DRY=1 prints the sbatch commands without submitting
   ```

   Each GPU task `i` renders dataset `i`; CPU task `i` starts when it succeeds (`aftercorr`) and adds the noise, the truth table and the manifest.
   Logs go to `$OUT_ROOT/logs/`.

## Output, per dataset

```
$OUT_ROOT/<name>/
  truth/          noiseless: run_1_master.h5, shots_1_rank{0..3}.h5 (sim_image, h/k/l/wave maps),
                  background_1.h5, geom_run1.expt, ground_truth.mtz, truth_reflections.csv
  noisy_pc/       the data: same master and geometry, shots files with noisy integer counts
  datsimx.log, braggaddnoise.log, truth_table.log
  datsimx.done    GPU-step record (seconds, ranks, nodes)
  manifest.json   command, parameters, spectrum md5, code commits, timings, disk use
```

The master file is a virtual dataset over all rank files in shot order, so DIALS and laue-dials read it as one 180-image series.

## Restarts

datsimx writes all of a dataset's shots in one call; a killed task restarts from nothing.
A task finds its dataset finished from `datsimx.done` and skips it.
A `truth/` directory without `datsimx.done` is a killed or running job; the scripts neither reuse nor delete it, because shot files left from a run with another rank count would be picked up by every later step.
Remove it by hand and resubmit that row (`ROWS=<i> bash submit.sh`).
The same holds for a partial `noisy_pc/` in the CPU step.

## Back on Cannon

Each dataset has four `shots_1_rank*.h5` files in place of Cannon's single `shots_1_rank0.h5`.
`truth_table.py`, `braggaddnoise` and the master file read all of them, but `scripts/physics/make_sim_shoeboxes.py` (`--datsimx-truth`, `--datsimx-noisy`) and `paper_sims/sim_laue_process.sbatch` (`TRUTH_SHOTS`) take one file and must be extended before the shoebox step.
