# Full-data re-extraction with the panel-13 eight-pixel mask (PREPARED, NOT SUBMITTED)

A true re-extraction from the raw MFX data with
`$BASE/masks/r0269_pam_stddev_border2_combined_plus_p13defect8.mask`
(sha256 `fd90710b…`). It uses the same inputs and settings as the July 2026
16-task workflow and writes into completely new directories.

**Blocker (checked 2026-11-12):** the calibration DB certificate
(`psdmint.sdf.slac.stanford.edu`, `notAfter=Nov 1 23:59:59 2026 GMT`) is still
expired. `make_shoeboxes --mfx` reads calibrated images (`det.raw.calib`), so
extraction cannot run until pcds-help renews it. Step 0 checks this and stops
the chain.

## Paths (`paths.sh`)

| | Path |
|---|---|
| inputs | `$BASE/all_runs_269_289_no275_024_rg101_integrated/` (124,975 `*_integrated.refl/.expt`) |
| mask | `$BASE/masks/r0269_pam_stddev_border2_combined_plus_p13defect8.mask` |
| task outputs (new) | `$BASE/mfx_shoebox_allruns_269_289_no275_024_rg101_p13defect8_reextract_tasks/chunk_<T>_start_<S>_n_<N>/` |
| merged data (new) | `$BASE/mfx_shoebox_allruns_269_289_no275_024_rg101_p13defect8_reextract/` |
| chunks (new) | `…_p13defect8_reextract/chunks_sqrt_squareplus/` (+ `wilson_bg_running_sums.npy`) |
| logs, preflight, validation (new) | `$BASE/defectmask_p13_work/reextract/` |
| references (read only) | July tasks/merge, `…_corrected_imageid`, `…_corrected_imageid_p13defect8` (fix A) |

## Steps

| # | Script | Resources | Est. time |
|---|---|---|---|
| 0 | `00_preflight.sbatch`: certificate, inputs, mask sha, outputs absent, 2-file smoke extraction compared with July | milano, 4 CPU, 32 GB, 45 min limit | 5–15 min |
| 1 | `scripts/extraction/make_shoeboxes_allruns_024_rg101_16array.sh`, array 0–15, 7,811 files per task (the last task 7,810) | 16 × (milano, 32 CPU, 256 GB), 12 h limit | ≤ 8 h per task (July limit; not re-measured) |
| 2 | `scripts/extraction/merge_allruns_024_rg101_shoebox_chunks.sbatch`, `CHUNK_ORDER=lexicographic` | milano, 8 CPU, 480 GB, 8 h limit | 1–3 h |
| 3 | `03_preprocess_wilson.sbatch`: sqrt_squareplus, chunk 50,000, n_bins 1, val 0.2, seed 42, min_valid_pixels 10, then Wilson B/G | milano, **16 CPU**, 320 GB, 12 h limit | 1–2 h |
| 4 | `04_validate.sbatch` (read only) | milano, 32 CPU, 480 GB, 6 h limit | 1–2 h |

Total wall time is about 11–15 h once the extraction tasks start; the 16 tasks queue in parallel.
New disk on scratch is about **1.4 TB**: tasks ~0.38 TB + merged ~0.38 TB + chunks ~0.66 TB.
Check the project scratch quota before submitting.

Settings kept from July:
- extraction: `--mfx --mfx-pattern "*_integrated.refl" --w 25 --h 25 --d 1 --counts-dtype float32 --write-chunk-size 10000 --no-mask-overlap`, same 16-way split;
- `make_shoeboxes.py` is unchanged since the July run (commit `a4d3533`) except `_add_image_id_metadata`, which the merge overrides anyway;
- merge in **lexicographic** task order (chunk_0, chunk_10…15, chunk_1…9), as in July, so rows, `refl_ids`, the train/val split and the chunk layout match;
- image_id comes from sorted unique `source_refl` (`integrator.cli.utils.image_ids`), validated in the merge, never from `image_num`;
- preprocess runs with 16 CPUs, the same thread count as the corrected-imageid preprocess, so `bg_prior_1.npy` is bit-identical (its float32 sums depend on the thread count).

## Submission (after approval; run from a shell that sees /sdf/scratch)

```bash
source /sdf/home/t/thaoh/s3df_practice/integrator/workflows/mfx101555026/scripts/reextract_p13defect8/paths.sh
mkdir -p "$WORK/logs"          # Slurm does not create log directories

PRE=$(sbatch --parsable "$HERE/00_preflight.sbatch")

EXT=$(sbatch --parsable --dependency=afterok:$PRE \
  --export=ALL,OUT_BASE=$TASK_BASE,MASK=$NEW_MASK \
  --job-name=p13rx_extract --constraint=OS_VER:9.6 --time=0-12:00 \
  --output=$WORK/logs/p13rx_extract_%A_%a.out --error=$WORK/logs/p13rx_extract_%A_%a.err \
  "$EXTRACT/make_shoeboxes_allruns_024_rg101_16array.sh")

MRG=$(sbatch --parsable --dependency=afterok:$EXT \
  --export=ALL,CHUNKS_DIR=$TASK_BASE,OUT_DIR=$NEW_DATA,CHUNK_ORDER=lexicographic,EXPECTED_N_IMAGES=124975 \
  --job-name=p13rx_merge --constraint=OS_VER:9.6 \
  --output=$WORK/logs/p13rx_merge_%j.out --error=$WORK/logs/p13rx_merge_%j.err \
  "$EXTRACT/merge_allruns_024_rg101_shoebox_chunks.sbatch")

PP=$(sbatch --parsable --dependency=afterok:$MRG "$HERE/03_preprocess_wilson.sbatch")
VAL=$(sbatch --parsable --dependency=afterok:$PP "$HERE/04_validate.sbatch")
echo "preflight $PRE  extract $EXT  merge $MRG  preprocess $PP  validate $VAL"
```

`--constraint=OS_VER:9.6` on the command line overrides the merge script's old
`OS_VER:8.6` line. psana2/cctbx jobs ran on 9.6 nodes in November.
`afterok` on the array job waits for all 16 tasks to succeed.

## Validation (step 4)

| | Check | Expected |
|---|---|---|
| A | `validate_image_ids_dataset.py --data-dir`: row-level image_id | 124,975 IDs, dense 0–124,974, one-to-one with `source_refl`, one `image_num` per `source_refl` |
| B | `validate_image_ids_dataset.py --chunk-dir`, vs `…_corrected_imageid/image_id_map.parquet` | same as A; manifest and Wilson `n_images` = 124,975; map identical |
| C | `compare_reextract.py`, R1 | 16 tasks, names and row counts = July |
| C | R2 | rows 115,146,952; merge report PASS, lexicographic; **counts.npy bit-identical to July** (calibration unchanged); masks.npy = fix A (= July minus 8 px); metadata: every column = fix A; image_id = corrected map |
| C | R3 | manifest = fix A except `source_data_dir`; 2,303 chunks; train 92,117,222 / val 23,029,730; all 5 files in every chunk and each identical to fix A; 0 defect pixels valid; train/val labels = fix A; `bg_prior_1.npy` = corrected; Wilson: 124,975 images, finite, 0 fallbacks, B/G = fix A |
| D | `validate_defect_masked_chunks.py` V1–V7 vs the unmasked corrected chunks (env overrides) | PASS: masks differ only at the defect, counts/metadata/split identical, loader + Test 8/9 forward/backward finite |

If the calibration constants changed since July, R2 `counts_vs_july` and the
chunk comparisons fail and report which rows differ. That would be a second,
unintended data change, so stop and review before using the dataset.
