# image_id for MFX shoebox data

`image_id` indexes the per-image Wilson B/G tables (`nn.Embedding(n_images, …)`)
and the per-image Wilson fit (`prepare_wilson_bg.py`). It must identify exactly
one physical detector frame.

## Where it is assigned

| Step | File / function | Rule |
|---|---|---|
| Single `make_shoeboxes --mfx` run | `src/integrator/cli/make_shoeboxes.py` `_add_image_id_metadata()` | `source_refl` rank (shared helper) + validation |
| Full data (16 Slurm tasks) | `scripts/extraction/merge_allruns_024_rg101_shoebox_chunks.py` `merge_metadata()` | `source_refl` rank over **all** merged rows; overrides the task-local IDs |
| Repair of an old merged dir | `scripts/imageid_fix/recompute_image_ids.py` | same rule; writes a NEW dir |
| `integrator.preprocess` | `preprocess.py:629` | copies `image_id`; `n_images = max(image_id) + 1` (assumes dense IDs) |

Shared rule and checks: `src/integrator/cli/utils/image_ids.py`
(`assign_image_ids_from_source_refl`, `validate_image_ids`). Pure numpy, so it
works in both the cctbx and integrator environments.

## How global IDs are generated

```
image_id = index of source_refl in sorted(set(source_refl))   # over all rows
n_images = len(set(source_refl))
```

`source_refl` is the `.refl` filename, e.g. `r0269_idx-data_06539_integrated.refl`.
It includes the run, so it is unique per physical frame. The IDs depend only on
the set of files, not on row or task order. The full MFX data has
124,975 frames, so its IDs run from 0 to 124,974.

## Why image_num must not be used across runs

`image_num` (alias `image_index`) is the `.expt` `single_file_indices` value,
the event number **within one run**. `r0271_idx-data_01418` and
`r0284_idx-data_01418` both have `image_num = 1418` but are different frames.
The July 2026 merge ranked `image_num` and produced 35,330 IDs for 124,975
frames (32,077 IDs shared by more than one frame), so frames from different
runs were pooled into one Wilson fit. `image_num` is still stored as a column
for provenance and write-back; never use it as an ID.

`--mfx-combined`: `source_refl` is the *combined* file name, so it does not
identify one frame. `_add_image_id_metadata` now raises (`ImageIdError: … contains
more than one frame`) instead of silently giving all frames of a combined file
one ID. A proper per-frame key for that mode (e.g. imageset path + image index)
is not implemented; the MFX data does not use it.

## Validating a new dataset

The checks: IDs are dense (0..n-1), `source_refl`↔`image_id` is one-to-one,
IDs equal the canonical sorted rank, `n_images` matches, each `source_refl` has
one `image_num`, and the expected count holds (124,975).

```bash
export PYTHONPATH=$REPO/src PYTHONNOUSERSITE=1   # integrator env
V=$REPO/workflows/mfx101555026/scripts/imageid_fix/validate_image_ids_dataset.py
# merged data dir (row level; ~60 GB RAM for the full data)
python $V --data-dir $DATA_DIR --expected-n-images 124975
# preprocessed chunks (+ manifest / Wilson n_images, + optional map comparison)
python $V --chunk-dir $DATA_DIR/chunks_sqrt_squareplus \
          --image-id-map $DATA_DIR/image_id_map.parquet --expected-n-images 124975
```

The script exits with code 1 on any failure. The merge script runs the same
checks before it writes the large arrays, and again after reloading.

Regression test (synthetic, multiple runs with colliding `image_num`):
`pytest tests/test_image_ids.py`.

## archive_20261026/

Unmodified copies of the one-time repair that produced
`mfx_shoebox_allruns_269_289_no275_024_rg101_corrected_imageid`. The originals
are in `$BASE/imageid_fix_fulldata/scripts/` on scratch, which gets purged.
Jobs: 42068838 (job 1), 42077882/42077883 (job 2: asinh / sqrt_squareplus),
42078364 (job 3 validation, `ALL_PASSED`). Reports:
`$BASE/imageid_fix_fulldata/validation_report.json` and
`…_corrected_imageid/metadata_fix_report.json`.

Copied: `common.py`, `build_corrected_metadata.py`,
`job1_backup_and_metadata.sbatch`, `job2_preprocess.sbatch`.
**Not yet copied:** `snapshot_old.py`, `backup_old_metadata.py`,
`validate_corrected.py`, `inspect_metadata.py`, `job3_validate.sbatch`. Copy them
from a node that mounts scratch:

```bash
cp -n $BASE/imageid_fix_fulldata/scripts/{snapshot_old.py,backup_old_metadata.py,validate_corrected.py,inspect_metadata.py,job3_validate.sbatch} \
   $REPO/workflows/mfx101555026/scripts/imageid_fix/archive_20261026/
```

For new work use `recompute_image_ids.py` / `validate_image_ids_dataset.py`;
the archived scripts hard-code paths and counts.
