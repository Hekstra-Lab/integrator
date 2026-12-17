"""One-off, read-then-fix script: recompute image_id on a COPY of
metadata.npy, keyed on source_refl instead of image_num.

Wilson-BG-collision fix, per Kevin's clarification: "assign a unique,
sequential id to every image during pre-processing and save that in
your inputs."

What this does
--------------
Reads the EXISTING full-dataset metadata.npy (produced long ago by
make_shoeboxes.py), re-runs the CORRECTED
integrator.cli.make_shoeboxes._add_image_id_metadata() on a copy of it
(which now derives image_id from source_refl -- one unique sequential
id per physical detector frame -- instead of the collision-prone
image_num), and writes the result to a NEW metadata.npy path. It never
overwrites the original metadata.npy, never touches
counts.npy/masks.npy, and never re-runs cctbx/dxtbx shoebox extraction.

image_id and n_images ARE the corrected per-physical-frame
identifiers; there is no separate column. n_images in the output will
equal the number of unique source_refl values (124,975 in the full
production dataset), not the number of unique (collision-prone)
image_num values (35,330).

Safety
------
- Reads SRC_METADATA (existing production file) read-only via np.load.
- Writes only to DST_METADATA, a new path under
  wilson_bg_experiment/fixed_image_id_metadata/metadata.npy -- never
  the original path.
- Refuses to run if DST_METADATA already exists (no silent overwrite).
- Does not import torch/dials/dxtbx/cctbx -- this is a pure NumPy
  metadata operation, consistent with _add_image_id_metadata's own
  implementation.

Usage:
    python fix_image_id_metadata.py
"""

import sys
from pathlib import Path

import numpy as np

REPO_SRC = Path("/sdf/home/t/thaoh/s3df_practice/integrator/src")
sys.path.insert(0, str(REPO_SRC))

from integrator.cli.make_shoeboxes import _add_image_id_metadata  # noqa: E402

BASE = Path(
    "/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx"
)

# EXISTING DATA -- READ ONLY. Never written to.
SRC_DATASET_DIR = BASE / "mfx_shoebox_allruns_269_289_no275_024_rg101"
SRC_METADATA = SRC_DATASET_DIR / "metadata.npy"

# NEW OUTPUT PATH -- safe to create. Never overwrites SRC_METADATA.
OUT_DIR = BASE / "wilson_bg_experiment" / "fixed_image_id_metadata"
DST_METADATA = OUT_DIR / "metadata.npy"


def main():
    if not SRC_METADATA.exists():
        raise SystemExit(f"source metadata.npy not found: {SRC_METADATA}")

    if DST_METADATA.exists():
        raise SystemExit(
            f"Refusing to overwrite existing fixed metadata: "
            f"{DST_METADATA}\n"
            "Delete or rename it manually first if you intend to "
            "regenerate it."
        )

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Reading (read-only): {SRC_METADATA}")
    metadata = np.load(SRC_METADATA, allow_pickle=True).item()

    required = ("source_refl", "image_id", "n_images", "image_num")
    missing = [k for k in required if k not in metadata]
    if missing:
        raise SystemExit(
            f"source metadata.npy is missing required columns: {missing}"
        )

    n_rows = len(metadata["source_refl"])
    print(f"source metadata.npy: {n_rows} rows")

    # Record the OLD (collision-prone) image_id/n_images for comparison,
    # before overwriting them on the copy.
    old_n_images = int(np.asarray(metadata["n_images"])[0])
    old_n_unique_image_id = len(set(np.asarray(metadata["image_id"]).tolist()))

    # Copy (not move) the array dict into the new location first, so the
    # subsequent in-place fix never touches the original file.
    print(f"Writing initial copy to: {DST_METADATA}")
    np.save(DST_METADATA, metadata)

    # Sanity: confirm the copy on disk is independent of SRC_METADATA.
    assert DST_METADATA.resolve() != SRC_METADATA.resolve()

    print(
        "Running CORRECTED _add_image_id_metadata() on the copy "
        "(re-derives image_id from source_refl instead of image_num)..."
    )
    _add_image_id_metadata(DST_METADATA)

    # Final verification: original file untouched.
    original_check = np.load(SRC_METADATA, allow_pickle=True).item()
    if int(np.asarray(original_check["n_images"])[0]) != old_n_images:
        raise RuntimeError(
            "SAFETY VIOLATION: n_images in the ORIGINAL source "
            f"metadata.npy at {SRC_METADATA} changed unexpectedly. "
            "This should never happen -- investigate before proceeding."
        )
    print(
        f"Confirmed original source metadata.npy is unmodified: {SRC_METADATA}"
    )

    fixed = np.load(DST_METADATA, allow_pickle=True).item()
    n_unique_source_refl = len(set(np.asarray(fixed["source_refl"]).tolist()))
    n_unique_image_id_fixed = len(set(np.asarray(fixed["image_id"]).tolist()))
    n_images_fixed = int(np.asarray(fixed["n_images"])[0])

    print()
    print("=== Fixed metadata.npy summary ===")
    print(f"n_rows:                               {len(fixed['source_refl'])}")
    print(f"n_unique source_refl:                 {n_unique_source_refl}")
    print(
        f"n_unique image_id (BEFORE fix, image_num-based): "
        f"{old_n_unique_image_id}"
    )
    print(f"n_images (BEFORE fix, stored):        {old_n_images}")
    print(f"n_unique image_id (AFTER fix):        {n_unique_image_id_fixed}")
    print(f"n_images (AFTER fix, stored):         {n_images_fixed}")
    print()
    assert n_unique_image_id_fixed == n_unique_source_refl, (
        "n_unique image_id after the fix should exactly equal "
        "n_unique source_refl"
    )
    assert n_images_fixed == n_unique_source_refl
    print(
        "CONFIRMED: n_images is now the number of unique physical frames "
        "(source_refl), not the number of unique (collision-prone) "
        "image_num values."
    )
    print()
    print(f"Wrote: {DST_METADATA}")


if __name__ == "__main__":
    main()
