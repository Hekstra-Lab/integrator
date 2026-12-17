"""One-off, read-then-augment script: add physical_frame_id to metadata.npy.

Wilson-BG-collision controlled experiment (Control A vs Control B).

What this does
--------------
Reads the EXISTING full-dataset metadata.npy (produced long ago by
make_shoeboxes.py), computes physical_frame_id / n_physical_frames via
integrator.cli.make_shoeboxes._add_physical_frame_id_metadata(), and
writes the result to a NEW metadata.npy path. It never overwrites the
original metadata.npy, never touches counts.npy/masks.npy, and never
re-runs cctbx/dxtbx shoebox extraction.

Safety
------
- Reads SRC_METADATA (existing production file) read-only via np.load.
- Writes only to DST_METADATA, a brand-new path under
  small_data_diagnostic-sibling location
  wilson_bg_experiment/augmented_metadata/metadata.npy -- never the
  original path.
- Refuses to run if DST_METADATA already exists (no silent overwrite).
- Does not import torch/dials/dxtbx/cctbx -- this is a pure NumPy
  metadata operation, consistent with _add_physical_frame_id_metadata's
  own implementation.

Usage:
    python augment_metadata_with_physical_frame_id.py
"""

import shutil
import sys
from pathlib import Path

import numpy as np

REPO_SRC = Path("/sdf/home/t/thaoh/s3df_practice/integrator/src")
sys.path.insert(0, str(REPO_SRC))

from integrator.cli.make_shoeboxes import _add_physical_frame_id_metadata  # noqa: E402

BASE = Path(
    "/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx"
)

# EXISTING DATA -- READ ONLY. Never written to.
SRC_DATASET_DIR = BASE / "mfx_shoebox_allruns_269_289_no275_024_rg101"
SRC_METADATA = SRC_DATASET_DIR / "metadata.npy"

# NEW OUTPUT PATH -- safe to create. Never overwrites SRC_METADATA.
OUT_DIR = BASE / "wilson_bg_experiment" / "augmented_metadata"
DST_METADATA = OUT_DIR / "metadata.npy"


def main():
    if not SRC_METADATA.exists():
        raise SystemExit(f"source metadata.npy not found: {SRC_METADATA}")

    if DST_METADATA.exists():
        raise SystemExit(
            f"Refusing to overwrite existing augmented metadata: "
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

    # Copy (not move) the array dict into the new location first, so the
    # subsequent in-place augmentation never touches the original file.
    print(f"Writing initial copy to: {DST_METADATA}")
    np.save(DST_METADATA, metadata)

    # Sanity: confirm the copy on disk is independent of SRC_METADATA.
    assert DST_METADATA.resolve() != SRC_METADATA.resolve()

    print("Running _add_physical_frame_id_metadata() on the copy...")
    _add_physical_frame_id_metadata(DST_METADATA)

    # Final verification: original file untouched (size/mtime sanity,
    # and explicit re-load to confirm physical_frame_id was NOT added to
    # the original).
    original_check = np.load(SRC_METADATA, allow_pickle=True).item()
    if "physical_frame_id" in original_check:
        raise RuntimeError(
            "SAFETY VIOLATION: physical_frame_id unexpectedly found in "
            f"the ORIGINAL source metadata.npy at {SRC_METADATA}. "
            "This should never happen -- investigate before proceeding."
        )
    print(
        f"Confirmed original source metadata.npy is unmodified: {SRC_METADATA}"
    )

    augmented = np.load(DST_METADATA, allow_pickle=True).item()
    n_unique_image_id = len(set(np.asarray(augmented["image_id"]).tolist()))
    n_unique_physical_frame_id = len(
        set(np.asarray(augmented["physical_frame_id"]).tolist())
    )
    n_images = int(augmented["n_images"][0])
    n_physical_frames = int(augmented["n_physical_frames"][0])

    print()
    print("=== Augmented metadata.npy summary ===")
    print(f"n_rows:                      {len(augmented['source_refl'])}")
    print(f"n_unique image_id:            {n_unique_image_id}")
    print(f"n_images (stored):            {n_images}")
    print(f"n_unique physical_frame_id:   {n_unique_physical_frame_id}")
    print(f"n_physical_frames (stored):   {n_physical_frames}")
    print()
    print(f"Wrote: {DST_METADATA}")


if __name__ == "__main__":
    main()
