"""Select 10 physical detector images for Kevin's small-data diagnostic.

Why source_refl (not image_id/image_num) is the correct sampling key
----------------------------------------------------------------------
In --mfx mode, one `*_integrated.refl` + its matching `*_integrated.expt`
is exactly one physical detector frame (one dxtbx experiment, one
single_file_indices value, one get_raw_data(0) call). `source_refl` is
the filename of that `.refl` file and therefore uniquely identifies the
physical frame.

`image_num`/`image_id`, by contrast, are derived from only the numeric
suffix of the filename (e.g. 01418), not the run prefix (e.g. r0269_).
The full dataset here merges MULTIPLE runs (r0269-r0289, excluding
r0275), and cctbx image numbering restarts independently per run. So the
same image_num can legitimately occur in several different runs, each a
physically different detector frame, but all colliding under the same
image_id in the merged metadata.

This is why an earlier attempt to sample 10 image_ids silently expanded
to 33 distinct source_refl/source_expt pairs -- each sampled image_id
collided with reflections from multiple runs. That selection is
SUPERSEDED and must not be used.

Sampling at the source_refl level guarantees exactly N unique physical
frames, with no run-collision inflation. This matches the documented
project convention (see notes/session_report_20260806.txt, "Bug 2 --
Filename reconstruction from image_num"): always identify a physical
frame by source_refl, never by image_num/image_id alone.

What this script does
----------------------
1. Loads the existing metadata.npy from the full shoebox dataset
   (read only).
2. Gets the population of unique source_refl values (one per physical
   detector frame).
3. Verifies that every source_refl maps to exactly one source_expt
   (bijection check) -- guards against the same silent-mismatch failure
   mode as Bug 2 above.
4. Samples 10 unique source_refl values without replacement using
   numpy.random.default_rng(42), uniformly at random (NOT by intensity,
   SNR, or any quality metric -- per Kevin's explicit request for a
   representative, unbiased sample).
5. Records per selected frame: source_refl, source_expt,
   n_reflections_in_file, image_num values present in that file, and
   (best-effort) the run number parsed from the source_refl filename.
6. Writes a NEW manifest to
   small_data_diagnostic/selected_sourcefiles_seed42_n10.json.

Safety
------
- Only reads metadata.npy from the existing full dataset. Never writes
  to, or modifies, the full dataset directory.
- Never modifies the old (superseded) selected_images_seed42_n10.json.
- Refuses to overwrite the new manifest if it already exists.
- Does not create shoeboxes, run preprocessing, run training, or
  invoke cctbx/DIALS in any way. This script only needs plain NumPy.

Run with (any Python environment with numpy; cctbx/DIALS NOT required):
    python select_sourcefiles_seed42_n10.py
"""

import json
import re
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE = Path(
    "/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx"
)

# Read-only input: the existing, already-built full shoebox dataset.
FULL_DATASET_DIR = BASE / "mfx_shoebox_allruns_269_289_no275_024_rg101"
FULL_METADATA_PATH = FULL_DATASET_DIR / "metadata.npy"

# New output manifest. Must not already exist (safety check below).
OUT_DIR = BASE / "small_data_diagnostic"
OUT_MANIFEST_PATH = OUT_DIR / "selected_sourcefiles_seed42_n10.json"

# The old, superseded manifest. Read-only reference only (not modified,
# not even opened by this script) -- named here only so it is obvious
# this script does not touch it.
SUPERSEDED_MANIFEST_PATH = OUT_DIR / "selected_images_seed42_n10.json"

N_SELECT = 10
SEED = 42

# Best-effort run-number parser for filenames such as:
#   r0269_idx-data_01418_integrated.refl
# Matches a leading "r" followed by digits, right at the start of the
# filename. If the convention does not match, run_number is recorded as
# None rather than guessed.
_RUN_PREFIX_RE = re.compile(r"^r(\d+)_")


def _parse_run_number(source_refl: str):
    """Best-effort extraction of the run number from a source_refl filename.

    Returns an int run number if the filename starts with the expected
    r<digits>_ prefix, otherwise None. Never raises.
    """
    match = _RUN_PREFIX_RE.match(source_refl)
    if match is None:
        return None
    return int(match.group(1))


def main():
    # -----------------------------------------------------------------
    # Safety check 0: refuse to overwrite an existing manifest.
    # -----------------------------------------------------------------
    if OUT_MANIFEST_PATH.exists():
        raise SystemExit(
            f"Refusing to overwrite existing manifest: {OUT_MANIFEST_PATH}\n"
            "Delete or rename it manually first if you intend to replace it."
        )

    if not FULL_METADATA_PATH.exists():
        raise SystemExit(f"metadata.npy not found: {FULL_METADATA_PATH}")

    # -----------------------------------------------------------------
    # Step 1: load the existing metadata.npy (read only).
    # -----------------------------------------------------------------
    print(f"Loading metadata (read-only): {FULL_METADATA_PATH}")
    metadata = np.load(FULL_METADATA_PATH, allow_pickle=True).item()

    for required_key in ("source_refl", "source_expt", "image_num"):
        if required_key not in metadata:
            raise KeyError(
                f"metadata.npy is missing required key: {required_key!r}"
            )

    source_refl_all = np.asarray(metadata["source_refl"])
    source_expt_all = np.asarray(metadata["source_expt"])
    image_num_all = np.asarray(metadata["image_num"])

    n_rows = len(source_refl_all)
    print(f"Loaded metadata: {n_rows} reflection rows")

    # -----------------------------------------------------------------
    # Step 2: population of unique source_refl values (one per physical
    # detector frame).
    # -----------------------------------------------------------------
    unique_refl = np.unique(source_refl_all)
    n_unique_refl = len(unique_refl)
    print(f"Unique source_refl files (physical frames): {n_unique_refl}")

    if n_unique_refl < N_SELECT:
        raise SystemExit(
            f"Only {n_unique_refl} unique source_refl files found; "
            f"cannot sample {N_SELECT} without replacement."
        )

    # -----------------------------------------------------------------
    # Step 3: verify source_refl -> source_expt is a strict bijection
    # (each source_refl maps to exactly one source_expt, and vice versa
    # within the selected set). This guards against the same silent
    # mismatch class documented as "Bug 2" in
    # notes/session_report_20260806.txt.
    # -----------------------------------------------------------------
    print("Verifying source_refl -> source_expt is one-to-one ...")
    refl_to_expt = {}
    for refl_name, expt_name in zip(
        source_refl_all.tolist(), source_expt_all.tolist()
    ):
        if refl_name in refl_to_expt:
            if refl_to_expt[refl_name] != expt_name:
                raise ValueError(
                    f"source_refl {refl_name!r} maps to multiple distinct "
                    f"source_expt values: {refl_to_expt[refl_name]!r} vs "
                    f"{expt_name!r}"
                )
        else:
            refl_to_expt[refl_name] = expt_name

    if len(refl_to_expt) != n_unique_refl:
        raise AssertionError(
            "Internal consistency error: refl_to_expt size "
            f"({len(refl_to_expt)}) does not match n_unique_refl "
            f"({n_unique_refl})"
        )
    print("OK: every source_refl maps to exactly one source_expt")

    # -----------------------------------------------------------------
    # Step 4: reproducible uniform random sample of 10 unique
    # source_refl values, without replacement. Uniform over physical
    # frames -- NOT weighted by intensity, SNR, or any quality metric,
    # per Kevin's explicit request for a representative random sample.
    # -----------------------------------------------------------------
    rng = np.random.default_rng(SEED)
    sorted_unique_refl = np.sort(unique_refl)  # deterministic ordering
    selected_idx = rng.choice(
        len(sorted_unique_refl), size=N_SELECT, replace=False
    )
    selected_refl = sorted(sorted_unique_refl[selected_idx].tolist())

    print(f"Selected {N_SELECT} source_refl files (seed={SEED}):")
    for name in selected_refl:
        print(f"  {name}")

    # -----------------------------------------------------------------
    # Step 5: record per-frame details for the manifest.
    # -----------------------------------------------------------------
    manifest_entries = []
    for refl_name in selected_refl:
        row_mask = source_refl_all == refl_name
        row_indices = np.flatnonzero(row_mask)
        n_reflections_in_file = int(row_indices.size)
        image_num_values = sorted(set(image_num_all[row_indices].tolist()))
        expt_name = refl_to_expt[refl_name]
        run_number = _parse_run_number(refl_name)

        manifest_entries.append(
            {
                "source_refl": refl_name,
                "source_expt": expt_name,
                "n_reflections_in_file": n_reflections_in_file,
                "image_num": image_num_values,
                "run_number": run_number,
            }
        )

    # -----------------------------------------------------------------
    # Final safety assertions before writing anything to disk.
    # -----------------------------------------------------------------
    assert len(manifest_entries) == N_SELECT, (
        f"expected {N_SELECT} manifest entries, got {len(manifest_entries)}"
    )
    unique_entries_refl = {e["source_refl"] for e in manifest_entries}
    unique_entries_expt = {e["source_expt"] for e in manifest_entries}
    assert len(unique_entries_refl) == N_SELECT, (
        "duplicate source_refl values detected in final manifest"
    )
    assert len(unique_entries_expt) == N_SELECT, (
        "duplicate source_expt values detected in final manifest"
    )

    manifest = {
        "description": (
            "10 uniformly randomly selected physical detector frames "
            "(source_refl/source_expt pairs), sampled from the unique "
            "source_refl population of the full shoebox dataset. "
            "Supersedes the image_id-based selected_images_seed42_n10.json, "
            "which incorrectly expanded to 33 physical frames due to "
            "image_num/image_id collisions across runs."
        ),
        "seed": SEED,
        "n_selected": N_SELECT,
        "n_unique_source_refl_population": n_unique_refl,
        "sampling_method": (
            "numpy.random.default_rng(42).choice(n_population, size=10, "
            "replace=False) over sorted(unique(source_refl))"
        ),
        "source_metadata": str(FULL_METADATA_PATH),
        "selected": manifest_entries,
    }

    # -----------------------------------------------------------------
    # Step 6: write the new manifest. OUT_DIR may be created if needed;
    # this is a NEW path under small_data_diagnostic/, not the existing
    # full dataset.
    # -----------------------------------------------------------------
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_MANIFEST_PATH.write_text(json.dumps(manifest, indent=2))
    print(f"\nWrote manifest: {OUT_MANIFEST_PATH}")
    print(f"Entries: {len(manifest_entries)}")
    print(
        "Reminder: this script never read or modified "
        f"{SUPERSEDED_MANIFEST_PATH} and never touched the full dataset "
        f"directory {FULL_DATASET_DIR}."
    )


if __name__ == "__main__":
    main()
