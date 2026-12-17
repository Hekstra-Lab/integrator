"""Per-image Wilson B/G initialization from cctbx summation intensities.

Fits one (B, G) pair per group via ordinary least squares on the Wilson
plot linearization:

    log(I) = log(G) - B / (2 * d^2)
    y = a + m*x    where  x = 1/d^2,  y = log(I)
    B = -2 * m
    G = exp(a)

The result is cached as chunk_dir/<out_fname> and loaded by
MonochromaticWilsonLoss to initialize per-group nn.Embedding weights.

Wilson-BG-collision controlled experiment
------------------------------------------
This module supports TWO grouping modes, selected by
loss.args.wilson_bg_init in the YAML config:

  wilson_bg_init: "cctbx"            (DEFAULT, Control A, UNCHANGED
                                       production behavior)
      group_by      = "image_id"
      n_groups_key  = "n_images"
      out_fname     = "wilson_bg_running_sums.npy"

      image_id is derived from image_num (the .expt JSON's
      single_file_indices value), which is a per-run-local integer with
      no run identity encoded in it. The SAME image_id can therefore be
      shared by multiple physically distinct detector frames originating
      from different runs ("collisions"). This mode pools reflections
      from colliding frames into one shared OLS fit per image_id -- this
      is the EXISTING, UNCHANGED production behavior.

  wilson_bg_init: "cctbx_by_frame"   (NEW, Control B, corrected)
      group_by      = "physical_frame_id"
      n_groups_key  = "n_physical_frames"
      out_fname     = "wilson_bg_running_sums_by_frame.npy"

      physical_frame_id is derived from source_refl (the exact .refl
      filename), which is a true 1:1 identifier for one physical
      detector frame regardless of which run produced it. This mode
      fits one independent (B, G) per physical frame, eliminating the
      cross-run pooling described above.

Calling fit_wilson_bg_from_chunks(cfg) with no extra kwargs (as
train.py's existing call site does) auto-selects the grouping mode
purely from cfg["loss"]["args"]["wilson_bg_init"] -- "cctbx" takes the
exact same code path as before this feature was added, with identical
output. "cctbx_by_frame" is a brand-new string value that did not exist
in any production config before this change, so no existing config can
accidentally trigger Control B behavior.

group_by / n_groups_key / out_fname can also be set explicitly (e.g. for
scripts/tests that want to force a specific mode regardless of
wilson_bg_init), overriding the auto-detected defaults.
"""

import logging
from pathlib import Path

import numpy as np
import yaml

logger = logging.getLogger(__name__)

# Fallback values used for groups with too few reflections or invalid fits.
# These are NOT controlled by init_log_B / init_log_G in the YAML — those
# govern the scalar init path (wilson_bg_init: null).
GLOBAL_B: float = 20.0
GLOBAL_G: float = 1000.0
MIN_REFLECTIONS: int = 10

# Grouping-mode presets. "cctbx" is the EXISTING, UNCHANGED production
# mode (Control A). "cctbx_by_frame" is the NEW mode (Control B).
_GROUPING_PRESETS = {
    "cctbx": {
        "group_by": "image_id",
        "n_groups_key": "n_images",
        "out_fname": "wilson_bg_running_sums.npy",
    },
    "cctbx_by_frame": {
        "group_by": "physical_frame_id",
        "n_groups_key": "n_physical_frames",
        "out_fname": "wilson_bg_running_sums_by_frame.npy",
    },
}


def fit_wilson_bg_from_chunks(
    cfg: dict,
    *,
    force: bool = False,
    group_by: str | None = None,
    n_groups_key: str | None = None,
    out_fname: str | None = None,
) -> None:
    """Fit per-group Wilson B and G from cctbx summation intensities.

    Reads chunk metadata.npz files, accumulates running sums for OLS across
    all chunks (vectorized per chunk with np.add.at), solves the regression
    for all groups simultaneously, and saves the result.

    Only runs when ALL of:
      - loss.name == "monochromatic_wilson"
      - loss.args.image_level_wilson == True
      - loss.args.wilson_bg_init in ("cctbx", "cctbx_by_frame")

    The grouping mode (which metadata column to group by, which manifest
    key holds the group count, and which output filename to use) is
    auto-selected from loss.args.wilson_bg_init via _GROUPING_PRESETS,
    unless explicitly overridden by the group_by/n_groups_key/out_fname
    keyword arguments.

    IMPORTANT: calling this function with no keyword arguments (as
    train.py's existing call site does: fit_wilson_bg_from_chunks(cfg))
    reproduces the EXACT existing production behavior whenever
    wilson_bg_init == "cctbx" (Control A) -- no call-site changes are
    required anywhere in the codebase for Control A to keep working
    exactly as before.

    The result is cached; subsequent calls with force=False are no-ops.

    Args:
        cfg:          Full YAML config dict.
        force:        Recompute even if the output file already exists.
        group_by:     Metadata column to group reflections by. If None,
                      auto-selected from loss.args.wilson_bg_init via
                      _GROUPING_PRESETS.
        n_groups_key: manifest.yaml key holding the number of groups. If
                      None, auto-selected alongside group_by.
        out_fname:    Output .npy filename within chunk_dir. If None,
                      auto-selected alongside group_by.
    """
    from integrator.utils.factory_utils import _get_data_dir

    # ── Early-return for configs that don't request a cctbx-derived init ────
    loss_name = cfg.get("loss", {}).get("name", "")
    if loss_name != "monochromatic_wilson":
        return
    loss_args = cfg.get("loss", {}).get("args", {})
    if not loss_args.get("image_level_wilson", False):
        return

    wilson_bg_init = loss_args.get("wilson_bg_init")
    if wilson_bg_init not in _GROUPING_PRESETS:
        return

    # ── Resolve grouping mode (auto from wilson_bg_init, unless the
    # caller explicitly overrode one or more of the three settings) ──────────
    preset = _GROUPING_PRESETS[wilson_bg_init]
    if group_by is None:
        group_by = preset["group_by"]
    if n_groups_key is None:
        n_groups_key = preset["n_groups_key"]
    if out_fname is None:
        out_fname = preset["out_fname"]

    chunk_dir = Path(_get_data_dir(cfg))
    out_path = chunk_dir / out_fname

    if out_path.exists() and not force:
        logger.info(
            "fit_wilson_bg_from_chunks: %s already exists, skipping.",
            out_path,
        )
        return

    # ── Read n_groups from manifest.yaml ─────────────────────────────────────
    manifest_path = chunk_dir / "manifest.yaml"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"No manifest.yaml found in {chunk_dir}.\n"
            "Run  integrator.preprocess  first."
        )
    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    if manifest.get(n_groups_key) is None:
        raise RuntimeError(
            f"manifest.yaml at {manifest_path} does not have a value for "
            f"'{n_groups_key}' (wilson_bg_init={wilson_bg_init!r}, "
            f"group_by={group_by!r}).\n"
            "For wilson_bg_init='cctbx_by_frame', this means the chunk_dir "
            "was not built from a metadata.npy that was first augmented "
            "with physical_frame_id/n_physical_frames (see "
            "scripts/wilson_bg_experiment/"
            "augment_metadata_with_physical_frame_id.py)."
        )
    n_groups = int(manifest[n_groups_key])

    # ── Verify intensity column is present ───────────────────────────────────
    intensity_col = "intensity.sum.value"
    numeric_cols = manifest.get("numeric_columns", [])
    if isinstance(numeric_cols, dict):
        numeric_cols = list(numeric_cols.keys())
    if intensity_col not in numeric_cols:
        raise RuntimeError(
            f"Column '{intensity_col}' not found in manifest numeric_columns: "
            f"{numeric_cols}.\n"
            "Re-run integrator.preprocess with intensity.sum.value kept as a "
            "numeric column (add it to the --numeric-columns list)."
        )
    if group_by not in numeric_cols:
        raise RuntimeError(
            f"Grouping column '{group_by}' not found in manifest "
            f"numeric_columns: {numeric_cols}.\n"
            f"(wilson_bg_init={wilson_bg_init!r} requires '{group_by}' to be "
            "present in the chunk metadata.npz -- for "
            "wilson_bg_init='cctbx_by_frame' this means physical_frame_id "
            "must have been added to the source metadata.npy BEFORE "
            "running integrator.preprocess.)"
        )

    # ── Pre-allocate running sum arrays (float64 for numerical precision) ────
    count = np.zeros(n_groups, dtype=np.float64)
    sum_x = np.zeros(n_groups, dtype=np.float64)
    sum_y = np.zeros(n_groups, dtype=np.float64)
    sum_x2 = np.zeros(n_groups, dtype=np.float64)
    sum_xy = np.zeros(n_groups, dtype=np.float64)

    # ── Scan chunks ──────────────────────────────────────────────────────────
    n_chunks_processed = 0
    for chunk_path in sorted(chunk_dir.glob("chunk_*")):
        meta_path = chunk_path / "metadata.npz"
        if not meta_path.exists():
            continue

        meta = np.load(meta_path, allow_pickle=False)

        group_id = meta[group_by].astype(np.int64)
        d = meta["d"].astype(np.float64)
        I = meta[intensity_col].astype(np.float64)

        # Vectorized validity filter — identical for both grouping modes.
        valid = np.isfinite(d) & np.isfinite(I) & (d > 0.0) & (I > 0.0)
        group_id = group_id[valid]
        d = d[valid]
        I = I[valid]

        if len(d) == 0:
            continue

        # Wilson linearization
        x = 1.0 / (d**2)
        y = np.log(I)

        # Accumulate running sums — np.add.at handles repeated group ids
        # within a chunk without buffering (unlike +=).
        np.add.at(count, group_id, 1.0)
        np.add.at(sum_x, group_id, x)
        np.add.at(sum_y, group_id, y)
        np.add.at(sum_x2, group_id, x * x)
        np.add.at(sum_xy, group_id, x * y)

        n_chunks_processed += 1

    logger.info(
        "fit_wilson_bg_from_chunks: scanned %d chunks for %d groups "
        "(group_by=%s)",
        n_chunks_processed,
        n_groups,
        group_by,
    )

    # ── Batch OLS for all groups simultaneously — IDENTICAL math for both
    # grouping modes; only the group_id values and n_groups differ ──────────
    denom = count * sum_x2 - sum_x**2
    valid_fit = (count >= MIN_REFLECTIONS) & (denom != 0.0)
    safe_denom = np.where(denom != 0.0, denom, 1.0)
    safe_count = np.where(count > 0.0, count, 1.0)

    m = np.where(
        valid_fit,
        (count * sum_xy - sum_x * sum_y) / safe_denom,
        0.0,
    )
    a = np.where(
        valid_fit,
        (sum_y - m * sum_x) / safe_count,
        0.0,
    )

    B_array = np.where(valid_fit, -2.0 * m, GLOBAL_B)
    G_array = np.where(valid_fit, np.exp(np.clip(a, -20.0, 20.0)), GLOBAL_G)

    # Fallback any non-finite or non-positive result to globals.
    # B > 0 check is intentional: the fitted Wilson B parameter is required
    # to be positive for this fixed-prior experiment.
    B_array = np.where(
        np.isfinite(B_array) & (B_array > 0.0), B_array, GLOBAL_B
    )
    G_array = np.where(
        np.isfinite(G_array) & (G_array > 0.0), G_array, GLOBAL_G
    )

    n_fallback = int((~valid_fit).sum())
    logger.info(
        "fit_wilson_bg_from_chunks: %d/%d groups used fallback "
        "(B=%.1f, G=%.1f)",
        n_fallback,
        n_groups,
        GLOBAL_B,
        GLOBAL_G,
    )
    logger.info(
        "B: min=%.3f  median=%.3f  max=%.3f",
        float(B_array.min()),
        float(np.median(B_array)),
        float(B_array.max()),
    )
    logger.info(
        "G: min=%.3f  median=%.3f  max=%.3f",
        float(G_array.min()),
        float(np.median(G_array)),
        float(G_array.max()),
    )

    # ── Save ──────────────────────────────────────────────────────────────────
    # NOTE: the payload key is intentionally still named "n_images" for
    # structural compatibility with MonochromaticWilsonLoss's existing
    # loader (which only checks len(B_array)/len(G_array) against its own
    # self.n_images attribute — the value stored under this key in the
    # payload itself is cosmetic/informational and is never read back by
    # the loss). This keeps the payload schema identical for both grouping
    # modes, avoiding any special-casing in monochromatic_wilson_loss.py.
    payload = {
        "B_array": B_array.astype(np.float32),
        "G_array": G_array.astype(np.float32),
        "n_images": n_groups,
    }
    np.save(out_path, payload)
    logger.info(
        "fit_wilson_bg_from_chunks: saved %s (group_by=%s, n_groups=%d)",
        out_path,
        group_by,
        n_groups,
    )
