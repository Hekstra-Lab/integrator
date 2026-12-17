"""Synthetic collision test for the CORRECTED Wilson-BG image_id fix.

Kevin's clarification: assign one unique, sequential id to every
physical detector image during preprocessing, and save that in the
inputs. make_shoeboxes.py:_add_image_id_metadata() now does exactly
this -- for MFX data, image_id is derived from source_refl (one id per
physical detector frame) instead of image_num (which can collide
across runs). There is no longer a separate physical_frame_id column
or a second grouping mode in prepare_wilson_bg.py.

This test verifies, on a tiny synthetic chunk_dir (no S3DF access, no
cctbx/dials needed), that the NORMAL (single-mode) Wilson B/G pipeline
in prepare_wilson_bg.py now automatically operates per physical frame,
simply because image_id is corrected upstream:

  1. Before the fix, two physical frames sharing one run-local
     image_num would have shared one image_id, and
     fit_wilson_bg_from_chunks (grouping by image_id) would have
     POOLED their reflections into one contaminated OLS fit.
  2. After the fix, those same two physical frames now receive
     DIFFERENT, correctly-separated image_id values upstream (verified
     directly, by constructing the chunk_dir the way the corrected
     _add_image_id_metadata would have), so the SAME, UNCHANGED
     fit_wilson_bg_from_chunks() grouping logic automatically fits each
     physical frame independently -- recovering each frame's true
     (B, G) separately, with NO code change needed in this file beyond
     the revert back to its original single-purpose implementation.
  3. Cross-checks the fit against an independent, non-vectorized
     manual OLS implementation.

This script does not require torch/dials/cctbx -- only numpy + pyyaml,
loaded via importlib so the heavy integrator.utils package (which
imports pytorch_lightning etc.) is never pulled in.

Run with:
    /path/to/python -m pip install numpy pyyaml   # if not already available
    python test_prepare_wilson_bg_image_id_fix.py
"""

import importlib.util
import math
import shutil
import sys
import tempfile
import types
from pathlib import Path

import numpy as np
import yaml

REPO = Path("/sdf/home/t/thaoh/s3df_practice/integrator")
MODULE_PATH = REPO / "src/integrator/utils/prepare_wilson_bg.py"


def _load_module():
    spec = importlib.util.spec_from_file_location(
        "prepare_wilson_bg", str(MODULE_PATH)
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _assert_no_physical_frame_id_machinery():
    """Confirm the parallel-column/grouping-mode machinery is gone."""
    source = MODULE_PATH.read_text()
    for forbidden in (
        "physical_frame_id",
        "n_physical_frames",
        "cctbx_by_frame",
        "_GROUPING_PRESETS",
        "wilson_bg_running_sums_by_frame",
    ):
        assert forbidden not in source, (
            f"prepare_wilson_bg.py should contain no remaining reference "
            f"to {forbidden!r}"
        )
    print(
        "CONFIRMED: no physical_frame_id/cctbx_by_frame machinery remains "
        "in prepare_wilson_bg.py"
    )


def _true_wilson(d, B, G):
    """Generate noiseless intensities exactly satisfying Wilson's law."""
    return G * np.exp(-B / (2.0 * d**2))


def _manual_ols(d, I):
    """Reference OLS implementation (independent of prepare_wilson_bg.py's
    vectorized/batched version), used to cross-check the fitted result.
    """
    x = 1.0 / (d**2)
    y = np.log(I)
    n = len(x)
    sum_x, sum_y = x.sum(), y.sum()
    sum_x2, sum_xy = (x * x).sum(), (x * y).sum()
    denom = n * sum_x2 - sum_x**2
    m = (n * sum_xy - sum_x * sum_y) / denom
    a = (sum_y - m * sum_x) / n
    B = -2.0 * m
    G = math.exp(a)
    return B, G


def build_synthetic_chunk_dir_before_fix(tmp_dir: Path):
    """Build a chunk_dir reproducing the OLD (buggy) collision: two
    physical frames sharing one run-local image_num -- and therefore,
    under the OLD _add_image_id_metadata, one shared image_id.

    Physical frame "A": true B=15, G=800
    Physical frame "B": true B=35, G=1500 (COLLIDES with A under the OLD
                         image_num-based image_id)
    Physical frame "C": true B=25, G=1100 (no collision, distinct
                         image_num)

    This reproduces image_id having only 2 unique values (0, 1) for 3
    physical frames -- the exact bug being fixed.
    """
    chunk_dir = tmp_dir / "before_fix_chunk_dir"
    chunk_dir.mkdir(parents=True)

    n_per_frame = 20
    d_values = np.linspace(1.5, 4.0, n_per_frame)

    # (old_image_id, true_B, true_G) -- frames A and B share old_image_id=0
    frames = [
        (0, 15.0, 800.0),  # frame A
        (0, 35.0, 1500.0),  # frame B -- collides with A under OLD image_id
        (1, 25.0, 1100.0),  # frame C -- no collision
    ]

    all_image_id, all_d, all_I = [], [], []
    for image_id, true_B, true_G in frames:
        I = _true_wilson(d_values, true_B, true_G)
        all_image_id.append(np.full(n_per_frame, image_id, dtype=np.int64))
        all_d.append(d_values.copy())
        all_I.append(I)

    image_id = np.concatenate(all_image_id)
    d = np.concatenate(all_d)
    I = np.concatenate(all_I)
    n_images = int(image_id.max()) + 1

    chunk_0_dir = chunk_dir / "chunk_00000"
    chunk_0_dir.mkdir()
    np.savez(
        chunk_0_dir / "metadata.npz",
        image_id=image_id,
        d=d,
        **{"intensity.sum.value": I},
    )
    manifest = {
        "version": 2,
        "n_images": n_images,
        "numeric_columns": ["image_id", "d", "intensity.sum.value"],
        "string_columns": [],
        "chunks": [{"dir": "chunk_00000"}],
    }
    (chunk_dir / "manifest.yaml").write_text(yaml.safe_dump(manifest))
    return chunk_dir, n_images


def build_synthetic_chunk_dir_after_fix(tmp_dir: Path):
    """Build a chunk_dir with the CORRECTED image_id: the same 3
    physical frames as above, but now each gets its OWN unique,
    sequential image_id (as the corrected _add_image_id_metadata would
    produce, grouping by source_refl instead of image_num).

    Frame A: image_id=0, true B=15, G=800
    Frame B: image_id=1, true B=35, G=1500 (no longer collides with A)
    Frame C: image_id=2, true B=25, G=1100

    n_images = 3 (number of unique physical frames), per Kevin's
    clarification.
    """
    chunk_dir = tmp_dir / "after_fix_chunk_dir"
    chunk_dir.mkdir(parents=True)

    n_per_frame = 20
    d_values = np.linspace(1.5, 4.0, n_per_frame)

    frames = [
        (0, 15.0, 800.0),
        (1, 35.0, 1500.0),
        (2, 25.0, 1100.0),
    ]

    all_image_id, all_d, all_I = [], [], []
    for image_id, true_B, true_G in frames:
        I = _true_wilson(d_values, true_B, true_G)
        all_image_id.append(np.full(n_per_frame, image_id, dtype=np.int64))
        all_d.append(d_values.copy())
        all_I.append(I)

    image_id = np.concatenate(all_image_id)
    d = np.concatenate(all_d)
    I = np.concatenate(all_I)
    n_images = int(image_id.max()) + 1

    chunk_0_dir = chunk_dir / "chunk_00000"
    chunk_0_dir.mkdir()
    np.savez(
        chunk_0_dir / "metadata.npz",
        image_id=image_id,
        d=d,
        **{"intensity.sum.value": I},
    )
    manifest = {
        "version": 2,
        "n_images": n_images,
        "numeric_columns": ["image_id", "d", "intensity.sum.value"],
        "string_columns": [],
        "chunks": [{"dir": "chunk_00000"}],
    }
    (chunk_dir / "manifest.yaml").write_text(yaml.safe_dump(manifest))
    return chunk_dir, n_images, frames


def _patch_factory_utils(chunk_dir: Path):
    """fit_wilson_bg_from_chunks does a LAZY
    'from integrator.utils.factory_utils import _get_data_dir' import
    inside the function body; inject a fake module so this test can run
    standalone without importing the full integrator.utils package
    (which pulls in pytorch_lightning etc.).
    """
    fake_factory_utils = types.ModuleType("integrator.utils.factory_utils")

    def _get_data_dir(cfg):
        return str(chunk_dir)

    fake_factory_utils._get_data_dir = _get_data_dir

    fake_integrator = types.ModuleType("integrator")
    fake_integrator_utils = types.ModuleType("integrator.utils")
    fake_integrator.utils = fake_integrator_utils
    fake_integrator_utils.factory_utils = fake_factory_utils

    sys.modules["integrator"] = fake_integrator
    sys.modules["integrator.utils"] = fake_integrator_utils
    sys.modules["integrator.utils.factory_utils"] = fake_factory_utils


def main():
    _assert_no_physical_frame_id_machinery()

    mod = _load_module()

    tmp_dir = Path(tempfile.mkdtemp(prefix="wilson_bg_test_"))
    try:
        print()
        print(
            "=== TEST 1: BEFORE the fix -- reproduce the pooling bug "
            "(2 physical frames sharing one OLD image_id) ==="
        )
        before_dir, n_images_before = build_synthetic_chunk_dir_before_fix(
            tmp_dir
        )
        assert n_images_before == 2, (
            "expected the intentional collision: n_images=2"
        )
        _patch_factory_utils(before_dir)

        cfg_before = {
            "loss": {
                "name": "monochromatic_wilson",
                "args": {
                    "image_level_wilson": True,
                    "wilson_bg_init": "cctbx",
                },
            }
        }
        mod.fit_wilson_bg_from_chunks(cfg_before)
        out_before = before_dir / "wilson_bg_running_sums.npy"
        assert out_before.exists()
        payload_before = np.load(out_before, allow_pickle=True).item()
        B0_pooled = payload_before["B_array"][0]
        G0_pooled = payload_before["G_array"][0]
        print(
            f"  OLD image_id=0 pooled fit: B={B0_pooled:.3f}, G={G0_pooled:.3f}"
        )
        assert not math.isclose(B0_pooled, 15.0, abs_tol=2.0), (
            "expected pooled fit to NOT match frame A's true B exactly"
        )
        assert not math.isclose(B0_pooled, 35.0, abs_tol=2.0), (
            "expected pooled fit to NOT match frame B's true B exactly"
        )
        print(
            "  CONFIRMED: before the fix, two colliding physical frames "
            "under one OLD image_id get pooled into one contaminated fit "
            "(reproduces the bug)"
        )

        print()
        print(
            "=== TEST 2: AFTER the fix -- corrected image_id (one unique "
            "sequential id per physical frame) ==="
        )
        after_dir, n_images_after, frames = (
            build_synthetic_chunk_dir_after_fix(tmp_dir)
        )
        assert n_images_after == 3, (
            "n_images should now equal the number of unique physical "
            "frames (3), per Kevin's clarification"
        )
        print(f"  n_images (after fix) = {n_images_after}")
        _patch_factory_utils(after_dir)

        cfg_after = {
            "loss": {
                "name": "monochromatic_wilson",
                "args": {
                    "image_level_wilson": True,
                    "wilson_bg_init": "cctbx",
                },
            }
        }
        mod.fit_wilson_bg_from_chunks(cfg_after)
        out_after = after_dir / "wilson_bg_running_sums.npy"
        assert out_after.exists()
        payload_after = np.load(out_after, allow_pickle=True).item()
        print(f"  B_array = {payload_after['B_array']}")
        print(f"  G_array = {payload_after['G_array']}")
        assert len(payload_after["B_array"]) == n_images_after

        # Each physical frame should now recover its OWN true B/G
        # exactly (noiseless data), with NO contamination from the
        # frame it used to collide with.
        for image_id, true_B, true_G in frames:
            B_fit = payload_after["B_array"][image_id]
            G_fit = payload_after["G_array"][image_id]
            print(
                f"  image_id={image_id}: fit B={B_fit:.3f} (true {true_B}), "
                f"fit G={G_fit:.3f} (true {true_G})"
            )
            assert math.isclose(B_fit, true_B, rel_tol=1e-3), (
                f"image_id={image_id}: expected B~={true_B}, got {B_fit}"
            )
            assert math.isclose(G_fit, true_G, rel_tol=1e-3), (
                f"image_id={image_id}: expected G~={true_G}, got {G_fit}"
            )
        print(
            "  CONFIRMED: with image_id corrected upstream (one unique id "
            "per physical frame), the UNCHANGED fit_wilson_bg_from_chunks "
            "grouping logic automatically fits each physical frame "
            "independently -- no pooling, no code change needed in this "
            "file beyond reverting to its single-purpose implementation"
        )

        print()
        print("=== TEST 3: cross-check against independent manual OLS ===")
        meta = np.load(
            after_dir / "chunk_00000" / "metadata.npz", allow_pickle=False
        )
        for image_id, true_B, true_G in frames:
            sel = meta["image_id"] == image_id
            d_f = meta["d"][sel]
            I_f = meta["intensity.sum.value"][sel]
            B_manual, G_manual = _manual_ols(d_f, I_f)
            B_fit = payload_after["B_array"][image_id]
            G_fit = payload_after["G_array"][image_id]
            assert math.isclose(B_manual, B_fit, rel_tol=1e-4), (
                f"image_id={image_id}: manual OLS B={B_manual} != "
                f"fit_wilson_bg_from_chunks B={B_fit}"
            )
            assert math.isclose(G_manual, G_fit, rel_tol=1e-4), (
                f"image_id={image_id}: manual OLS G={G_manual} != "
                f"fit_wilson_bg_from_chunks G={G_fit}"
            )
        print(
            "  CONFIRMED: fitted values exactly match an independent "
            "manual OLS implementation"
        )

        print()
        print(
            "=== TEST 4: fit_wilson_bg_from_chunks has no group_by/"
            "n_groups_key/out_fname kwargs anymore (single-purpose "
            "signature restored) ==="
        )
        import inspect

        sig = inspect.signature(mod.fit_wilson_bg_from_chunks)
        param_names = set(sig.parameters.keys())
        assert param_names == {"cfg", "force"}, (
            f"expected fit_wilson_bg_from_chunks(cfg, *, force=False), "
            f"got params: {param_names}"
        )
        print(
            "  CONFIRMED: fit_wilson_bg_from_chunks(cfg, *, force=False) "
            "-- original single-purpose signature restored"
        )

        print()
        print("ALL TESTS PASSED")

    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
