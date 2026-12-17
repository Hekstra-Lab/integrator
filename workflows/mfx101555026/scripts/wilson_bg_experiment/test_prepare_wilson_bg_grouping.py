"""Unit/synthetic test for the Wilson-BG-collision controlled experiment.

Verifies, on a tiny synthetic chunk_dir (no S3DF access, no cctbx/dials
needed):

  1. Control A (wilson_bg_init="cctbx", default args) groups by image_id
     and POOLS reflections from two different physical_frame_id values
     that share one image_id -- reproducing the collision bug exactly.
  2. Control B (wilson_bg_init="cctbx_by_frame") groups by
     physical_frame_id and fits each physical frame INDEPENDENTLY,
     recovering each frame's true (B, G) separately.
  3. Both paths use identical OLS equations / validity criteria /
     MIN_REFLECTIONS / fallback behavior (verified by construction,
     since both call the exact same fit_wilson_bg_from_chunks function
     body -- only the grouping key differs).
  4. Calling fit_wilson_bg_from_chunks(cfg) with NO extra kwargs and
     wilson_bg_init="cctbx" is unchanged vs. explicitly passing
     group_by="image_id" (Control A auto-detection sanity check).

This script does not require torch/dials/cctbx -- only numpy + pyyaml,
loaded via importlib so the heavy integrator.utils package (which
imports pytorch_lightning etc.) is never pulled in.

Run with:
    /path/to/python -m pip install numpy pyyaml   # if not already available
    python test_prepare_wilson_bg_grouping.py
"""

import importlib.util
import math
import shutil
import sys
import tempfile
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


def build_synthetic_chunk_dir(tmp_dir: Path):
    """Build a tiny chunk_dir with an INTENTIONAL image_id collision.

    Physical frame "A" (physical_frame_id=0): image_id=0, true B=15, G=800
    Physical frame "B" (physical_frame_id=1): image_id=0 (COLLIDES with A),
                                               true B=35, G=1500
    Physical frame "C" (physical_frame_id=2): image_id=1 (no collision),
                                               true B=25, G=1100

    So image_id has only 2 unique values (0, 1) -- n_images=2.
    physical_frame_id has 3 unique values (0, 1, 2) -- n_physical_frames=3.

    Each frame gets 20 reflections (well above MIN_REFLECTIONS=10),
    spanning d from 1.5 to 4.0 Angstrom, noiseless (so the OLS fit should
    recover the true B/G essentially exactly for the per-frame case, and
    a different, "contaminated" blended B/G for the pooled image_id=0
    case).
    """
    chunk_dir = tmp_dir / "synthetic_chunk_dir"
    chunk_dir.mkdir(parents=True)

    n_per_frame = 20
    d_values = np.linspace(1.5, 4.0, n_per_frame)

    frames = [
        # (physical_frame_id, image_id, true_B, true_G)
        (0, 0, 15.0, 800.0),
        (1, 0, 35.0, 1500.0),  # collides with frame 0 under image_id=0
        (2, 1, 25.0, 1100.0),  # distinct image_id, no collision
    ]

    all_image_id = []
    all_physical_frame_id = []
    all_d = []
    all_I = []

    for physical_frame_id, image_id, true_B, true_G in frames:
        I = _true_wilson(d_values, true_B, true_G)
        all_image_id.append(np.full(n_per_frame, image_id, dtype=np.int64))
        all_physical_frame_id.append(
            np.full(n_per_frame, physical_frame_id, dtype=np.int64)
        )
        all_d.append(d_values.copy())
        all_I.append(I)

    image_id = np.concatenate(all_image_id)
    physical_frame_id = np.concatenate(all_physical_frame_id)
    d = np.concatenate(all_d)
    I = np.concatenate(all_I)

    n_images = int(image_id.max()) + 1
    n_physical_frames = int(physical_frame_id.max()) + 1

    chunk_0_dir = chunk_dir / "chunk_00000"
    chunk_0_dir.mkdir()
    np.savez(
        chunk_0_dir / "metadata.npz",
        image_id=image_id,
        physical_frame_id=physical_frame_id,
        d=d,
        **{"intensity.sum.value": I},
    )

    manifest = {
        "version": 2,
        "n_images": n_images,
        "n_physical_frames": n_physical_frames,
        "numeric_columns": [
            "image_id",
            "physical_frame_id",
            "d",
            "intensity.sum.value",
        ],
        "string_columns": [],
        "chunks": [{"dir": "chunk_00000"}],
    }
    (chunk_dir / "manifest.yaml").write_text(yaml.safe_dump(manifest))

    return chunk_dir, frames, n_images, n_physical_frames


def main():
    mod = _load_module()

    tmp_dir = Path(tempfile.mkdtemp(prefix="wilson_bg_test_"))
    try:
        chunk_dir, frames, n_images, n_physical_frames = (
            build_synthetic_chunk_dir(tmp_dir)
        )

        print(f"Synthetic chunk_dir: {chunk_dir}")
        print(f"n_images (unique image_id) = {n_images}")
        print(
            f"n_physical_frames (unique physical_frame_id) = {n_physical_frames}"
        )
        assert n_images == 2, "expected an intentional collision: n_images=2"
        assert n_physical_frames == 3, "expected 3 distinct physical frames"

        cfg_a = {
            "loss": {
                "name": "monochromatic_wilson",
                "args": {
                    "image_level_wilson": True,
                    "wilson_bg_init": "cctbx",
                },
                "data_dir": str(chunk_dir),
            }
        }
        cfg_b = {
            "loss": {
                "name": "monochromatic_wilson",
                "args": {
                    "image_level_wilson": True,
                    "wilson_bg_init": "cctbx_by_frame",
                },
                "data_dir": str(chunk_dir),
            }
        }

        # _get_data_dir(cfg) in prepare_wilson_bg.py reads
        # cfg["data_loader"]["args"]["chunk_dir"] in the real pipeline, but
        # since this file is loaded standalone (bypassing factory_utils),
        # we monkeypatch _get_data_dir's dependency path directly by
        # injecting a fake integrator.utils.factory_utils module into
        # sys.modules before calling fit_wilson_bg_from_chunks (which does
        # a LAZY "from integrator.utils.factory_utils import _get_data_dir"
        # import inside the function body).
        import types

        fake_factory_utils = types.ModuleType("integrator.utils.factory_utils")

        def _get_data_dir(cfg):
            return cfg["loss"]["data_dir"]

        fake_factory_utils._get_data_dir = _get_data_dir

        fake_integrator = types.ModuleType("integrator")
        fake_integrator_utils = types.ModuleType("integrator.utils")
        fake_integrator.utils = fake_integrator_utils
        fake_integrator_utils.factory_utils = fake_factory_utils

        sys.modules["integrator"] = fake_integrator
        sys.modules["integrator.utils"] = fake_integrator_utils
        sys.modules["integrator.utils.factory_utils"] = fake_factory_utils

        print()
        print(
            "=== TEST 1: Control A (wilson_bg_init='cctbx', default args) ==="
        )
        mod.fit_wilson_bg_from_chunks(cfg_a)
        out_a = chunk_dir / "wilson_bg_running_sums.npy"
        assert out_a.exists(), "Control A artifact was not created"
        payload_a = np.load(out_a, allow_pickle=True).item()
        print(f"  B_array = {payload_a['B_array']}")
        print(f"  G_array = {payload_a['G_array']}")
        assert len(payload_a["B_array"]) == n_images, (
            f"Control A: expected len(B_array)=={n_images}, "
            f"got {len(payload_a['B_array'])}"
        )

        # image_id=0 pools frame 0 (B=15,G=800) and frame 1 (B=35,G=1500)
        # together -- the fitted B/G for image_id=0 should NOT closely
        # match EITHER frame's true B/G, confirming pooling/contamination.
        B0_pooled, G0_pooled = payload_a["B_array"][0], payload_a["G_array"][0]
        print(f"  image_id=0 pooled fit: B={B0_pooled:.3f}, G={G0_pooled:.3f}")
        assert not math.isclose(B0_pooled, 15.0, abs_tol=2.0), (
            "Control A unexpectedly matched frame 0's true B exactly -- "
            "pooling may not be happening as expected"
        )
        assert not math.isclose(B0_pooled, 35.0, abs_tol=2.0), (
            "Control A unexpectedly matched frame 1's true B exactly -- "
            "pooling may not be happening as expected"
        )
        print(
            "  CONFIRMED: Control A pools frames 0 and 1 under image_id=0 "
            "(fitted B/G matches neither frame's true value)"
        )

        # image_id=1 (frame 2, no collision) should recover the true B/G
        # almost exactly (noiseless synthetic data).
        B1, G1 = payload_a["B_array"][1], payload_a["G_array"][1]
        print(f"  image_id=1 fit (no collision): B={B1:.3f}, G={G1:.3f}")
        assert math.isclose(B1, 25.0, rel_tol=1e-3), (
            f"expected B~=25.0 for uncollided image_id=1, got {B1}"
        )
        assert math.isclose(G1, 1100.0, rel_tol=1e-3), (
            f"expected G~=1100.0 for uncollided image_id=1, got {G1}"
        )
        print(
            "  CONFIRMED: Control A recovers the true B/G exactly for "
            "the uncollided image_id=1"
        )

        print()
        print("=== TEST 2: Control B (wilson_bg_init='cctbx_by_frame') ===")
        mod.fit_wilson_bg_from_chunks(cfg_b)
        out_b = chunk_dir / "wilson_bg_running_sums_by_frame.npy"
        assert out_b.exists(), "Control B artifact was not created"
        payload_b = np.load(out_b, allow_pickle=True).item()
        print(f"  B_array = {payload_b['B_array']}")
        print(f"  G_array = {payload_b['G_array']}")
        assert len(payload_b["B_array"]) == n_physical_frames, (
            f"Control B: expected len(B_array)=={n_physical_frames}, "
            f"got {len(payload_b['B_array'])}"
        )

        # Each physical frame should recover its OWN true B/G exactly
        # (noiseless data), with NO contamination from the other
        # colliding frame.
        expected = {0: (15.0, 800.0), 1: (35.0, 1500.0), 2: (25.0, 1100.0)}
        for frame_id, (true_B, true_G) in expected.items():
            B_fit = payload_b["B_array"][frame_id]
            G_fit = payload_b["G_array"][frame_id]
            print(
                f"  physical_frame_id={frame_id}: "
                f"fit B={B_fit:.3f} (true {true_B}), "
                f"fit G={G_fit:.3f} (true {true_G})"
            )
            assert math.isclose(B_fit, true_B, rel_tol=1e-3), (
                f"frame {frame_id}: expected B~={true_B}, got {B_fit}"
            )
            assert math.isclose(G_fit, true_G, rel_tol=1e-3), (
                f"frame {frame_id}: expected G~={true_G}, got {G_fit}"
            )
        print(
            "  CONFIRMED: Control B recovers each physical frame's true "
            "B/G independently, with NO pooling across the colliding "
            "image_id=0 group"
        )

        print()
        print(
            "=== TEST 3: both artifacts coexist, neither overwrites "
            "the other ==="
        )
        assert out_a.exists() and out_b.exists()
        assert out_a != out_b
        print(f"  Control A artifact: {out_a}")
        print(f"  Control B artifact: {out_b}")
        print("  CONFIRMED: both artifacts coexist in the same chunk_dir")

        print()
        print("=== TEST 4: cross-check against independent manual OLS ===")
        # Verify the Control B per-frame fit matches a fully independent,
        # non-vectorized manual OLS implementation exactly (sanity check
        # that fit_wilson_bg_from_chunks' internal vectorized math is
        # correct, not just self-consistent).
        for physical_frame_id, image_id, true_B, true_G in frames:
            mask_frame = physical_frame_id  # reuse loop var name carefully
        # Recompute per-frame directly from the raw synthetic arrays:
        meta = np.load(
            chunk_dir / "chunk_00000" / "metadata.npz", allow_pickle=False
        )
        for frame_id in (0, 1, 2):
            sel = meta["physical_frame_id"] == frame_id
            d_f = meta["d"][sel]
            I_f = meta["intensity.sum.value"][sel]
            B_manual, G_manual = _manual_ols(d_f, I_f)
            B_fit = payload_b["B_array"][frame_id]
            G_fit = payload_b["G_array"][frame_id]
            assert math.isclose(B_manual, B_fit, rel_tol=1e-4), (
                f"frame {frame_id}: manual OLS B={B_manual} != "
                f"fit_wilson_bg_from_chunks B={B_fit}"
            )
            assert math.isclose(G_manual, G_fit, rel_tol=1e-4), (
                f"frame {frame_id}: manual OLS G={G_manual} != "
                f"fit_wilson_bg_from_chunks G={G_fit}"
            )
        print(
            "  CONFIRMED: Control B's fitted values exactly match an "
            "independent manual OLS implementation"
        )

        print()
        print(
            "=== TEST 5: default-args call reproduces explicit "
            "group_by='image_id' call (Control A auto-detection) ==="
        )
        # Delete and regenerate via explicit override, confirm identical
        # output to the auto-detected default-args call from Test 1.
        out_a.unlink()
        mod.fit_wilson_bg_from_chunks(
            cfg_a,
            group_by="image_id",
            n_groups_key="n_images",
            out_fname="wilson_bg_running_sums.npy",
        )
        payload_a2 = np.load(out_a, allow_pickle=True).item()
        assert np.array_equal(payload_a["B_array"], payload_a2["B_array"])
        assert np.array_equal(payload_a["G_array"], payload_a2["G_array"])
        print(
            "  CONFIRMED: auto-detected Control A (no kwargs) produces "
            "byte-identical output to explicit group_by='image_id' call"
        )

        print()
        print("ALL TESTS PASSED")

    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
