"""Unit test for the CORRECTED make_shoeboxes.py::_add_image_id_metadata.

Wilson-BG-collision fix (Kevin's clarification): image_id itself is now
assigned once, during preprocessing, as a dense sequential id over
unique source_refl (one id per physical detector frame) when
source_refl is present (MFX data), instead of over image_num (which can
collide across runs). This test confirms that fix directly on image_id
-- there is no longer a separate physical_frame_id column.

Tests the function in isolation by extracting its source via AST/exec
rather than importing make_shoeboxes.py directly, since that module
has hard module-level dependencies on dials/dxtbx/cctbx that are not
available in this environment (and are irrelevant to this pure-NumPy
metadata function).

Run with:
    python test_fix_image_id_metadata.py
"""

import ast
import shutil
import tempfile
from pathlib import Path

import numpy as np

REPO = Path("/sdf/home/t/thaoh/s3df_practice/integrator")
MAKE_SHOEBOXES_PATH = REPO / "src/integrator/cli/make_shoeboxes.py"


def _extract_function_source(file_path: Path, func_name: str) -> str:
    """Extract one top-level function's source code via the ast module."""
    source = file_path.read_text()
    tree = ast.parse(source)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == func_name:
            return ast.get_source_segment(source, node)
    raise ValueError(f"function {func_name!r} not found in {file_path}")


def _load_function(file_path: Path, func_name: str):
    """Exec just the target function's source in a minimal namespace."""
    src = _extract_function_source(file_path, func_name)
    namespace = {"np": np, "Path": Path}
    exec(compile(src, str(file_path), "exec"), namespace)
    return namespace[func_name]


def _assert_no_physical_frame_id_machinery():
    """Confirm _add_physical_frame_id_metadata no longer exists at all."""
    source = MAKE_SHOEBOXES_PATH.read_text()
    tree = ast.parse(source)
    fn_names = {
        node.name for node in tree.body if isinstance(node, ast.FunctionDef)
    }
    assert "_add_physical_frame_id_metadata" not in fn_names, (
        "_add_physical_frame_id_metadata should have been removed from "
        "make_shoeboxes.py (Option B replaces it with a corrected "
        "_add_image_id_metadata)."
    )
    assert "physical_frame_id" not in source, (
        "make_shoeboxes.py should contain no remaining references to "
        "physical_frame_id."
    )
    print(
        "CONFIRMED: no physical_frame_id machinery remains in "
        "make_shoeboxes.py"
    )


def main():
    _assert_no_physical_frame_id_machinery()

    add_image_id = _load_function(
        MAKE_SHOEBOXES_PATH, "_add_image_id_metadata"
    )

    tmp_dir = Path(tempfile.mkdtemp(prefix="metadata_test_"))
    try:
        # ── Test 1: MFX data (source_refl present) ──────────────────────────
        metadata_path = tmp_dir / "metadata.npy"

        # Synthetic metadata: 5 rows.
        #   rows 0,1 -> same image_num=1418 (collision candidate under the
        #               OLD behavior), but from two DIFFERENT source_refl
        #               files (r0271 vs r0284) -- i.e. two different
        #               physical detector frames
        #   rows 2,3 -> same source_refl as row 0 (same physical frame,
        #               multiple reflections per frame -- normal case)
        #   row 4    -> distinct image_num and source_refl
        metadata = {
            "image_num": np.array(
                [1418, 1418, 1418, 1418, 2203], dtype=np.float32
            ),
            "source_refl": np.array(
                [
                    "r0271_idx-data_01418_integrated.refl",
                    "r0284_idx-data_01418_integrated.refl",
                    "r0271_idx-data_01418_integrated.refl",
                    "r0271_idx-data_01418_integrated.refl",
                    "r0286_idx-data_02203_integrated.refl",
                ],
                dtype=object,
            ),
        }
        np.save(metadata_path, metadata)

        print(
            "=== Running CORRECTED _add_image_id_metadata on MFX data "
            "(source_refl present) ==="
        )
        add_image_id(metadata_path)
        after = np.load(metadata_path, allow_pickle=True).item()
        print(f"image_id = {after['image_id']}")
        print(f"n_images = {after['n_images']}")

        # 3 distinct source_refl values across the 5 rows -> n_images == 3.
        assert after["n_images"][0] == 3, (
            f"expected n_images == 3 (unique source_refl count), got "
            f"{after['n_images'][0]}"
        )

        # Rows 0, 2, 3 share source_refl "r0271_...01418..." -> same image_id.
        assert (
            after["image_id"][0]
            == after["image_id"][2]
            == after["image_id"][3]
        ), "rows 0, 2, 3 share source_refl and must share image_id"

        # Row 1 (r0284_idx-data_01418) shares image_num=1418 with rows
        # 0,2,3 but has a DIFFERENT source_refl -- it MUST get a
        # DIFFERENT image_id now (this is the actual fix).
        assert after["image_id"][1] != after["image_id"][0], (
            "r0271_idx-data_01418 and r0284_idx-data_01418 share "
            "image_num=1418 but are different physical frames -- they "
            "must now receive DIFFERENT image_ids"
        )
        print(
            "CONFIRMED: r0271_idx-data_01418 -> unique image_id "
            f"({after['image_id'][0]}), "
            "r0284_idx-data_01418 -> different image_id "
            f"({after['image_id'][1]})"
        )

        # Row 4 (distinct source_refl and image_num) must also be distinct.
        assert after["image_id"][4] not in (
            after["image_id"][0],
            after["image_id"][1],
        )

        # Each unique source_refl maps to exactly one image_id.
        source_refl = metadata["source_refl"]
        refl_to_ids = {}
        for refl, img_id in zip(
            source_refl.tolist(), after["image_id"].tolist()
        ):
            refl_to_ids.setdefault(refl, set()).add(img_id)
        for refl, ids in refl_to_ids.items():
            assert len(ids) == 1, (
                f"source_refl {refl!r} maps to multiple image_ids: {ids}"
            )
        print(
            "CONFIRMED: each unique source_refl maps to exactly one image_id"
        )

        # image_ids are dense/sequential 0..N-1.
        unique_ids = sorted(set(after["image_id"].tolist()))
        assert unique_ids == list(range(len(unique_ids))), (
            f"image_id values are not dense/sequential 0..N-1: {unique_ids}"
        )
        print(
            f"CONFIRMED: image_ids are dense/sequential 0..{len(unique_ids) - 1}"
        )

        print()
        print(
            "=== Test 2: non-MFX data (source_refl absent) -- existing "
            "image_num behavior must be unchanged ==="
        )
        metadata_path_2 = tmp_dir / "metadata_non_mfx.npy"
        metadata_non_mfx = {
            "image_num": np.array([10, 10, 20, 30, 30], dtype=np.float32),
        }
        np.save(metadata_path_2, metadata_non_mfx)
        add_image_id(metadata_path_2)
        after_non_mfx = np.load(metadata_path_2, allow_pickle=True).item()
        print(f"image_id = {after_non_mfx['image_id']}")
        print(f"n_images = {after_non_mfx['n_images']}")

        # 3 unique image_num values (10, 20, 30) -> n_images == 3.
        assert after_non_mfx["n_images"][0] == 3
        # Rows sharing image_num must share image_id (original behavior).
        assert after_non_mfx["image_id"][0] == after_non_mfx["image_id"][1]
        assert after_non_mfx["image_id"][3] == after_non_mfx["image_id"][4]
        assert after_non_mfx["image_id"][2] not in (
            after_non_mfx["image_id"][0],
            after_non_mfx["image_id"][3],
        )
        print(
            "CONFIRMED: non-MFX (no source_refl) data preserves the "
            "existing image_num-based image_id behavior unchanged"
        )

        print()
        print("ALL TESTS PASSED")

    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
