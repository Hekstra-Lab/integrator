"""Unit test for make_shoeboxes.py::_add_physical_frame_id_metadata.

Tests the function in isolation by extracting its source via AST/exec
rather than importing make_shoeboxes.py directly, since that module
has hard module-level dependencies on dials/dxtbx/cctbx that are not
available in this environment (and are irrelevant to this pure-NumPy
metadata function).

Run with:
    python test_add_physical_frame_id_metadata.py
"""

import ast
import shutil
import tempfile
import textwrap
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


def main():
    add_image_id = _load_function(
        MAKE_SHOEBOXES_PATH, "_add_image_id_metadata"
    )
    add_physical_frame_id = _load_function(
        MAKE_SHOEBOXES_PATH, "_add_physical_frame_id_metadata"
    )

    tmp_dir = Path(tempfile.mkdtemp(prefix="metadata_test_"))
    try:
        metadata_path = tmp_dir / "metadata.npy"

        # Synthetic metadata: 5 rows.
        #   rows 0,1 -> same image_num=1418 (collision candidate), but from
        #               two DIFFERENT source_refl files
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

        print("=== Running _add_image_id_metadata (existing, unchanged) ===")
        add_image_id(metadata_path)
        after_image_id = np.load(metadata_path, allow_pickle=True).item()
        print(f"image_id = {after_image_id['image_id']}")
        print(f"n_images = {after_image_id['n_images']}")

        # image_num has only 2 unique values (1418, 2203) across these 5
        # rows -> n_images should be 2, and rows 0-3 (image_num=1418,
        # spanning 2 different source_refl files) should ALL get the SAME
        # image_id -- reproducing the collision.
        assert after_image_id["n_images"][0] == 2
        assert (
            after_image_id["image_id"][:4] == after_image_id["image_id"][0]
        ).all(), (
            "expected rows 0-3 (shared image_num=1418, but 2 distinct "
            "source_refl values) to collide under the SAME image_id"
        )
        print(
            "CONFIRMED: _add_image_id_metadata collides rows 0-3 under one "
            "image_id, despite 2 distinct source_refl values among them "
            "(existing, unchanged collision behavior)"
        )

        print()
        print("=== Running _add_physical_frame_id_metadata (NEW) ===")
        add_physical_frame_id(metadata_path)
        after_both = np.load(metadata_path, allow_pickle=True).item()
        print(f"physical_frame_id = {after_both['physical_frame_id']}")
        print(f"n_physical_frames = {after_both['n_physical_frames']}")

        # 3 distinct source_refl values across the 5 rows -> n_physical_frames=3.
        assert after_both["n_physical_frames"][0] == 3
        # Rows 0, 2, 3 share source_refl "r0271_...01418..." -> same
        # physical_frame_id.
        assert (
            after_both["physical_frame_id"][0]
            == after_both["physical_frame_id"][2]
            == after_both["physical_frame_id"][3]
        )
        # Row 1 has a DIFFERENT source_refl ("r0284_...01418...") despite
        # sharing image_num with rows 0,2,3 -> MUST get a DIFFERENT
        # physical_frame_id.
        assert (
            after_both["physical_frame_id"][1]
            != after_both["physical_frame_id"][0]
        ), (
            "row 1 shares image_num with rows 0,2,3 but has a DIFFERENT "
            "source_refl -- it must get a DIFFERENT physical_frame_id "
            "(this is exactly the fix for the collision bug)"
        )
        # Row 4 (distinct source_refl and image_num) must also be distinct.
        assert after_both["physical_frame_id"][4] not in (
            after_both["physical_frame_id"][0],
            after_both["physical_frame_id"][1],
        )
        print(
            "CONFIRMED: _add_physical_frame_id_metadata correctly "
            "separates rows 0 and 1 (different source_refl, despite "
            "sharing image_num=1418) into DIFFERENT physical_frame_id "
            "values -- the collision is eliminated at the "
            "physical_frame_id level"
        )

        print()
        print(
            "=== Verifying image_id/n_images were NOT modified by the "
            "second call ==="
        )
        assert np.array_equal(
            after_both["image_id"], after_image_id["image_id"]
        ), (
            "image_id was unexpectedly modified by _add_physical_frame_id_metadata"
        )
        assert np.array_equal(
            after_both["n_images"], after_image_id["n_images"]
        ), (
            "n_images was unexpectedly modified by _add_physical_frame_id_metadata"
        )
        print(
            "CONFIRMED: image_id and n_images are byte-identical before "
            "and after running _add_physical_frame_id_metadata (purely "
            "additive, Control A unaffected)"
        )

        print()
        print("ALL TESTS PASSED")

    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
