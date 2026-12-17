"""End-to-end test confirming MonochromaticWilsonLoss uses image_id,
unchanged, with no wilson_bg_group_key machinery remaining.

Kevin's clarification: image_id itself is now assigned once, during
preprocessing, as a unique sequential id per physical detector frame
(see make_shoeboxes.py:_add_image_id_metadata). There is no longer a
second grouping key / parallel physical_frame_id column, so
MonochromaticWilsonLoss does not need (and no longer has) a
configurable wilson_bg_group_key -- it always reads
metadata["image_id"], and because image_id is now correct upstream,
this automatically gives per-physical-frame B/G without any change to
this class.

Verifies, using the REAL MonochromaticWilsonLoss class (imported
directly, not reimplemented):

  1. wilson_bg_group_key no longer exists as a constructor kwarg.
  2. _get_tau() always reads metadata["image_id"] and raises the
     original ValueError when it's missing.
  3. Feeding metadata["image_id"] values that are now correctly
     per-physical-frame (as the fixed _add_image_id_metadata would
     produce) yields per-row-distinct tau values from the embeddings
     -- i.e. the normal Wilson B/G pipeline operates per physical
     frame automatically, purely because image_id is corrected
     upstream.
  4. wilson_bg_init_path loading/validation and the freeze/trainable
     logic are unaffected.

Requires: numpy, torch (CPU-only is fine). Does not require
dials/dxtbx/cctbx/pytorch_lightning.

Run with:
    python test_monochromatic_wilson_loss_image_id_fix.py
"""

import inspect
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

REPO = Path("/sdf/home/t/thaoh/s3df_practice/integrator")
sys.path.insert(0, str(REPO / "src"))

from integrator.model.loss.monochromatic_wilson_loss import (  # noqa: E402
    MonochromaticWilsonLoss,
)


def main():
    tmp_dir = Path(tempfile.mkdtemp(prefix="loss_test_"))
    try:
        # ------------------------------------------------------------------
        # TEST 0: wilson_bg_group_key no longer exists.
        # ------------------------------------------------------------------
        print("=== TEST 0: wilson_bg_group_key removed from constructor ===")
        sig = inspect.signature(MonochromaticWilsonLoss.__init__)
        assert "wilson_bg_group_key" not in sig.parameters, (
            "wilson_bg_group_key should have been removed from "
            "MonochromaticWilsonLoss.__init__"
        )
        source = inspect.getsource(MonochromaticWilsonLoss)
        assert "physical_frame_id" not in source, (
            "MonochromaticWilsonLoss should contain no remaining "
            "reference to physical_frame_id"
        )
        assert "wilson_bg_group_key" not in source, (
            "MonochromaticWilsonLoss should contain no remaining "
            "reference to wilson_bg_group_key"
        )
        print(
            "  CONFIRMED: wilson_bg_group_key and physical_frame_id are "
            "fully removed from MonochromaticWilsonLoss"
        )

        # ------------------------------------------------------------------
        # TEST 1: Wilson B/G always reads metadata["image_id"].
        # ------------------------------------------------------------------
        print()
        print("=== TEST 1: _get_tau always reads metadata['image_id'] ===")
        n_images = 3
        loss = MonochromaticWilsonLoss(
            n_images=n_images,
            image_level_wilson=True,
            init_log_B=20.0,
            init_log_G=1000.0,
            wilson_bg_trainable=True,
        )

        # metadata WITHOUT "image_id" must raise.
        s_sq = torch.zeros(3)
        device = torch.device("cpu")
        try:
            loss._get_tau({"not_image_id": torch.zeros(3)}, s_sq, device)
            raise AssertionError("expected ValueError, got no exception")
        except ValueError as e:
            print(f"  Correctly raised ValueError: {e}")
            assert "image_id" in str(e)

        # ------------------------------------------------------------------
        # TEST 2: with CORRECTED image_id (one unique id per physical
        # frame, as the fixed _add_image_id_metadata produces), the
        # unchanged Wilson B/G pipeline automatically fits/looks up
        # per-physical-frame values.
        # ------------------------------------------------------------------
        print()
        print(
            "=== TEST 2: corrected image_id -> per-physical-frame B/G, "
            "automatically, with zero code change to this class ==="
        )
        # Force the three per-image embeddings to have CLEARLY
        # different values (not just randomly different), so the test
        # is deterministic and unambiguous.
        with torch.no_grad():
            loss.raw_B_by_image.weight.copy_(
                torch.tensor([[1.0], [2.0], [3.0]])
            )
            loss.raw_G_by_image.weight.copy_(
                torch.tensor([[1.0], [2.0], [3.0]])
            )

        # image_id=[0,1,2] here represents three DIFFERENT physical
        # frames (e.g. r0271_idx-data_01418, r0284_idx-data_01418,
        # r0286_idx-data_02203) that the corrected _add_image_id_metadata
        # now assigns distinct image_ids to, instead of colliding two
        # of them under one old image_num-derived id.
        image_id = torch.tensor([0, 1, 2])
        tau = loss._get_tau({"image_id": image_id}, s_sq, device)
        print(f"  tau (image_id=[0,1,2]) = {tau.tolist()}")
        assert tau.shape == (3,)
        assert len(set(round(float(v), 6) for v in tau.tolist())) == 3, (
            "expected 3 distinct tau values for 3 distinct image_id rows "
            "(i.e. per-physical-frame B/G, now reached purely through "
            "image_id)"
        )
        print(
            "  CONFIRMED: feeding corrected, per-physical-frame image_id "
            "values yields per-row-distinct tau from the SAME, UNCHANGED "
            "embedding lookup -- the normal Wilson B/G pipeline now "
            "automatically operates per physical frame because image_id "
            "is corrected upstream, with no model-code change required"
        )

        # ------------------------------------------------------------------
        # TEST 3: wilson_bg_init_path loading/freeze logic unaffected.
        # ------------------------------------------------------------------
        print()
        print("=== TEST 3: wilson_bg_init_path loading still works ===")
        n_groups = 3
        B_array = np.linspace(10.0, 30.0, n_groups).astype(np.float32)
        G_array = np.linspace(500.0, 1500.0, n_groups).astype(np.float32)
        payload = {
            "B_array": B_array,
            "G_array": G_array,
            "n_images": n_groups,
        }
        artifact_path = tmp_dir / "artifact.npy"
        np.save(artifact_path, payload)

        loss2 = MonochromaticWilsonLoss(
            n_images=n_groups,
            image_level_wilson=True,
            init_log_B=20.0,
            init_log_G=1000.0,
            wilson_bg_init_path=str(artifact_path),
            wilson_bg_trainable=False,
        )
        assert not loss2.raw_B_by_image.weight.requires_grad, (
            "expected frozen embedding (wilson_bg_trainable=False)"
        )
        stats = loss2.get_wilson_stats()
        print(
            f"  B_mean={float(stats['B_mean']):.3f} "
            f"(expected ~{B_array.mean():.3f}), "
            f"G_mean={float(stats['G_mean']):.3f} "
            f"(expected ~{G_array.mean():.3f})"
        )
        assert abs(float(stats["B_mean"]) - B_array.mean()) < 0.1
        assert abs(float(stats["G_mean"]) - G_array.mean()) < 1.0
        print(
            "  CONFIRMED: wilson_bg_init_path loading/validation and the "
            "freeze/trainable logic work exactly as before"
        )

        print()
        print("ALL TESTS PASSED")

    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
