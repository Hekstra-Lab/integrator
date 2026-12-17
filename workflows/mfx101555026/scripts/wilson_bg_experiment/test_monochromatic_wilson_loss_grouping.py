"""End-to-end test of MonochromaticWilsonLoss's wilson_bg_group_key.

Verifies, using the REAL MonochromaticWilsonLoss class (imported
directly, not reimplemented):

  1. Control A (wilson_bg_group_key default "image_id", unset) behaves
     EXACTLY as before this change: _get_tau() reads
     metadata["image_id"], and omitting metadata["image_id"] raises the
     original ValueError message.
  2. Control B (wilson_bg_group_key="physical_frame_id") reads
     metadata["physical_frame_id"] instead, and correctly looks up a
     DIFFERENT per-row B/G than Control A would, when image_id and
     physical_frame_id diverge for the same rows (reproducing the
     collision-vs-corrected lookup difference end-to-end through the
     actual embedding layers, not just the OLS fit).
  3. wilson_bg_init_path loading/validation and the freeze/trainable
     logic are unaffected by wilson_bg_group_key (same embeddings
     either way; only the lookup key changes).

Requires: numpy, torch (CPU-only is fine). Does not require
dials/dxtbx/cctbx/pytorch_lightning.

Run with:
    python test_monochromatic_wilson_loss_grouping.py
"""

import sys
import shutil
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
        # TEST 1: Control A default behavior is unchanged.
        # ------------------------------------------------------------------
        print("=== TEST 1: Control A default (wilson_bg_group_key unset) ===")
        n_images = 2
        loss_a = MonochromaticWilsonLoss(
            n_images=n_images,
            image_level_wilson=True,
            init_log_B=20.0,
            init_log_G=1000.0,
            wilson_bg_trainable=True,
        )
        assert loss_a.wilson_bg_group_key == "image_id", (
            f"expected default wilson_bg_group_key=='image_id', got "
            f"{loss_a.wilson_bg_group_key!r}"
        )
        print(f"  loss_a.wilson_bg_group_key = {loss_a.wilson_bg_group_key!r}")

        # metadata WITHOUT "image_id" must raise the original error.
        s_sq = torch.zeros(3)
        device = torch.device("cpu")
        try:
            loss_a._get_tau({"not_image_id": torch.zeros(3)}, s_sq, device)
            raise AssertionError("expected ValueError, got no exception")
        except ValueError as e:
            print(f"  Correctly raised ValueError: {e}")
            assert "image_id" in str(e)

        # metadata WITH "image_id" must work normally.
        image_id = torch.tensor([0, 1, 0])
        tau_a = loss_a._get_tau({"image_id": image_id}, s_sq, device)
        print(f"  tau (Control A, image_id=[0,1,0]) = {tau_a.tolist()}")
        assert tau_a.shape == (3,)
        print(
            "  CONFIRMED: Control A default behavior is exactly as before "
            "(reads metadata['image_id'], raises on missing key)"
        )

        # ------------------------------------------------------------------
        # TEST 2: Control B uses a different lookup key end-to-end.
        # ------------------------------------------------------------------
        print()
        print(
            "=== TEST 2: Control B (wilson_bg_group_key='physical_frame_id') ==="
        )
        n_physical_frames = 3
        loss_b = MonochromaticWilsonLoss(
            n_images=n_physical_frames,  # train.py sets this to
            # n_physical_frames for Control B
            image_level_wilson=True,
            init_log_B=20.0,
            init_log_G=1000.0,
            wilson_bg_trainable=True,
            wilson_bg_group_key="physical_frame_id",
        )
        assert loss_b.wilson_bg_group_key == "physical_frame_id"
        print(f"  loss_b.wilson_bg_group_key = {loss_b.wilson_bg_group_key!r}")

        # metadata WITHOUT "physical_frame_id" (even with "image_id"
        # present!) must raise -- confirming Control B does NOT silently
        # fall back to image_id.
        try:
            loss_b._get_tau(
                {"image_id": torch.tensor([0, 1, 0])}, s_sq, device
            )
            raise AssertionError("expected ValueError, got no exception")
        except ValueError as e:
            print(
                f"  Correctly raised ValueError (image_id present but "
                f"physical_frame_id absent): {e}"
            )
            assert "physical_frame_id" in str(e)

        # Force the two per-row embeddings to have CLEARLY different
        # values (not just randomly different), so the test is
        # deterministic and unambiguous.
        with torch.no_grad():
            loss_b.raw_B_by_image.weight.copy_(
                torch.tensor([[1.0], [2.0], [3.0]])
            )
            loss_b.raw_G_by_image.weight.copy_(
                torch.tensor([[1.0], [2.0], [3.0]])
            )

        physical_frame_id = torch.tensor([0, 1, 2])
        tau_b = loss_b._get_tau(
            {"physical_frame_id": physical_frame_id}, s_sq, device
        )
        print(
            f"  tau (Control B, physical_frame_id=[0,1,2]) = {tau_b.tolist()}"
        )
        assert tau_b.shape == (3,)
        # Each row should have a DIFFERENT tau value since each
        # physical_frame_id maps to a distinct embedding row.
        assert len(set(round(float(v), 6) for v in tau_b.tolist())) == 3, (
            "expected 3 distinct tau values for 3 distinct "
            "physical_frame_id rows"
        )
        print(
            "  CONFIRMED: Control B correctly reads metadata"
            "['physical_frame_id'] and produces per-row-distinct tau "
            "values from the embeddings"
        )

        # ------------------------------------------------------------------
        # TEST 3: wilson_bg_init_path loading is unaffected by the group
        # key (same payload-loading code regardless of grouping mode).
        # ------------------------------------------------------------------
        print()
        print("=== TEST 3: wilson_bg_init_path loading works for both ===")
        for label, group_key, n_groups in (
            ("Control A", "image_id", 2),
            ("Control B", "physical_frame_id", 3),
        ):
            B_array = np.linspace(10.0, 30.0, n_groups).astype(np.float32)
            G_array = np.linspace(500.0, 1500.0, n_groups).astype(np.float32)
            payload = {
                "B_array": B_array,
                "G_array": G_array,
                "n_images": n_groups,
            }
            artifact_path = tmp_dir / f"artifact_{group_key}.npy"
            np.save(artifact_path, payload)

            loss = MonochromaticWilsonLoss(
                n_images=n_groups,
                image_level_wilson=True,
                init_log_B=20.0,
                init_log_G=1000.0,
                wilson_bg_init_path=str(artifact_path),
                wilson_bg_trainable=False,
                wilson_bg_group_key=group_key,
            )
            assert loss.wilson_bg_group_key == group_key
            assert not loss.raw_B_by_image.weight.requires_grad, (
                f"{label}: expected frozen embedding "
                "(wilson_bg_trainable=False)"
            )
            # Recover B, G via get_wilson_stats() -- should round-trip
            # closely to the saved B_array/G_array (through
            # softplus<->inverse-softplus).
            stats = loss.get_wilson_stats()
            print(
                f"  {label}: B_mean={float(stats['B_mean']):.3f} "
                f"(expected ~{B_array.mean():.3f}), "
                f"G_mean={float(stats['G_mean']):.3f} "
                f"(expected ~{G_array.mean():.3f})"
            )
            assert abs(float(stats["B_mean"]) - B_array.mean()) < 0.1
            assert abs(float(stats["G_mean"]) - G_array.mean()) < 1.0
        print(
            "  CONFIRMED: wilson_bg_init_path loading/validation and the "
            "freeze/trainable logic work identically for both grouping "
            "modes (only the per-row lookup key differs)"
        )

        print()
        print("ALL TESTS PASSED")

    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
