"""TEST 9 -- runtime-registry-injection wrapper. DOES NOT MODIFY PRODUCTION CODE.

Same mechanism as test8_photon_space/run_test8.py and
test8_photon_space/full_data/run_test8_full.py: imports the unmodified
integrator.registry.REGISTRY dict and adds TWO new in-memory keys

    REGISTRY["surrogates"]["normal_test9"]
        -> normal_qi_surrogate.build_normal
    REGISTRY["loss"]["monochromatic_wilson_test9_normal_qi"]
        -> normal_prior_loss.MonochromaticWilsonLossTest9NormalQi

then delegates to the unmodified integrator.cli.train.main() /
integrator.cli.predict.main(). Nothing is written to registry.py; the keys
disappear when the process exits. Injection refuses to overwrite ANY
existing key (production or otherwise), and the same keys are injected for
BOTH train and predict (predict rebuilds the model from the saved config).

Seeding: none, exactly like run_test8_full.py and the full-data baselines.

Checkpoint FILENAME fix (train mode only, filenames only):
  train.py uses ModelCheckpoint(filename="{epoch:04d}"). Lightning 2.x
  formats "{epoch}" from trainer.callback_metrics["epoch"].int() when that
  key exists, and base_integrator._log_loss logs a float, epoch-averaged
  "epoch" metric. Float averaging can land just below the integer (e.g.
  22.99998 -> 22), so files were mislabelled and later epochs OVERWROTE
  earlier ones (the full Test 8-Claude run kept 18 files for 25 epochs and
  its true epoch 24 was in epoch=0023.ckpt).
  This wrapper swaps pytorch_lightning.callbacks.ModelCheckpoint, IN THIS
  PROCESS ONLY, for a subclass whose _monitor_candidates() sets "epoch" to
  trainer.current_epoch. Checkpoint contents, save cadence, save_top_k,
  last.ckpt linking, and all training math are unchanged. Disable with
  --no-ckpt-name-fix. Prediction selection additionally never trusts
  filenames (see select_checkpoints.py).

Usage:
    python run_test9.py --mode train   --config <yaml> --log-dir <dir> --run-name <name>
    python run_test9.py --mode predict --run-dir <dir> --ckpt <ckpt-or-dir> [--out-dir ...]
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))


def inject_test9_into_registry() -> None:
    from integrator.registry import REGISTRY

    from normal_prior_loss import (
        LOSS_KEY,
        MonochromaticWilsonLossTest9NormalQi,
        assert_mro,
    )
    from normal_qi_surrogate import SURROGATE_KEY, build_normal

    assert_mro()
    for cat, key in (("surrogates", SURROGATE_KEY), ("loss", LOSS_KEY)):
        if key in REGISTRY[cat]:
            raise RuntimeError(
                f"REGISTRY[{cat!r}] already contains {key!r} "
                f"({REGISTRY[cat][key]!r}); refusing to overwrite."
            )
    REGISTRY["surrogates"][SURROGATE_KEY] = build_normal
    REGISTRY["loss"][LOSS_KEY] = MonochromaticWilsonLossTest9NormalQi


def install_checkpoint_name_fix() -> None:
    import pytorch_lightning.callbacks as plc
    import torch

    base = plc.ModelCheckpoint
    if getattr(base, "_test9_epoch_name_fix", False):
        raise RuntimeError("checkpoint-name fix already installed")
    if not hasattr(base, "_monitor_candidates"):
        raise RuntimeError(
            "pytorch_lightning ModelCheckpoint has no _monitor_candidates(); "
            "the Test 9 filename fix does not apply to this Lightning version."
        )

    class Test9ModelCheckpoint(base):
        _test9_epoch_name_fix = True

        def _monitor_candidates(self, trainer):
            cands = super()._monitor_candidates(trainer)
            cands["epoch"] = torch.tensor(trainer.current_epoch)
            return cands

    Test9ModelCheckpoint.__name__ = "ModelCheckpoint"
    Test9ModelCheckpoint.__qualname__ = "ModelCheckpoint"
    plc.ModelCheckpoint = Test9ModelCheckpoint


def main() -> None:
    usage = (
        "Usage: python run_test9.py --mode {train|predict} [--no-ckpt-name-fix] "
        "<args passed unchanged to integrator.cli.train/predict>"
    )
    if len(sys.argv) < 3 or sys.argv[1] != "--mode":
        raise SystemExit(usage)
    mode = sys.argv[2]
    if mode not in ("train", "predict"):
        raise SystemExit(f"--mode must be 'train' or 'predict', got {mode!r}")
    if "--seed" in sys.argv:
        raise SystemExit(
            "run_test9.py is intentionally unseeded (matches the full-data "
            "Photon-latent baseline); do not pass --seed."
        )
    rest = sys.argv[3:]
    name_fix = "--no-ckpt-name-fix" not in rest
    rest = [a for a in rest if a != "--no-ckpt-name-fix"]
    sys.argv = [sys.argv[0]] + rest

    inject_test9_into_registry()

    if mode == "train":
        if name_fix:
            install_checkpoint_name_fix()
        from integrator.cli.train import main as train_main

        train_main()
    else:
        from integrator.cli.predict import main as predict_main

        predict_main()


if __name__ == "__main__":
    main()
