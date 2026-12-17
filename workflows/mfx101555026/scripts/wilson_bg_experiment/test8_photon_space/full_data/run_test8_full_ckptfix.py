"""FULL-DATA Test 8 wrapper + checkpoint-FILENAME fix. DOES NOT MODIFY PRODUCTION CODE.

Same as run_test8_full.py (unmodified Test 8 runtime registry injection,
run_test8._inject_test8_loss_into_registry(); unseeded like the baseline),
plus, in TRAIN mode only, the checkpoint-filename fix from
../../test9_normal_qi/run_test9.py (install_checkpoint_name_fix, reused
unmodified).

Why: the full Test 8-Claude run (job 42086587) named checkpoints from the
float epoch-averaged "epoch" metric, so files were off by one and later
epochs overwrote earlier ones (18 files for 25 epochs; true epoch 24 was in
epoch=0023.ckpt). The fix names files by trainer.current_epoch. Checkpoint
contents, save cadence and all training math are unchanged. Prediction
selection additionally never trusts filenames (select_checkpoints.py).

NO Test 9 registry keys are injected (run_test9.inject_test9_into_registry
is NOT called); only the Test 8 loss key is added.

Usage:
    python run_test8_full_ckptfix.py --mode train   --config <yaml> --log-dir <dir> --run-name <name>
    python run_test8_full_ckptfix.py --mode predict --run-dir <dir> --ckpt <ckpt> [--out-dir ...]
    (--no-ckpt-name-fix disables the fix in train mode)
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TEST8_DIR = HERE.parent
TEST9_DIR = TEST8_DIR.parent / "test9_normal_qi"
for p in (TEST8_DIR, TEST9_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import run_test8  # noqa: E402  (unmodified; Test 8 loss injection)
import run_test9  # noqa: E402  (unmodified; used ONLY for install_checkpoint_name_fix)


def main() -> None:
    usage = (
        "Usage: python run_test8_full_ckptfix.py --mode {train|predict} [--no-ckpt-name-fix] "
        "<args passed unchanged to integrator.cli.train/predict>"
    )
    if len(sys.argv) < 3 or sys.argv[1] != "--mode":
        raise SystemExit(usage)
    mode = sys.argv[2]
    if mode not in ("train", "predict"):
        raise SystemExit(f"--mode must be 'train' or 'predict', got {mode!r}")
    if "--seed" in sys.argv:
        raise SystemExit(
            "run_test8_full_ckptfix.py is intentionally unseeded (matches the "
            "full-data baseline); do not pass --seed."
        )
    rest = sys.argv[3:]
    name_fix = "--no-ckpt-name-fix" not in rest
    rest = [a for a in rest if a != "--no-ckpt-name-fix"]
    sys.argv = [sys.argv[0]] + rest

    run_test8._inject_test8_loss_into_registry()

    if mode == "train":
        if name_fix:
            run_test9.install_checkpoint_name_fix()
        from integrator.cli.train import main as train_main

        train_main()
    else:
        from integrator.cli.predict import main as predict_main

        predict_main()


if __name__ == "__main__":
    main()
