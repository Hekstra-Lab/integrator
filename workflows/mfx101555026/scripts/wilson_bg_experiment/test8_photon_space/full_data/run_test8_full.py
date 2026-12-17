"""FULL-DATA Test 8 wrapper. DOES NOT MODIFY PRODUCTION CODE.

Identical mechanism to ../run_test8.py -- it literally calls
run_test8._inject_test8_loss_into_registry(), which adds the in-memory key
"monochromatic_wilson_test8_photon" -> MonochromaticWilsonLossTest8
(../photon_space_likelihood.py) to the unmodified integrator.registry.REGISTRY,
then delegates to the unmodified integrator.cli.train.main() /
integrator.cli.predict.main().

The ONLY difference from run_test8.py: no --seed / pl.seed_everything().
The full-data production baseline (mfx_chunked_sqrt_squareplus_cctbx_fixed_BG
.yaml, job 37028883, plain `integrator.train`) is unseeded, and this run must
preserve that seed behaviour. (The train/val split seed, 42, is baked into the
chunks at preprocess time and is unaffected.)

Usage:
    python run_test8_full.py --mode train   --config <yaml> --log-dir <dir> --run-name <name>
    python run_test8_full.py --mode predict --run-dir <dir> --ckpt <ckpt-or-dir> [...]
"""

from __future__ import annotations

import sys
from pathlib import Path

TEST8_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TEST8_DIR))

import run_test8  # noqa: E402  (reused, unmodified)


def main() -> None:
    usage = (
        "Usage: python run_test8_full.py --mode {train|predict} "
        "<args passed unchanged to integrator.cli.train/predict>"
    )
    if len(sys.argv) < 3 or sys.argv[1] != "--mode":
        raise SystemExit(usage)
    mode = sys.argv[2]
    if mode not in ("train", "predict"):
        raise SystemExit(f"--mode must be 'train' or 'predict', got {mode!r}")
    if "--seed" in sys.argv:
        raise SystemExit(
            "run_test8_full.py is intentionally unseeded (matches the full-data "
            "baseline); do not pass --seed."
        )

    sys.argv = [sys.argv[0]] + sys.argv[3:]

    run_test8._inject_test8_loss_into_registry()

    if mode == "train":
        from integrator.cli.train import main as train_main

        train_main()
    else:
        from integrator.cli.predict import main as predict_main

        predict_main()


if __name__ == "__main__":
    main()
