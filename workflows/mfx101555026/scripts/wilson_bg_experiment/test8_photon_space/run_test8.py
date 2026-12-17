"""TEST 8 -- runtime-registry-injection wrapper. DOES NOT MODIFY PRODUCTION CODE.

Same mechanism as test5_floor_experiment/run_test5.py: imports the unmodified
integrator.registry.REGISTRY dict and adds ONE new in-memory key,
"monochromatic_wilson_test8_photon" -> MonochromaticWilsonLossTest8, then
calls the unmodified integrator.cli.train.main() / integrator.cli.predict.main().
Nothing is written to registry.py; the key disappears when the process exits.

Addition relative to run_test5.py: --seed. pl.seed_everything(seed,
workers=True) is called before delegating, so every Test 8 variant starts
from IDENTICAL initial weights and identical batch order. This changes no
model/optimizer/data setting; it only removes run-to-run init noise from the
Kevin-vs-Claude comparison. (Test 1 itself was unseeded.)

Usage:
    python run_test8.py --mode train   --seed 42 --config <yaml> --log-dir <dir> --run-name <name>
    python run_test8.py --mode predict --seed 42 --run-dir <dir> --ckpt <ckpt>
"""

from __future__ import annotations

import sys

REGISTRY_KEY = "monochromatic_wilson_test8_photon"


def _inject_test8_loss_into_registry() -> None:
    from integrator.registry import REGISTRY

    from photon_space_likelihood import MonochromaticWilsonLossTest8

    if REGISTRY_KEY in REGISTRY["loss"]:
        raise RuntimeError(
            f"REGISTRY['loss'] already contains {REGISTRY_KEY!r}; refusing "
            "to overwrite."
        )
    REGISTRY["loss"][REGISTRY_KEY] = MonochromaticWilsonLossTest8


def main() -> None:
    usage = (
        "Usage: python run_test8.py --mode {train|predict} --seed <int> "
        "<args passed unchanged to integrator.cli.train/predict>"
    )
    if len(sys.argv) < 5 or sys.argv[1] != "--mode" or sys.argv[3] != "--seed":
        raise SystemExit(usage)
    mode = sys.argv[2]
    if mode not in ("train", "predict"):
        raise SystemExit(f"--mode must be 'train' or 'predict', got {mode!r}")
    seed = int(sys.argv[4])

    sys.argv = [sys.argv[0]] + sys.argv[5:]

    import pytorch_lightning as pl

    pl.seed_everything(seed, workers=True)

    _inject_test8_loss_into_registry()

    if mode == "train":
        from integrator.cli.train import main as train_main

        train_main()
    else:
        from integrator.cli.predict import main as predict_main

        predict_main()


if __name__ == "__main__":
    main()
