"""TEST 5 — runtime-registry-injection wrapper. DOES NOT MODIFY PRODUCTION CODE.

Purpose
-------
Make the new, isolated MonochromaticWilsonLossTest5 class (defined in
configurable_floor_likelihood.py, in this same directory) reachable
from an ordinary YAML config's `loss.name` field, WITHOUT editing
src/integrator/registry.py on disk.

How it works
------------
integrator.registry.REGISTRY is a plain Python dict (REGISTRY["loss"]
maps string names -> loss classes), built once at import time by
src/integrator/registry.py. All of this project's own code
(factory_utils._get_loss_cls, factory_utils._check_name, etc.) looks up
loss classes via REGISTRY["loss"][name] AT CALL TIME, i.e. whenever
construct_integrator(cfg) (or _validate_registry_names(cfg)) is
actually invoked during integrator.train / integrator.predict's own
main() -- not once at import time.

This script exploits that: it imports the UNMODIFIED, production
`integrator.registry.REGISTRY` object (a read-only import — the
registry.py FILE on disk is never touched) and inserts ONE new key,
"monochromatic_wilson_test5_floor", pointing at the new,
Test-5-only MonochromaticWilsonLossTest5 class, into that dict IN
MEMORY, before calling the UNMODIFIED integrator.cli.train.main() (or
integrator.cli.predict.main()). This is a pure, temporary, in-process
addition: it does not persist anywhere on disk, and it disappears the
moment this process exits. No existing REGISTRY key is overwritten;
no existing registry.py line is edited.

Because the loss class is looked up live (not cached at import time
anywhere in train.py or predict.py), the UNMODIFIED, UNCHANGED
integrator.cli.train.main() and integrator.cli.predict.main() functions
can then run exactly as they always do, with no further changes needed
anywhere else, when the YAML config they are given sets:

    loss:
      name: monochromatic_wilson_test5_floor

Usage (mirrors integrator.train / integrator.predict's own CLI, with
one added --mode flag to select which production entrypoint to run):

    python run_test5.py --mode train   --config <yaml> --log-dir <dir> --run-name <name>
    python run_test5.py --mode predict --run-dir <dir> --ckpt <ckpt_path>

All arguments other than --mode are passed through UNCHANGED to
integrator.cli.train.main() / integrator.cli.predict.main() via
sys.argv manipulation (argparse in both of those modules reads
sys.argv directly) — this script does not reimplement or duplicate any
of their argument parsing or run logic.

Not yet run
-----------
This script has not been executed. It is created, read-only-import
syntax-checked, and reviewed per the approved Test 5 design
(notes/test5_adu_floor_experiment_design_PENDING_APPROVAL.txt),
pending separate approval to actually submit a training/prediction
job.
"""

from __future__ import annotations

import sys


def _inject_test5_loss_into_registry() -> None:
    """Insert the Test-5-only loss class into the live REGISTRY dict.

    Read-only import of integrator.registry (the production
    registry.py file is never written to). Adds exactly ONE new key;
    never overwrites or removes any existing key.
    """
    from integrator.registry import REGISTRY

    from configurable_floor_likelihood import MonochromaticWilsonLossTest5

    new_key = "monochromatic_wilson_test5_floor"
    if new_key in REGISTRY["loss"]:
        raise RuntimeError(
            f"REGISTRY['loss'] already contains a '{new_key}' entry "
            f"({REGISTRY['loss'][new_key]!r}) -- refusing to overwrite "
            "an existing registration. This should never happen in a "
            "fresh process; investigate before proceeding."
        )
    REGISTRY["loss"][new_key] = MonochromaticWilsonLossTest5


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] != "--mode":
        raise SystemExit(
            "Usage: python run_test5.py --mode {train|predict} "
            "<remaining args passed through to integrator.cli.train.main() "
            "or integrator.cli.predict.main() unchanged>"
        )
    mode = sys.argv[2]
    if mode not in ("train", "predict"):
        raise SystemExit(f"--mode must be 'train' or 'predict', got {mode!r}")

    # Strip "--mode {train|predict}" from argv before delegating, so
    # the production argparse parsers in train.py / predict.py (which
    # read sys.argv directly, unmodified) see exactly the arguments
    # they expect, with no knowledge of this wrapper's own --mode flag.
    sys.argv = [sys.argv[0]] + sys.argv[3:]

    _inject_test5_loss_into_registry()

    if mode == "train":
        from integrator.cli.train import main as train_main

        train_main()
    else:
        from integrator.cli.predict import main as predict_main

        predict_main()


if __name__ == "__main__":
    main()
