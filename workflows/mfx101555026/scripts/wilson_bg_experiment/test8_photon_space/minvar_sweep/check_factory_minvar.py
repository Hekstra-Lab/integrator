#!/usr/bin/env python
"""Build each sweep config through the REAL integrator factory and assert the
constructed loss carries the YAML obs_min_var. READ-ONLY (writes nothing).

This is the check that a standalone PhotonNoiseLikelihood(min_var=...) cannot
provide: PhotonNoiseLikelihood/MonochromaticWilsonLossTest8 default to
obs_min_var=1.0, so if the factory silently dropped the key the 1.0 reference
would look fine and the other floors would silently train at 1.0.

Build path is copied from ../validate_test8_cpu.py V4 (which ran successfully
on the original Test 8 configs).

Needs the integrator env + /sdf/scratch (compute node or the sbatch job).
Usage:
    python check_factory_minvar.py                 # all four tags
    python check_factory_minvar.py minvar001 ...   # selected tags
"""

from __future__ import annotations

import sys
from copy import deepcopy
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

from minvar_common import SWEEP, config_path  # noqa: E402

import run_test8  # noqa: E402

run_test8._inject_test8_loss_into_registry()

from integrator.utils import (  # noqa: E402
    apply_dataset_defaults,
    construct_data_loader,
    construct_integrator,
    fit_wilson_bg_from_chunks,
    inject_binning_labels,
    load_config,
    prepare_per_bin_priors,
    resolve_config,
)

tags = sys.argv[1:] or [t for t, *_ in SWEEP]
want = {t: v for t, _, v, _ in SWEEP}
fails = []
for tag in tags:
    if tag not in want:
        sys.exit(f"unknown tag {tag!r}")
    cfg = resolve_config(apply_dataset_defaults(load_config(config_path(tag))))
    prepare_per_bin_priors(cfg)
    fit_wilson_bg_from_chunks(cfg)  # no-op: artifact exists
    dl = construct_data_loader(cfg)
    dl.setup()
    inject_binning_labels(dl, cfg)
    cfg["loss"]["args"]["n_images"] = dl.n_images
    loss = construct_integrator(deepcopy(cfg)).loss
    om = loss.observation_model
    got = getattr(om, "min_var", None)
    row = (
        f"{tag:<10} loss={type(loss).__name__} mode={getattr(loss, 'photon_mode', None)} "
        f"gain={getattr(loss, 'gain_source', None)}/{getattr(loss, 'fixed_gain', None)} "
        f"obs={type(om).__name__}/{om.name} min_var={got} (want {want[tag]})"
    )
    ok = (
        type(loss).__name__ == "MonochromaticWilsonLossTest8"
        and loss.photon_mode == "claude_latent"
        and loss.gain_source == "wavelength"
        and loss.fixed_gain is None
        and type(om).__name__ == "PhotonNoiseLikelihood"
        and got == want[tag]
    )
    print(f"  [{'PASS' if ok else 'FAIL'}] {row}")
    if not ok:
        fails.append(tag)

if fails:
    sys.exit(f"FACTORY CHECK FAILED: {fails}")
print("FACTORY CHECK PASSED: built training loss carries the YAML obs_min_var")
