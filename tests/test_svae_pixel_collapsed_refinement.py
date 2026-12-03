"""`svae_pixel_collapsed_refinement`, built through `construct_integrator`.

Pins: it builds; it refuses atom feedback into the network; a training step leaves the
atoms untouched (they are solved at epoch ends, not per batch); the forward uses the
cached F_calc rather than recomputing it.
"""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_svae_pixel_refinement import _batch_with_hkl, _pix_cfg  # noqa: E402

from integrator.utils.factory_utils import construct_integrator  # noqa: E402


def _cfg(tmp_path, **extra):
    c = _pix_cfg(tmp_path, "marginal", atom_prior_to_network=False, **extra)
    c["integrator"]["name"] = "svae_pixel_collapsed_refinement"
    return c


def test_builds_and_refuses_feedback(tmp_path):
    from integrator.model.scaling.svae_pixel_collapsed_refinement import SVAEPixelCollapsedRefinementIntegrator

    assert isinstance(construct_integrator(_cfg(tmp_path)), SVAEPixelCollapsedRefinementIntegrator)
    bad = _cfg(tmp_path)
    bad["integrator"]["args"]["atom_prior_to_network"] = True
    with pytest.raises(ValueError):
        construct_integrator(bad)


def test_a_training_step_leaves_the_atoms(tmp_path):
    m = construct_integrator(_cfg(tmp_path))
    m.train()
    batch = _batch_with_hkl(m.model_atoms, m.row_free)
    x0 = m.model_atoms.x.detach().clone()
    calls = {"n": 0}
    orig = m.model_atoms.f_sq

    def counting():
        calls["n"] += 1
        return orig()

    m.model_atoms.f_sq = counting
    out = m._step(batch, "train")
    (out["loss"] if isinstance(out, dict) else out).backward()
    m.on_after_backward()
    assert calls["n"] == 0
    assert torch.equal(m.model_atoms.x.detach(), x0)
    assert m.model_atoms.x.grad is None


def test_the_data_module_is_found_without_a_trainer_datamodule(tmp_path):
    m = construct_integrator(_cfg(tmp_path))

    class _T:
        datamodule = None

    object.__setattr__(m, "_pix_trainer", _T())
    cls = m.__class__
    saved = cls.__dict__.get("trainer")
    cls.trainer = property(lambda self: getattr(self, "_pix_trainer"))
    try:
        with pytest.raises(RuntimeError):
            m._dm()
        sentinel = object()
        m.attach_data_module(sentinel)
        assert m._dm() is sentinel
    finally:
        if saved is None:
            del cls.trainer
        else:
            cls.trainer = saved
