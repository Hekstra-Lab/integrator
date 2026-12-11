"""The mos010 2x2 {svae_bg, hierarchical} x {learned_basis, streak_pose}: each cell builds through the factory,
trains a step, and gives gradient to every encoder and profile parameter (nothing built that training never reaches)."""

from __future__ import annotations

import pathlib

import pytest
import torch

from integrator.utils.factory_utils import construct_integrator

import test_gradient_health as gh

ROOT = pathlib.Path(__file__).resolve().parents[1] / "configs" / "sim_truth"
CELLS = ["mos010_default_svae_bg.yaml", "mos010_2x2_svae_bg_streak_pose.yaml",
         "mos010_2x2_hierarchical_learned_basis.yaml", "mos010_2x2_hierarchical_streak_pose.yaml"]


def _model(rel):
    yaml = pytest.importorskip("yaml")
    cfg = yaml.safe_load((ROOT / rel).read_text())
    torch.manual_seed(0)
    return construct_integrator(cfg)


def test_cells_differ_only_in_integrator_profile_and_encoders():
    yaml = pytest.importorskip("yaml")
    cfgs = [yaml.safe_load((ROOT / c).read_text()) for c in CELLS]
    for c in cfgs:
        c["integrator"].pop("name"), c["surrogates"].pop("qp"), c.pop("encoders")
    assert all(c == cfgs[0] for c in cfgs[1:])


def _poly_batch():
    """`gh._batch` in the shapes PolychromaticDataModule yields: counts, standardized counts and masks all (B, P)."""
    counts, sb, mask, md = gh._batch()
    return counts, sb.squeeze(-1), mask.squeeze(-1), md


@pytest.mark.parametrize("rel", CELLS)
def test_cell_trains_and_every_encoder_and_profile_parameter_gets_gradient(rel):
    m = _model(rel).train()
    out = m._step(_poly_batch(), step="train")
    assert torch.isfinite(out["loss"])
    out["loss"].backward()
    # svae_bg computes q(I), q(B) in closed form, so its qi/qbg heads are not trained (see the
    # test below); every other encoder and surrogate parameter must receive gradient
    trained = ("encoders.", "surrogates.qp.") if "svae_bg" in rel else ("encoders.", "surrogates.")
    dead = [n for n, p in m.named_parameters()
            if p.requires_grad and n.startswith(trained) and (p.grad is None or float(p.grad.abs().sum()) == 0)]
    assert not dead, dead


@pytest.mark.parametrize("rel", [c for c in CELLS if "svae_bg" in c])
def test_svae_bg_builds_qi_qbg_heads_that_training_does_not_reach(rel):
    """Recorded, not endorsed: these parameters inflate svae_bg's parameter count and are untrained."""
    m = _model(rel).train()
    m._step(_poly_batch(), step="train")["loss"].backward()
    heads = [(n, p) for n, p in m.named_parameters() if n.startswith(("surrogates.qi.", "surrogates.qbg."))]
    assert heads and all(p.grad is None or float(p.grad.abs().sum()) == 0 for _, p in heads)


MOSAIC = ["005", "025", "050"]


@pytest.mark.parametrize("m", MOSAIC)
def test_mosaic_streak_pose_cell_differs_from_its_learned_cell_only_in_qp(m):
    yaml = pytest.importorskip("yaml")
    lb = yaml.safe_load((ROOT / f"mos{m}_m0_default_svae_bg.yaml").read_text())
    sp = yaml.safe_load((ROOT / f"mos{m}_m0_2x2_svae_bg_streak_pose.yaml").read_text())
    ref = yaml.safe_load((ROOT / "mos010_2x2_svae_bg_streak_pose.yaml").read_text())
    assert sp["surrogates"]["qp"] == ref["surrogates"]["qp"]
    lb["surrogates"].pop("qp"), sp["surrogates"].pop("qp")
    assert lb == sp


@pytest.mark.parametrize("m", MOSAIC)
def test_mosaic_streak_pose_cell_trains_through_the_factory(m):
    model = _model(f"mos{m}_m0_2x2_svae_bg_streak_pose.yaml").train()
    out = model._step(_poly_batch(), step="train")
    assert torch.isfinite(out["loss"])
    out["loss"].backward()
    dead = [n for n, p in model.named_parameters()
            if p.requires_grad and n.startswith(("encoders.", "surrogates.qp."))
            and (p.grad is None or float(p.grad.abs().sum()) == 0)]
    assert not dead, dead
