"""`streak_kmix_t0_profile`: T0 as its own class, the same profile as `streak_kmix_profile` with residual none.

Pins: the class is registered; from the same weights it gives the parent's
profile exactly, masked pixels included; a T0 config with `qp.name` swapped
builds through `construct_integrator`, trains every profile parameter, holds
only theta0 and f, and given a T0 checkpoint reproduces the T0 model's rates.
"""

from __future__ import annotations

import copy
import pathlib

import pytest
import torch

from integrator.registry import REGISTRY
from integrator.utils.factory_utils import construct_integrator

ROOT = pathlib.Path(__file__).resolve().parents[1]
CFG = ROOT / "configs" / "sim_truth" / "mos025_m0_default_kmix_base.yaml"
B, SIDE = 6, 25
P = SIDE * SIDE
BEAM = (2074.5, 2181.5)
# arguments of the parent that only configure the learned-basis residual T0 freezes
PARENT_ONLY = ("input_dim", "latent_dim", "init_std", "prior_scale", "residual")


@pytest.fixture
def batch():
    torch.manual_seed(0)
    x = torch.tensor([600.0, 3500.0, 2074.5, 900.0, 3000.0, 1500.0])
    y = torch.tensor([700.0, 900.0, 3600.0, 3400.0, 2181.5, 1200.0])
    counts = torch.poisson(torch.full((B, P), 20.0))
    counts[:, P // 2] += 400.0
    metadata = {
        "group_label": torch.zeros(B, dtype=torch.long),
        "xyzcal.px.0": x,
        "xyzcal.px.1": y,
        "bbox.0": torch.floor(x) - SIDE // 2,
        "bbox.2": torch.floor(y) - SIDE // 2,
        "d": torch.full((B,), 2.0),
        "wavelength": torch.tensor([1.02, 1.05, 1.1, 1.13, 1.16, 1.18]),
    }
    mask = torch.ones(B, P, 1)
    mask[0, :40] = 0.0  # a masked edge, so the per-pixel normalisation is exercised
    return counts, counts.clone().unsqueeze(-1), mask, metadata


def _t0_cfg() -> dict:
    yaml = pytest.importorskip("yaml")
    if not CFG.is_file():
        pytest.skip(f"no {CFG}")
    return yaml.safe_load(CFG.read_text())


def _as_new(cfg: dict) -> dict:
    cfg = copy.deepcopy(cfg)
    qp = cfg["surrogates"]["qp"]
    qp["name"] = "streak_kmix_t0_profile"
    for k in PARENT_ONLY:
        qp["args"].pop(k, None)
    return cfg


def test_is_registered():
    assert "streak_kmix_t0_profile" in REGISTRY["surrogates"]


@pytest.mark.parametrize("over", [{}, dict(init_grid_scale=0.5, geom_hidden=128), dict(n_components=5)])
def test_same_profile_as_the_parent_from_the_same_weights(over, batch):
    common = dict(output_dim=P, beam_center=BEAM, profile_shape=(1, SIDE, SIDE),
                  lambda_min=1.01, lambda_max=1.19, **over)
    torch.manual_seed(1)
    old = REGISTRY["surrogates"]["streak_kmix_profile"](input_dim=32, latent_dim=12, residual="none", **common)
    with torch.no_grad():  # move f off its near-zero start so the comparison is not trivial
        for p in old.shape_head.parameters():
            p.normal_(0, 0.3)
    new = REGISTRY["surrogates"]["streak_kmix_t0_profile"](**common)
    missing, unexpected = new.load_state_dict(old.state_dict(), strict=False)
    assert not missing
    assert all(k.startswith(("loc_head", "scale_head", "decoder")) for k in unexpected)
    _, _, mask, metadata = batch
    x = torch.randn(B, 32)
    a = old(x, mc_samples=4, metadata=metadata, mask=mask[..., 0])
    b = new(x, mc_samples=4, metadata=metadata, mask=mask[..., 0])
    torch.testing.assert_close(b.mean_profile, a.mean_profile, rtol=1e-5, atol=1e-7)
    torch.testing.assert_close(b.zp, a.zp, rtol=1e-5, atol=1e-7)
    torch.testing.assert_close(b.kl, a.kl)
    assert float(b.mean_profile[0, :40].detach().abs().max()) == 0.0
    torch.testing.assert_close(b.mean_profile.sum(-1), torch.ones(B))


def test_builds_through_the_factory_and_trains_only_theta0_and_f(batch):
    model = construct_integrator(_as_new(_t0_cfg())).train()
    qp = model.surrogates["qp"]
    assert type(qp).__name__ == "StreakKMixT0ProfileSurrogate"
    names = {n.split(".")[0] for n, _ in qp.named_parameters()}
    assert names == {"theta0", "shape_head"}
    assert sum(p.numel() for p in qp.parameters()) == 11 + (9 * 32 + 32) + (32 * 32 + 32) + (32 * 11 + 11)
    counts, shoebox, mask, metadata = batch
    out = model(counts, shoebox, mask, metadata)
    out["forward_out"]["rates"].sum().backward()
    dead = [n for n, p in qp.named_parameters() if p.grad is None or float(p.grad.abs().sum()) == 0]
    assert not dead


def test_reproduces_a_t0_model_from_its_checkpoint(batch):
    cfg = _t0_cfg()
    torch.manual_seed(2)
    old = construct_integrator(cfg).eval()
    new = construct_integrator(_as_new(cfg)).eval()
    missing, unexpected = new.load_state_dict(old.state_dict(), strict=False)
    assert not missing
    assert all(".qp." in k and k.split(".qp.")[1].startswith(("loc_head", "scale_head", "decoder")) for k in unexpected)
    counts, shoebox, mask, metadata = batch
    outs = []
    for m in (old, new):
        torch.manual_seed(3)  # the same Monte Carlo draws for both
        with torch.no_grad():
            outs.append(m(counts, shoebox, mask, metadata)["forward_out"])
    torch.testing.assert_close(outs[1]["rates"], outs[0]["rates"], rtol=1e-5, atol=1e-6)
