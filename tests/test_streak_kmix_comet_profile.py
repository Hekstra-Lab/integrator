"""`streak_kmix_comet_profile`: T0 with per-component centre offsets, built through the factory.

Pins: registered; with every offset at 0 it is T0 with the same K, exactly, and
the penalty is 0; the 41 x 41 configs build through `construct_integrator`, train
every profile parameter including the offset slots, and have no learned-basis
heads; an offset makes the profile skewed along the streak, which no T0
profile can be; `offsets: u` holds the across offsets at 0; the penalty is
sum (o / offset_prior_sd)^2 / 2.
"""

from __future__ import annotations

import math
import pathlib

import pytest
import torch

from integrator.registry import REGISTRY
from integrator.utils.factory_utils import construct_integrator

ROOT = pathlib.Path(__file__).resolve().parents[1]
CFG = ROOT / "configs" / "sim_truth"
B, SIDE = 6, 41
P = SIDE * SIDE
BEAM = (2074.5, 2181.5)
COMMON = dict(output_dim=P, beam_center=BEAM, profile_shape=(1, SIDE, SIDE), lambda_min=1.01, lambda_max=1.19)


@pytest.fixture
def batch():
    torch.manual_seed(0)
    x = torch.tensor([600.0, 3500.0, 2074.5, 900.0, 3000.0, 1500.0])
    y = torch.tensor([700.0, 900.0, 3600.0, 3400.0, 2181.5, 1200.0])
    counts = torch.poisson(torch.full((B, P), 20.0))
    counts[:, P // 2] += 400.0
    counts[:, P // 2 + 3] += 150.0  # a lopsided spot, so the offsets have something to fit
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
    mask[0, :60] = 0.0
    return counts, counts.clone().unsqueeze(-1), mask, metadata


def _load(name):
    yaml = pytest.importorskip("yaml")
    path = CFG / f"{name}.yaml"
    if not path.is_file():
        pytest.skip(f"no {path}")
    return yaml.safe_load(path.read_text())


def test_is_registered():
    assert "streak_kmix_comet_profile" in REGISTRY["surrogates"]


@pytest.mark.parametrize("K", [3, 5])
def test_zero_offsets_is_t0(K, batch):
    torch.manual_seed(1)
    comet = REGISTRY["surrogates"]["streak_kmix_comet_profile"](n_components=K, **COMMON)
    t0 = REGISTRY["surrogates"]["streak_kmix_t0_profile"](n_components=K, **COMMON)
    n = 3 * K + 2
    with torch.no_grad():
        for p in comet.shape_head.parameters():
            p.normal_(0, 0.3)
        comet.shape_head[-1].weight[n:] = 0
        comet.shape_head[-1].bias[n:] = 0
        comet.theta0[n:] = 0
        t0.theta0.copy_(comet.theta0[:n])
        for i in (0, 2):
            t0.shape_head[i].load_state_dict(comet.shape_head[i].state_dict())
        t0.shape_head[-1].weight.copy_(comet.shape_head[-1].weight[:n])
        t0.shape_head[-1].bias.copy_(comet.shape_head[-1].bias[:n])
    _, _, mask, metadata = batch
    x = torch.randn(B, 32)
    a = t0(x, mc_samples=2, metadata=metadata, mask=mask[..., 0])
    b = comet(x, mc_samples=2, metadata=metadata, mask=mask[..., 0])
    torch.testing.assert_close(b.mean_profile, a.mean_profile, rtol=1e-6, atol=1e-8)
    torch.testing.assert_close(b.kl, torch.zeros(B))


@pytest.mark.parametrize("name", ["mos010_default41_comet", "mos025_m0_default41_comet", "mos050_m0_default41_comet"])
def test_builds_through_the_factory_and_trains_every_profile_parameter(name, batch):
    model = construct_integrator(_load(name)).train()
    qp = model.surrogates["qp"]
    assert type(qp).__name__ == "StreakKMixCometProfileSurrogate"
    assert qp.K == 5 and qp.offsets == "uv"
    assert {n.split(".")[0] for n, _ in qp.named_parameters()} == {"theta0", "shape_head"}
    assert qp.theta0.numel() == 5 * 5 + 2
    counts, shoebox, mask, metadata = batch
    out = model(counts, shoebox, mask, metadata)
    out["forward_out"]["rates"].sum().backward()
    dead = [n for n, p in qp.named_parameters() if p.grad is None or float(p.grad.abs().sum()) == 0]
    assert not dead
    off_rows = qp.shape_head[-1].weight.grad[3 * 5 + 2:]
    assert float(off_rows.abs().sum()) > 0


def _skew_u(p, phi, side):
    p = p.reshape(side, side).double()
    yy, xx = torch.meshgrid(torch.arange(side, dtype=torch.float64), torch.arange(side, dtype=torch.float64), indexing="ij")
    mx, my = float((p * xx).sum()), float((p * yy).sum())
    u = (xx - mx) * math.cos(phi) + (yy - my) * math.sin(phi)
    return float((p * u**3).sum() / (p * u**2).sum() ** 1.5)


def test_an_offset_skews_the_profile_along_the_streak(batch):
    torch.manual_seed(2)
    qp = REGISTRY["surrogates"]["streak_kmix_comet_profile"](n_components=3, **COMMON)
    _, _, mask, metadata = batch
    x = torch.zeros(B, 32)
    with torch.no_grad():
        sym = qp(x, metadata=metadata).mean_profile
        qp.theta0[3 * 3 + 2] = 3.0  # component 0 (the narrowest) 3 px out along the streak
        com = qp(x, metadata=metadata).mean_profile
    phi = math.atan2(float(metadata["xyzcal.px.1"][1]) - BEAM[1], float(metadata["xyzcal.px.0"][1]) - BEAM[0])
    assert abs(_skew_u(sym[1], phi, SIDE)) < 0.05
    assert abs(_skew_u(com[1], phi, SIDE)) > 0.2


def test_offsets_u_holds_the_across_offsets_at_zero_and_the_penalty(batch):
    qp = REGISTRY["surrogates"]["streak_kmix_comet_profile"](n_components=3, offsets="u", offset_prior_sd=2.0, **COMMON)
    _, _, mask, metadata = batch
    with torch.no_grad():
        qp.theta0[3 * 3 + 2:] = 1.0
        th = qp.theta0 + qp.shape_head(torch.zeros(B, 9))
        ou, ov = qp.offsets_px(th)
        out = qp(torch.zeros(B, 32), metadata=metadata)
    assert float(ov.abs().max()) == 0.0 and float(ou.abs().min()) > 0.5
    feats_pen = 0.5 * ((ou / 2.0) ** 2).sum(-1)
    assert float(out.kl.min()) > 0
    torch.testing.assert_close(out.kl.mean(), feats_pen.mean(), rtol=0.05, atol=1e-3)
