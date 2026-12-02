"""`streak_kmix_pose_profile`: T0 with a per-reflection centre and streak-direction perturbation under N(0, 1).

Pins: registered; at z = 0 the profile is T0's with the same parameters, exactly;
at initialisation (x = 0) the KL is 0 and the mean profile is T0's; z_u moves the
centroid by pose_sd_u px along the streak and z_v by pose_sd_v across it; z_psi
turns the principal axis by pose_sd_psi_deg * z_psi; the KL is the closed form
against N(0, I); the two configs build through `construct_integrator`, and one
backward step reaches every parameter of the profile model and the profile
encoder, which T0 never trains.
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
B, SIDE = 6, 25
P = SIDE * SIDE
BEAM = (2074.5, 2181.5)
COMMON = dict(output_dim=P, beam_center=BEAM, profile_shape=(1, SIDE, SIDE), lambda_min=1.01, lambda_max=1.19)


def _metadata():
    x = torch.tensor([600.0, 3500.0, 2074.5, 900.0, 3000.0, 1500.0])
    y = torch.tensor([700.0, 900.0, 3600.0, 3400.0, 2181.5, 1200.0])
    return {
        "group_label": torch.zeros(B, dtype=torch.long),
        "xyzcal.px.0": x,
        "xyzcal.px.1": y,
        "bbox.0": torch.floor(x) - SIDE // 2,
        "bbox.2": torch.floor(y) - SIDE // 2,
        "d": torch.full((B,), 2.0),
        "wavelength": torch.tensor([1.02, 1.05, 1.1, 1.13, 1.16, 1.18]),
    }


@pytest.fixture
def batch():
    torch.manual_seed(0)
    counts = torch.poisson(torch.full((B, P), 20.0))
    counts[:, P // 2] += 400.0
    mask = torch.ones(B, P, 1)
    mask[0, :60] = 0.0
    return counts, counts.clone().unsqueeze(-1), mask, _metadata()


def _pose(**kw):
    return REGISTRY["surrogates"]["streak_kmix_pose_profile"](input_dim=32, **COMMON, **kw)


def _moments(p, phi):
    p = p.reshape(SIDE, SIDE).double()
    yy, xx = torch.meshgrid(torch.arange(SIDE, dtype=torch.float64), torch.arange(SIDE, dtype=torch.float64), indexing="ij")
    mx, my = float((p * xx).sum()), float((p * yy).sum())
    X, Y = xx - mx, yy - my
    C = torch.tensor([[float((p * X * X).sum()), float((p * X * Y).sum())], [float((p * X * Y).sum()), float((p * Y * Y).sum())]])
    w, V = torch.linalg.eigh(C)
    axis = math.atan2(float(V[1, 1]), float(V[0, 1]))
    u = mx * math.cos(phi) + my * math.sin(phi)
    v = -mx * math.sin(phi) + my * math.cos(phi)
    return u, v, axis


def _phi(md, i):
    return math.atan2(float(md["xyzcal.px.1"][i]) - BEAM[1], float(md["xyzcal.px.0"][i]) - BEAM[0])


def test_is_registered():
    assert "streak_kmix_pose_profile" in REGISTRY["surrogates"]


def test_zero_pose_is_t0_and_initial_kl_is_zero(batch):
    torch.manual_seed(1)
    pose = _pose()
    t0 = REGISTRY["surrogates"]["streak_kmix_t0_profile"](**COMMON)
    with torch.no_grad():
        for p in pose.shape_head.parameters():
            p.normal_(0, 0.3)
        t0.load_state_dict({k: v for k, v in pose.state_dict().items() if k in t0.state_dict()})
    _, _, mask, md = batch
    x = torch.randn(B, 32)
    with torch.no_grad():
        a = t0.profile(md, mask[..., 0], x)
        b = pose.profile_at(md, mask[..., 0], torch.zeros(B, 3), x)
        out = pose(torch.zeros(B, 32), mc_samples=4, metadata=md, mask=mask[..., 0])
    torch.testing.assert_close(b, a, rtol=1e-6, atol=1e-8)
    torch.testing.assert_close(out.kl, torch.zeros(B), atol=1e-3, rtol=0)
    torch.testing.assert_close(out.mean_profile, a, rtol=1e-6, atol=1e-8)
    assert out.zp.shape == (4, B, P)


def test_centre_moves_by_pose_sd_times_z():
    pose = _pose(pose_sd_u=1.5, pose_sd_v=0.5)
    md = _metadata()
    x = torch.zeros(B, 32)
    i = 1
    with torch.no_grad():
        p0 = pose.profile_at(md, None, torch.zeros(B, 3), x)
        p1 = pose.profile_at(md, None, torch.tensor([[2.0, -2.0, 0.0]]).expand(B, 3), x)
    phi = _phi(md, i)
    u0, v0, _ = _moments(p0[i], phi)
    u1, v1, _ = _moments(p1[i], phi)
    assert abs((u1 - u0) - 3.0) < 0.15
    assert abs((v1 - v0) + 1.0) < 0.1


def test_z_psi_turns_the_axis():
    pose = _pose(pose_sd_psi_deg=5.0)
    md = _metadata()
    x = torch.zeros(B, 32)
    i = 1
    with torch.no_grad():
        p0 = pose.profile_at(md, None, torch.zeros(B, 3), x)
        p1 = pose.profile_at(md, None, torch.tensor([[0.0, 0.0, 2.0]]).expand(B, 3), x)
    _, _, a0 = _moments(p0[i], _phi(md, i))
    _, _, a1 = _moments(p1[i], _phi(md, i))
    turn = math.degrees((a1 - a0 + math.pi / 2) % math.pi - math.pi / 2)
    assert abs(turn - 10.0) < 1.0


def test_kl_is_the_closed_form(batch):
    pose = _pose()
    _, _, mask, md = batch
    x = torch.randn(B, 32)
    with torch.no_grad():
        pose.pose_delta.weight.normal_(0, 0.2)
        pose.pose_scale.weight.normal_(0, 0.2)
        delta, s = pose.q_pose(x)
        out = pose(x, mc_samples=2, metadata=md, mask=mask[..., 0])
    want = 0.5 * (delta**2 + s**2 - 1 - 2 * s.log()).sum(-1)
    torch.testing.assert_close(out.kl, want)
    assert float(out.kl.min()) > 0


@pytest.mark.parametrize("name", ["mos005_m0_default_pose", "mos010_default_pose"])
def test_builds_through_the_factory_and_trains_profile_and_encoder(name, batch):
    yaml = pytest.importorskip("yaml")
    path = CFG / f"{name}.yaml"
    assert path.is_file(), path
    model = construct_integrator(yaml.safe_load(path.read_text())).train()
    qp = model.surrogates["qp"]
    assert type(qp).__name__ == "StreakKMixPoseProfileSurrogate"
    counts, shoebox, mask, md = batch
    out = model(counts, shoebox, mask, md)
    out["forward_out"]["rates"].sum().backward()
    dead = [n for n, p in qp.named_parameters() if p.grad is None or float(p.grad.abs().sum()) == 0]
    assert not dead, dead
    enc = model.encoders["profile"]
    if enc is not None:
        g = sum(float(p.grad.abs().sum()) for p in enc.parameters() if p.grad is not None)
        assert g > 0
