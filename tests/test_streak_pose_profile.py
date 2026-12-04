"""`streak_pose_profile`: `streak_kmix_pose_profile` rewritten with theta0 as the last bias, one render per sample.

Pins: registered; with `streak_kmix_pose_profile`'s parameters mapped across
(bias = theta0 + bias, pose heads stacked) the profile at any pose z is the
same; at initialisation the KL is 0 and the mean profile is the z = 0 profile;
the KL is the closed form against N(0, I); `zp` carries one profile per Monte
Carlo sample; the three configs (mos005, mos010, hewl1118) build through `construct_integrator`, and one
backward step reaches every parameter of the profile model and the profile
encoder.
"""

from __future__ import annotations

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


def _new(**kw):
    return REGISTRY["surrogates"]["streak_pose_profile"](input_dim=32, **COMMON, **kw)


def test_is_registered():
    assert "streak_pose_profile" in REGISTRY["surrogates"]


def test_same_profile_as_streak_kmix_pose_at_any_pose(batch):
    torch.manual_seed(1)
    old = REGISTRY["surrogates"]["streak_kmix_pose_profile"](input_dim=32, **COMMON, pose_sd_psi_deg=5.0)
    new = _new(pose_sd_psi_deg=5.0)
    with torch.no_grad():
        for p in old.shape_head.parameters():
            p.normal_(0, 0.3)
        old.theta0.normal_(0, 0.5)
        new.shape_head.load_state_dict(old.shape_head.state_dict())
        new.shape_head[-1].bias.copy_(old.theta0 + old.shape_head[-1].bias)
    _, _, mask, md = batch
    x = torch.randn(B, 32)
    z = torch.randn(4, B, 3)
    with torch.no_grad():
        a = old.profile_at(md, mask[..., 0], z, x)
        b = new.profile(md, mask[..., 0], z, x)
    torch.testing.assert_close(b, a, rtol=1e-5, atol=1e-7)


def test_initial_kl_is_zero_and_mean_profile_is_zero_pose(batch):
    new = _new()
    _, _, mask, md = batch
    x = torch.zeros(B, 32)
    with torch.no_grad():
        out = new(x, mc_samples=5, metadata=md, mask=mask[..., 0])
        p0 = new.profile(md, mask[..., 0], torch.zeros(1, B, 3), x)[0]
    torch.testing.assert_close(out.kl, torch.zeros(B), atol=1e-3, rtol=0)
    torch.testing.assert_close(out.mean_profile, p0, rtol=1e-3, atol=1e-6)
    assert out.zp.shape == (5, B, P)
    torch.testing.assert_close(out.zp.sum(-1), torch.ones(5, B))
    assert float(out.zp[:, 0, :60].abs().max()) == 0.0


def test_kl_is_the_closed_form(batch):
    new = _new()
    _, _, mask, md = batch
    x = torch.randn(B, 32)
    with torch.no_grad():
        new.pose_head.weight.normal_(0, 0.2)
        q = new.posterior(x)
        out = new(x, mc_samples=2, metadata=md, mask=mask[..., 0])
    mu, s = q.loc, q.scale
    want = 0.5 * (mu**2 + s**2 - 1 - 2 * s.log()).sum(-1)
    torch.testing.assert_close(out.kl, want)
    assert float(out.kl.min()) > 0


@pytest.mark.parametrize(
    "path",
    [CFG / "mos005_m0_default_streak_pose.yaml", CFG / "mos010_default_streak_pose.yaml", ROOT / "configs" / "poly" / "hewl1118_streak_pose.yaml"],
    ids=lambda p: p.stem,
)
def test_builds_through_the_factory_and_trains_profile_and_encoder(path, batch):
    yaml = pytest.importorskip("yaml")
    assert path.is_file(), path
    model = construct_integrator(yaml.safe_load(path.read_text())).train()
    qp = model.surrogates["qp"]
    assert type(qp).__name__ == "StreakPoseProfileSurrogate"
    counts, shoebox, mask, md = batch
    out = model(counts, shoebox, mask, md)
    out["forward_out"]["rates"].sum().backward()
    dead = [n for n, p in qp.named_parameters() if p.grad is None or float(p.grad.abs().sum()) == 0]
    assert not dead, dead
    enc = model.encoders["profile"]
    assert enc is not None
    g = sum(float(p.grad.abs().sum()) for p in enc.parameters() if p.grad is not None)
    assert g > 0


# ---- streak_pose_profile_3d: rotation data, (D, H, W) = (3, 21, 21) ----

D3, S3 = 3, 21
P3 = D3 * S3 * S3
BEAM3 = (2039.5, 2194.7)


def _metadata3(t=None, zeta=None):
    x = torch.tensor([600.0, 3500.0, 2039.5, 900.0, 3000.0, 1500.0])
    y = torch.tensor([700.0, 900.0, 3600.0, 3400.0, 2194.7, 1200.0])
    z0 = torch.tensor([100.0, 200.0, 300.0, 400.0, 500.0, 600.0])
    t = torch.full((B,), 1.5) if t is None else t
    return {
        "xyzcal.px.0": x,
        "xyzcal.px.1": y,
        "xyzcal.px.2": z0 + t,
        "bbox.0": torch.floor(x) - S3 // 2,
        "bbox.2": torch.floor(y) - S3 // 2,
        "bbox.4": z0,
        "zeta": torch.tensor([0.9, -0.5, 0.3, -0.8, 1.0, 0.2]) if zeta is None else zeta,
        "d": torch.full((B,), 2.0),
        "lp": torch.full((B,), 0.6),
        "group_label": torch.zeros(B, dtype=torch.long),
    }


def _new3(**kw):
    return REGISTRY["surrogates"]["streak_pose_profile_3d"](
        input_dim=32, beam_center=BEAM3, output_dim=P3, profile_shape=(D3, S3, S3), **kw
    )


def _frame_mass(p):
    return p.reshape(*p.shape[:-1], D3, S3 * S3).sum(-1)


def test_3d_is_registered():
    assert "streak_pose_profile_3d" in REGISTRY["surrogates"]


def test_3d_frame_split_follows_the_frame_edges():
    # a rocking width far below one frame: centroid mid-frame -> one frame, on an edge -> half each
    m = _new3(frame_width_init=0.02)
    z = torch.zeros(1, B, 4)
    x = torch.zeros(B, 32)
    one = torch.ones(B)
    with torch.no_grad():
        mid = _frame_mass(m.profile(_metadata3(t=1.5 * one, zeta=one), None, z, x))[0]
        edge = _frame_mass(m.profile(_metadata3(t=1.0 * one, zeta=one), None, z, x))[0]
    torch.testing.assert_close(mid[:, 1], torch.ones(B), atol=1e-3, rtol=0)
    torch.testing.assert_close(edge[:, :2], torch.full((B, 2), 0.5), atol=1e-3, rtol=0)


def test_3d_rocking_width_scales_as_one_over_zeta():
    # frame mass outside the centre frame for a Gaussian of sd s centred mid-frame is 2 Phi(-0.5 / s)
    m = _new3(frame_width_init=0.2)
    z = torch.zeros(1, B, 4)
    x = torch.zeros(B, 32)
    zeta = torch.tensor([1.0, 0.5, 0.25, -1.0, -0.5, -0.25])
    with torch.no_grad():
        p = m.profile(_metadata3(zeta=zeta), None, z, x)[0]
    out = 1 - _frame_mass(p)[:, 1]
    s = 0.2 / zeta.abs()
    s = m.cap_t * torch.tanh(s / m.cap_t)
    full = torch.special.ndtr(1.5 / s) - torch.special.ndtr(-1.5 / s)  # mass inside the three-frame box
    want = (full - (torch.special.ndtr(0.5 / s) - torch.special.ndtr(-0.5 / s))) / full
    torch.testing.assert_close(out, want, atol=2e-3, rtol=0)


def test_3d_initial_kl_is_zero_and_profile_is_normalised():
    m = _new3()
    md = _metadata3()
    mask = torch.ones(B, P3)
    mask[0, :100] = 0.0
    x = torch.zeros(B, 32)
    with torch.no_grad():
        out = m(x, mc_samples=5, metadata=md, mask=mask)
        p0 = m.profile(md, mask, torch.zeros(1, B, 4), x)[0]
    torch.testing.assert_close(out.kl, torch.zeros(B), atol=1e-3, rtol=0)
    torch.testing.assert_close(out.mean_profile, p0, rtol=1e-3, atol=1e-6)
    assert out.zp.shape == (5, B, P3)
    torch.testing.assert_close(out.zp.sum(-1), torch.ones(5, B))
    assert float(out.zp[:, 0, :100].abs().max()) == 0.0


def test_3d_kl_is_the_closed_form():
    m = _new3()
    x = torch.randn(B, 32)
    with torch.no_grad():
        m.pose_head.weight.normal_(0, 0.2)
        q = m.posterior(x)
        out = m(x, mc_samples=2, metadata=_metadata3(), mask=torch.ones(B, P3))
    assert q.loc.shape == (B, 4)
    want = 0.5 * (q.loc**2 + q.scale**2 - 1 - 2 * q.scale.log()).sum(-1)
    torch.testing.assert_close(out.kl, want)


def test_3d_builds_through_the_factory_and_trains_profile_and_encoder():
    yaml = pytest.importorskip("yaml")
    path = ROOT / "configs" / "mono" / "hewl9b7c_streak_pose_3d.yaml"
    model = construct_integrator(yaml.safe_load(path.read_text())).train()
    qp = model.surrogates["qp"]
    assert type(qp).__name__ == "StreakPoseProfile3D"
    assert qp.profile_shape == (D3, S3, S3)
    model._build_optimizer()  # optimizer keys must match the parameters this surrogate has
    torch.manual_seed(0)
    counts = torch.poisson(torch.full((B, P3), 2.0))
    counts[:, S3 * S3 + (S3 * S3) // 2] += 300.0
    mask = torch.ones(B, P3, 1)
    out = model(counts, counts.clone().unsqueeze(-1), mask, _metadata3())
    out["forward_out"]["rates"].sum().backward()
    dead = [n for n, p in qp.named_parameters() if p.grad is None or float(p.grad.abs().sum()) == 0]
    assert not dead, dead
    enc = model.encoders["profile"]
    assert sum(float(p.grad.abs().sum()) for p in enc.parameters() if p.grad is not None) > 0
