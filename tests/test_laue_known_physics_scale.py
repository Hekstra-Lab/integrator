"""`LaueKnownPhysicsScale`: log s = log G(lambda) + log P, P with its physical sign.

The decomposition of mos005's true scale (`true_scale_decomposition.py
--within-reflection`) found the spectrum and the polarisation, entering as P^1.00,
and nothing else smooth. These tests pin the polarisation term to the Kahn factor
computed from unit vectors, its sign (it multiplies the rate, the opposite of
`LaueSpectralScale(polarization=True)`), the spectrum warm start, and the build
through `construct_integrator`.
"""

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from integrator.model.scaling.chebyshev_scale import (
    LaueKnownPhysicsScale,
    LaueSpectralScale,
)

ROOT = Path(__file__).resolve().parents[1]
BEAM = (2074.5, 2181.5)
PIX_MM, DIST_MM = 0.075, 169.8


def _geometry(n=500, seed=0):
    """Detector positions, and the lambda, d that put each at its true 2 theta."""
    g = np.random.default_rng(seed)
    x = g.uniform(0, 4148, n)
    y = g.uniform(0, 4362, n)
    lab = np.stack([(x - BEAM[0]) * PIX_MM, -(y - BEAM[1]) * PIX_MM, np.full(n, -DIST_MM)], 1)
    u = lab / np.linalg.norm(lab, axis=1, keepdims=True)
    two_theta = np.arccos(np.clip(u @ np.array([0.0, 0.0, -1.0]), -1, 1))
    lam = g.uniform(1.02, 1.18, n)
    d = lam / (2 * np.sin(two_theta / 2))
    return x, y, lam, d, u


def _t(*a):
    return [torch.as_tensor(v, dtype=torch.float32) for v in a]


def test_the_polarisation_is_the_kahn_factor():
    """Against f (1 - (u.e)^2) + (1 - f)(1 - (u.n)^2), E along the fast axis."""
    x, y, lam, d, u = _geometry()
    f = 0.999
    e, n = np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])
    want = np.log(f * (1 - (u @ e) ** 2) + (1 - f) * (1 - (u @ n) ** 2))
    s = LaueKnownPhysicsScale(polarisation_fraction=f, e_axis_deg=0.0, beam_center=list(BEAM),
                              lambda_min=1.01, lambda_max=1.19, degree=6)
    got = s.log_polarisation(*_t(lam, x, y, d)).numpy()
    assert np.allclose(got, want, atol=1e-4)


def test_the_polarisation_multiplies_the_rate():
    """Scattering along the electric vector is suppressed: P < 1 there, P = 1 along the beam."""
    s = LaueKnownPhysicsScale(polarisation_fraction=1.0, beam_center=list(BEAM),
                              lambda_min=1.01, lambda_max=1.19, degree=6)
    lam = torch.tensor([1.1, 1.1])
    # 2 theta = 90 deg along +x (the electric vector), and straight through
    d = lam / (2 * math.sin(math.pi / 4))
    x = torch.tensor([BEAM[0] + 3000.0, BEAM[0]])
    y = torch.tensor([BEAM[1], BEAM[1]])
    d = torch.tensor([float(d[0]), 1e6])
    P = torch.exp(s.log_polarisation(lam, x, y, d))
    assert float(P[0]) < 1e-3 and abs(float(P[1]) - 1.0) < 1e-6
    # with a zero spectrum the whole scale is P, so s < 1 where P < 1
    assert float(s(lam, x, y, d)[0]) < 1e-3
    # the parent's polarization term is the inverse, which is why this class exists
    p = LaueSpectralScale(polarization=True, polarization_fraction=1.0, beam_center=list(BEAM),
                          lambda_min=1.01, lambda_max=1.19, degree=6)
    assert float(p(lam, x, y, d)[0]) > 1.0


def test_the_spectrum_starts_at_the_file(tmp_path):
    lam = np.linspace(1.0, 1.2, 201)
    inten = np.exp(-((lam - 1.1) / 0.04) ** 2) + 0.05
    f = tmp_path / "spec.csv"
    np.savetxt(f, np.column_stack([lam, inten]), delimiter=",", header="wavelength,intensity", comments="")
    s = LaueKnownPhysicsScale(spectrum_file=str(f), lambda_min=1.01, lambda_max=1.19, degree=12,
                              beam_center=list(BEAM), freeze_spectrum=True)
    grid = torch.linspace(1.02, 1.18, 50)
    got = s.spectrum.get_log_G(grid).detach().numpy()
    want = np.log(np.interp(grid.numpy(), lam, inten))
    assert np.max(np.abs(got - want)) < 0.05
    assert not s.spectrum.c.requires_grad


def test_outside_the_measured_spectrum_g_is_the_edge_value(tmp_path):
    """mos005's file stops at 1.020 A while observations reach 1.0126 A."""
    lam = np.linspace(1.02, 1.18, 161)
    inten = np.exp(-((lam - 1.1) / 0.04) ** 2) + 0.02
    f = tmp_path / "spec.csv"
    np.savetxt(f, np.column_stack([lam, inten]), delimiter=",", header="wavelength,intensity", comments="")
    s = LaueKnownPhysicsScale(spectrum_file=str(f), lambda_min=1.01, lambda_max=1.19, degree=40,
                              beam_center=list(BEAM))
    with torch.no_grad():
        g = s.log_G(torch.tensor([1.005, 1.0126, 1.02, 1.18, 1.1881, 1.195]))
    assert torch.allclose(g[:2], g[2].expand(2)) and torch.allclose(g[4:], g[3].expand(2))
    assert torch.all(g.abs() < 6)


def test_nothing_else_is_free():
    s = LaueKnownPhysicsScale(lambda_min=1.01, lambda_max=1.19, degree=10, beam_center=list(BEAM))
    assert [n for n, p in s.named_parameters() if p.requires_grad] == ["spectrum.c"]
    assert s.residual is None


def test_lorentz_d2_multiplies_by_d_squared():
    kw = dict(lambda_min=1.01, lambda_max=1.19, degree=6, beam_center=list(BEAM))
    a, b = LaueKnownPhysicsScale(**kw), LaueKnownPhysicsScale(lorentz_d2=True, **kw)
    lam, x, y = torch.tensor([1.1, 1.1]), torch.tensor([100.0, 100.0]), torch.tensor([200.0, 200.0])
    d = torch.tensor([2.0, 4.0])
    ratio = b(lam, x, y, d) / a(lam, x, y, d)
    assert torch.allclose(ratio, d**2)


def test_the_spectrum_mlp_depends_on_lambda_alone_and_starts_flat():
    s = LaueKnownPhysicsScale(spectrum_mlp=True, lambda_min=1.01, lambda_max=1.19, degree=6,
                              beam_center=list(BEAM), polarisation_fraction=0.5)
    lam = torch.linspace(1.02, 1.18, 7)
    assert torch.allclose(s.log_G(lam), torch.zeros(7))
    free = [n for n, p in s.named_parameters() if p.requires_grad]
    assert free and all(n.startswith("spectrum_net.") for n in free)
    with torch.no_grad():
        for p in s.spectrum_net.parameters():
            p.add_(0.1)
    g1 = s.log_G(torch.tensor([1.1]))
    assert float(g1.abs()) > 0  # it learns, and only lambda goes in


def test_the_keys_default_off():
    from dataclasses import fields

    from integrator.configs.integrator import IntegratorCfg

    f = {x.name: x for x in fields(IntegratorCfg)}
    assert f["scale_laue_known_physics"].default is False
    assert f["scale_known_spectrum_file"].default is None
    assert f["scale_known_lorentz_d2"].default is False
    assert f["scale_known_spectrum_mlp"].default is False


def test_it_reaches_the_merge_through_the_factory():
    """Per the repo rule: a new config is tested through `construct_integrator`."""
    import yaml

    from integrator.utils.factory_utils import construct_integrator

    cfg = yaml.safe_load((ROOT / "tests" / "configs" / "sim_laue_physical.yaml").read_text())
    args = cfg["integrator"]["args"]
    args["scale_laue_physical"] = False
    args["scale_laue_known_physics"] = True
    args["scale_known_polarisation_fraction"] = 0.999
    model = construct_integrator(cfg)
    assert isinstance(model.scale_fn, LaueKnownPhysicsScale)
    meta = {
        "wavelength": torch.tensor([1.05, 1.15]),
        "xyzcal.px.0": torch.tensor([100.0, 3000.0]),
        "xyzcal.px.1": torch.tensor([200.0, 1000.0]),
        "d": torch.tensor([2.0, 3.0]),
    }
    s = model._get_scale(meta, torch.device("cpu"))
    assert s.shape == (2,) and torch.all(s > 0)


def test_mlp_inputs_default_is_lambda_alone_and_unchanged():
    kw = dict(spectrum_mlp=True, lambda_min=1.01, lambda_max=1.19, degree=6, beam_center=list(BEAM))
    a = LaueKnownPhysicsScale(**kw)
    b = LaueKnownPhysicsScale(spectrum_mlp_inputs=["lambda"], **kw)
    assert a.mlp_inputs == ["lambda"]
    assert a.spectrum_net[0].in_features == 1
    assert list(a.state_dict()) == list(b.state_dict())


@pytest.mark.parametrize("inputs,width", [(["lambda", "x", "y"], 3), (["lambda", "phi"], 3),
                                          (["lambda", "r", "d"], 3)])
def test_mlp_inputs_widen_the_net_and_start_flat(inputs, width):
    s = LaueKnownPhysicsScale(spectrum_mlp=True, spectrum_mlp_inputs=inputs, lambda_min=1.01, lambda_max=1.19,
                              degree=6, beam_center=list(BEAM), r_max=1721.0, d_min=1.63)
    assert s.spectrum_net[0].in_features == width
    lam, x, y, d = (torch.tensor([1.05, 1.15]), torch.tensor([100.0, 3000.0]), torch.tensor([200.0, 1000.0]),
                    torch.tensor([2.0, 3.0]))
    assert torch.allclose(s.log_G(lam, x, y, d), torch.zeros(2))
    with torch.no_grad():
        for p in s.spectrum_net.parameters():
            p.add_(0.1)
    # with lambda held, a different detector position changes G when position is an input
    g = s.log_G(torch.tensor([1.1, 1.1]), torch.tensor([100.0, 3000.0]), torch.tensor([200.0, 1000.0]),
                torch.tensor([2.0, 3.0]))
    assert float((g[0] - g[1]).abs()) > 0


def test_phi_input_is_blind_to_radius():
    s = LaueKnownPhysicsScale(spectrum_mlp=True, spectrum_mlp_inputs=["lambda", "phi"], lambda_min=1.01,
                              lambda_max=1.19, degree=6, beam_center=list(BEAM))
    with torch.no_grad():
        for p in s.spectrum_net.parameters():
            p.add_(0.1)
    cx, cy = BEAM
    lam = torch.tensor([1.1, 1.1])
    x = torch.tensor([cx + 100.0, cx + 1000.0])
    y = torch.tensor([cy + 100.0, cy + 1000.0])  # same azimuth, ten times the radius
    g = s.log_G(lam, x, y, torch.tensor([2.0, 5.0]))
    assert torch.allclose(g[0], g[1])


def test_mlp_inputs_are_checked():
    kw = dict(lambda_min=1.01, lambda_max=1.19, degree=6, beam_center=list(BEAM))
    with pytest.raises(ValueError):
        LaueKnownPhysicsScale(spectrum_mlp=True, spectrum_mlp_inputs=["lambda", "z"], **kw)
    with pytest.raises(ValueError):
        LaueKnownPhysicsScale(spectrum_mlp_inputs=["lambda", "x"], **kw)


def test_mlp_inputs_key_defaults_off_and_reaches_the_scale_through_the_factory():
    from dataclasses import fields

    import yaml

    from integrator.configs.integrator import IntegratorCfg
    from integrator.utils.factory_utils import construct_integrator

    assert {x.name: x for x in fields(IntegratorCfg)}["scale_known_mlp_inputs"].default is None
    cfg = yaml.safe_load((ROOT / "tests" / "configs" / "sim_laue_physical.yaml").read_text())
    args = cfg["integrator"]["args"]
    args.update(scale_laue_physical=False, scale_laue_known_physics=True, scale_known_lorentz_d2=True,
                scale_known_spectrum_mlp=True, scale_known_mlp_inputs=["lambda", "phi"])
    model = construct_integrator(cfg)
    assert model.scale_fn.mlp_inputs == ["lambda", "phi"]
    assert model.scale_fn.spectrum_net[0].in_features == 3
    meta = {"wavelength": torch.tensor([1.05, 1.15]), "xyzcal.px.0": torch.tensor([100.0, 3000.0]),
            "xyzcal.px.1": torch.tensor([200.0, 1000.0]), "d": torch.tensor([2.0, 3.0])}
    s = model._get_scale(meta, torch.device("cpu"))
    assert s.shape == (2,) and torch.all(s > 0)
    s.sum().backward()
    assert model.scale_fn.spectrum_net[-1].weight.grad is not None
