"""`svae_collapsed_qp`: the collapsed bound with profile draws from the configured surrogate."""

from __future__ import annotations

import math
import pathlib

import pytest
import torch

from integrator.model.posterior.collapsed import collapsed, collapsed_log_z
from integrator.utils.factory_utils import construct_integrator

import test_gradient_health as gh
import test_streak_pose_profile as sp

ROOT = pathlib.Path(__file__).resolve().parents[1] / "configs"
MONO = ["mono/hewl9b7c_svae_collapsed_qp_f720.yaml", "mono/hewl9b7c_svae_collapsed_qp_sp3d_f720.yaml"]
LAUE = ["gate_arch/hewl1118_svae_collapsed_qp.yaml"]


def _model(rel):
    yaml = pytest.importorskip("yaml")
    cfg = yaml.safe_load((ROOT / rel).read_text())
    geom = dict(data_dim="3d", d=3, h=21, w=21) if rel in MONO else dict(data_dim="2d", d=1, h=25, w=25)
    for k, v in geom.items():
        cfg["integrator"]["args"].setdefault(k, v)
    cfg["integrator"]["args"]["predict_keys"] = ["qi_mean", "qi_var", "qbg_mean", "qbg_var"]
    torch.manual_seed(0)
    return construct_integrator(cfg)


def _batch(rel):
    if rel in MONO:
        c = sp._counts3(300.0)
        md = sp._metadata3()
        md.setdefault("group_label", torch.zeros(sp.B, dtype=torch.long))
        return c, c.clone().unsqueeze(-1), torch.ones(sp.B, sp.P3, 1), md
    return gh._batch()


@pytest.mark.parametrize("rel", MONO + LAUE)
def test_builds_trains_and_every_encoder_and_profile_parameter_gets_gradient(rel):
    m = _model(rel).train()
    out = m._step(_batch(rel), step="train")
    assert torch.isfinite(out["loss"])
    out["loss"].backward()
    mods = {"encoders.profile": m.encoders["profile"], "surrogates.qp": m.surrogates["qp"]}
    dead = [f"{k}.{n}" for k, mod in mods.items() for n, p in mod.named_parameters()
            if p.requires_grad and (p.grad is None or float(p.grad.abs().sum()) == 0)]
    assert not dead, dead
    # the signal encoder is not built: nothing reads the shoebox but the profile encoder
    assert not any(p.requires_grad for p in m.encoders["signal"].parameters())
    assert m.gate_head is None


@pytest.mark.parametrize("rel", MONO + LAUE)
def test_prediction_exports_a_positive_finite_posterior(rel):
    m = _model(rel).eval()
    with torch.inference_mode():
        out = m.predict_step(_batch(rel), 0)
    for k in ("qi_mean", "qi_var", "qbg_mean", "qbg_var"):
        assert torch.isfinite(out[k]).all() and (out[k] > 0).all(), k


def _brute_log_z(c, p, a_I, r_I, a_b, r_b, i_hi, b_hi, n=1500):
    """log Z on an n x n midpoint grid in sqrt(I), sqrt(b), with the same terms as `collapsed` (no log c!)."""
    u = (torch.arange(n, dtype=torch.float64) + 0.5) / n
    I, b = (u * math.sqrt(i_hi)) ** 2, (u * math.sqrt(b_hi)) ** 2
    lam = I[:, None, None] * p + b[None, :, None]
    ll = (c * torch.log(lam) - lam).sum(-1)
    lp = ((a_I - 1) * torch.log(I) - r_I * I + a_I * math.log(r_I) - math.lgamma(a_I))[:, None] \
        + ((a_b - 1) * torch.log(b) - r_b * b + a_b * math.log(r_b) - math.lgamma(a_b))[None, :]
    jac = torch.log(2 * u * math.sqrt(i_hi) / n * math.sqrt(i_hi))[:, None] \
        + torch.log(2 * u * math.sqrt(b_hi) / n * math.sqrt(b_hi))[None, :]
    return torch.logsumexp((ll + lp + jac).reshape(-1), 0)


def test_poisson_start_finds_a_bright_box_whose_profile_misfits_where_least_squares_does_not():
    torch.manual_seed(1)
    yy, xx = torch.meshgrid(torch.arange(21.0), torch.arange(21.0), indexing="ij")
    true = torch.exp(-((yy - 10) ** 2 + (xx - 10) ** 2) / (2 * 2.5**2)).reshape(-1)
    true = true / true.sum()
    model = torch.exp(-((yy - 10) ** 2 + (xx - 11) ** 2) / (2 * 1.2**2)).reshape(-1)
    model = model / model.sum()  # sharper and shifted: the 9b7c streak failure
    c = torch.poisson(8000.0 * true + 2.0).double()
    m = torch.ones_like(c)
    a = [torch.tensor([x], dtype=torch.float64) for x in (1.0, 1 / 5000, 1.0, 0.5)]
    ref = _brute_log_z(c, model.double(), 1.0, 1 / 5000, 1.0, 0.5, i_hi=16000.0, b_hi=40.0)
    lz_new, q_new = collapsed_log_z(c[None], m[None], model[None].double(), *a, grid=64, start="poisson", regrid=2)
    lz_old, q_old = collapsed_log_z(c[None], m[None], model[None].double(), *a, grid=64)
    assert abs(float(lz_new) - float(ref)) < 0.05
    assert float(lz_old) < float(ref) - 1.0  # the least-squares grid misses the mass


def test_defaults_of_collapsed_are_unchanged_by_the_new_options():
    torch.manual_seed(2)
    p = torch.softmax(torch.randn(4, 441, dtype=torch.float64), -1)
    c = torch.poisson(200 * p + 3.0)
    m = torch.ones_like(c)
    pri = [torch.full((4,), v, dtype=torch.float64) for v in (1.0, 0.01, 1.0, 0.3)]
    q0 = collapsed(c, m, p, *pri)
    q1 = collapsed(c, m, p, *pri, start="lsq", regrid=0)
    torch.testing.assert_close(q0.log_z, q1.log_z, rtol=0, atol=0)
    torch.testing.assert_close(q0.w, q1.w, rtol=0, atol=0)


def _model_with(rel, **args):
    yaml = pytest.importorskip("yaml")
    cfg = yaml.safe_load((ROOT / rel).read_text())
    geom = dict(data_dim="3d", d=3, h=21, w=21) if rel in MONO else dict(data_dim="2d", d=1, h=25, w=25)
    for k, v in {**geom, **args}.items():
        cfg["integrator"]["args"][k] = v
    cfg["integrator"]["args"]["predict_keys"] = ["qi_mean", "qi_var", "qbg_mean", "qbg_var"]
    torch.manual_seed(0)
    return construct_integrator(cfg)


@pytest.mark.parametrize("rel", LAUE)
def test_count_scale_one_and_offset_zero_is_the_untransformed_model(rel):
    batch = _batch(rel)
    outs = []
    for m in (_model(rel), _model_with(rel, collapsed_count_scale=1.0, collapsed_count_offset=0.0)):
        m.eval()
        assert not m._transformed
        torch.manual_seed(3)
        with torch.inference_mode():
            outs.append(m._bound(*batch)[0])
    assert torch.equal(outs[0], outs[1])


def test_photon_priors_carry_the_stored_unit_moments():
    m = _model_with(LAUE[0], collapsed_count_scale=0.6, collapsed_count_offset=4.0)
    a_I, r_I = torch.tensor([2.0]), torch.tensor([0.01])
    a_b, r_b = torch.tensor([50.0]), torch.tensor([5.0])  # b: mean 10, var 2
    a1, r1, a2, r2 = m._photon_priors(a_I, r_I, a_b, r_b)
    assert torch.allclose(a1 / r1, (a_I / r_I) / 0.6)
    assert torch.allclose(a1 / r1**2, (a_I / r_I**2) / 0.36)
    assert torch.allclose(a2 / r2, torch.tensor([(10.0 - 4.0) / 0.6]))
    assert torch.allclose(a2 / r2**2, torch.tensor([2.0 / 0.36]))


@pytest.mark.parametrize("rel", MONO + LAUE)
def test_count_scale_trains_and_reports_a_posterior_in_stored_units(rel):
    m = _model_with(rel, collapsed_count_scale=0.6).train()
    out = m._step(_batch(rel), step="train")
    assert torch.isfinite(out["loss"])
    out["loss"].backward()
    m.eval()
    with torch.inference_mode():
        pr = m.predict_step(_batch(rel), 0)
    for k in ("qi_mean", "qi_var", "qbg_mean", "qbg_var"):
        assert torch.isfinite(pr[k]).all() and (pr[k] > 0).all(), k


def test_count_scale_matches_the_exact_posterior_of_the_scaled_counts():
    """Stored counts c = g N, N Poisson: with scale g the posterior on I is g times the one on N."""
    torch.manual_seed(5)
    g, P = 0.6, 49
    p = torch.softmax(torch.randn(1, P, dtype=torch.float64), -1)
    N = torch.poisson(80.0 * p + 3.0)
    m = torch.ones_like(N)
    a_I, r_I = torch.tensor([1.5], dtype=torch.float64), torch.tensor([0.02], dtype=torch.float64)
    a_b, r_b = torch.tensor([9.0], dtype=torch.float64), torch.tensor([3.0], dtype=torch.float64)
    _, q_photons = collapsed_log_z(N, m, p, a_I, r_I, a_b, r_b, grid=128, start="poisson", regrid=2)
    mdl = _model_with(LAUE[0], collapsed_count_scale=g)
    c = g * N
    c2 = torch.clamp((c - mdl.count_offset) / mdl.count_scale, min=0)
    # stored-unit priors whose photon-unit images are the priors above
    a1, r1, a2, r2 = mdl._photon_priors(a_I, r_I / g, a_b, r_b / g)
    assert torch.allclose(c2, N) and torch.allclose(r1, r_I) and torch.allclose(r2, r_b)
    _, q = collapsed_log_z(c2, m, p, a1, r1, a2, r2, grid=128, start="poisson", regrid=2)
    assert torch.allclose(q.mean_var_I()[0], q_photons.mean_var_I()[0])
