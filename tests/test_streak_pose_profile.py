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

from integrator.model.distributions.profile_geometry import detector_polar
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


# ---- streak_pose_profile_3d_stable / _strong / _parametric (arms A, C, D on 9b7c) ----

KW3 = dict(input_dim=32, beam_center=BEAM3, output_dim=P3, profile_shape=(D3, S3, S3))


def _surr(name, **kw):
    return REGISTRY["surrogates"][name](**KW3, **kw)


@pytest.mark.parametrize("name", ["streak_pose_profile_3d_stable", "streak_pose_profile_3d_strong",
                                  "streak_pose_profile_3d_parametric"])
def test_3d_variants_registered(name):
    assert name in REGISTRY["surrogates"]


def test_3d_stable_is_the_same_profile():
    torch.manual_seed(2)
    old, new = _surr("streak_pose_profile_3d"), _surr("streak_pose_profile_3d_stable")
    with torch.no_grad():
        for p in old.shape_head.parameters():
            p.normal_(0, 0.3)
    new.shape_head.load_state_dict(old.shape_head.state_dict())
    mask = torch.ones(B, P3)
    mask[0, :200] = 0.0
    z, x = 0.5 * torch.randn(4, B, 4), torch.zeros(B, 32)
    with torch.no_grad():
        a, b = old.profile(_metadata3(), mask, z, x), new.profile(_metadata3(), mask, z, x)
    torch.testing.assert_close(b, a, rtol=1e-4, atol=1e-6)


def _shape_grad(m, raw_t, t):
    # a rocking curve centred inside frame 0, which is masked: the component's valid mass is a far tail
    m.zero_grad()
    with torch.no_grad():
        m.shape_head[-1].bias[2 * m.K : 3 * m.K] = raw_t
    mask = torch.ones(B, P3)
    mask[:, : S3 * S3] = 0.0
    p = m.profile(_metadata3(t=torch.full((B,), t)), mask, torch.zeros(1, B, 4), torch.zeros(B, 32))
    torch.manual_seed(0)
    (p * torch.rand_like(p)).sum().backward()
    g = torch.cat([q.grad.reshape(-1) for q in m.shape_head.parameters()])
    return float(g.abs().max()), bool(torch.isfinite(g).all())


def test_3d_stable_gradient_is_bounded_where_the_original_overflows():
    # measured on 9b7c: 1e26 gradients at epoch 4, whose float32 norm overflowed and zeroed every step after
    old, new = _surr("streak_pose_profile_3d"), _surr("streak_pose_profile_3d_stable")
    new.shape_head.load_state_dict(old.shape_head.state_dict())
    g_old, _ = _shape_grad(old, -3.0, 0.5)
    g_new, finite = _shape_grad(new, -3.0, 0.5)
    assert g_old > 1e15
    assert finite and g_new < 10.0


def test_3d_stable_pose_scale_is_bounded_and_kl_is_closed_form():
    m = _surr("streak_pose_profile_3d_stable", pose_scale_max=1.0, pose_scale_init=0.9)
    x = torch.randn(B, 32)
    with torch.no_grad():
        m.pose_head.bias[4:] = 50.0
        q = m.posterior(x)
        out = m(x, mc_samples=2, metadata=_metadata3(), mask=torch.ones(B, P3))
    assert float(q.scale.max()) <= 1.0 + 2e-4
    want = 0.5 * (q.loc**2 + q.scale**2 - 1 - 2 * q.scale.log()).sum(-1)
    torch.testing.assert_close(out.kl, want)
    torch.testing.assert_close(out.zp.sum(-1), torch.ones(2, B))


def _counts3(bright):
    torch.manual_seed(0)
    c = torch.poisson(torch.full((B, P3), 2.0))
    c[:, S3 * S3 + (S3 * S3) // 2] += bright
    return c


def test_3d_strong_has_the_same_value_and_stops_weak_gradient():
    torch.manual_seed(3)
    m = _surr("streak_pose_profile_3d_strong", snr_mid=5.0, snr_width=0.1)
    x, mask = torch.randn(B, 32), torch.ones(B, P3)
    ref = _surr("streak_pose_profile_3d_stable")
    ref.load_state_dict(m.state_dict())
    weak = _counts3(0.0)  # _counts3 reseeds, so draw it before seeding the pose samples
    torch.manual_seed(4)
    a = m(x, mc_samples=3, metadata=_metadata3(), mask=mask, counts=weak)
    torch.manual_seed(4)
    b = ref(x, mc_samples=3, metadata=_metadata3(), mask=mask)
    torch.testing.assert_close(a.zp, b.zp)
    snr_weak = m.box_snr(_counts3(0.0), mask)
    snr_strong = m.box_snr(_counts3(3000.0), mask)
    assert float(snr_weak.max()) < 2.0 < 20.0 < float(snr_strong.min())

    def grad(counts):
        m.zero_grad()
        out = m(x, mc_samples=2, metadata=_metadata3(), mask=mask, counts=counts)
        (out.zp * torch.rand_like(out.zp)).sum().backward()
        return sum(float(p.grad.abs().sum()) for p in m.shape_head.parameters())

    assert grad(_counts3(0.0)) < 1e-6 * grad(_counts3(3000.0))


def test_3d_parametric_widths_grow_with_radius_and_nothing_is_dead():
    m = _surr("streak_pose_profile_3d_parametric")
    assert not hasattr(m, "shape_head")
    md = _metadata3()
    a, c, s_t, log_w, shift, _ = m.shape3(md, torch.zeros(1))
    _, r, _ = detector_polar(md, BEAM3)
    order = torch.argsort(r)
    assert bool((a[order][1:] >= a[order][:-1] - 1e-6).all())
    x, mask = torch.randn(B, 32), torch.ones(B, P3)
    out = m(x, mc_samples=2, metadata=md, mask=mask, counts=_counts3(3000.0))
    torch.testing.assert_close(out.zp.sum(-1), torch.ones(2, B))
    (out.zp * torch.rand_like(out.zp)).sum().backward()
    dead = [n for n, p in m.named_parameters() if p.grad is None or float(p.grad.abs().sum()) == 0]
    assert not dead, dead


ARM_CFGS = ["hewl9b7c_streak_pose_3d_stable_f720", "hewl9b7c_streak_pose_3d_stable_bg_f720",
            "hewl9b7c_streak_pose_3d_strong_f720", "hewl9b7c_streak_pose_3d_parametric_f720",
            "hewl9b7c_mono_expmean_lp_sp3d_f720"]


@pytest.mark.parametrize("stem", ARM_CFGS)
def test_3d_arm_configs_build_and_train(stem):
    yaml = pytest.importorskip("yaml")
    path = ROOT / "configs" / "mono" / f"{stem}.yaml"
    cfg = yaml.safe_load(path.read_text())
    # a config without the box geometry gets it from dataset.yaml at train time; 9b7c's values
    for k, v in dict(data_dim="3d", d=3, h=21, w=21).items():
        cfg["integrator"]["args"].setdefault(k, v)
    model = construct_integrator(cfg).train()
    model._build_optimizer()
    qp = model.surrogates["qp"]
    counts = _counts3(300.0)
    if cfg["integrator"]["name"].startswith("hierarchical"):
        # the data module's (B, P) mask and standardised counts, which this integrator multiplies directly
        meta = _metadata3()
        meta.setdefault("group_label", torch.zeros(B))
        out = model(counts, counts.clone(), torch.ones(B, P3), meta)
    else:
        out = model(counts, counts.clone().unsqueeze(-1), torch.ones(B, P3, 1), _metadata3())
    out["forward_out"]["rates"].sum().backward()
    dead = [n for n, p in qp.named_parameters() if p.grad is None or float(p.grad.abs().sum()) == 0]
    assert not dead, dead


# ---- streak_pose_residual_profile: the same mixture plus a Hermite redistribution in the axis frame ----


def _res(**kw):
    return REGISTRY["surrogates"]["streak_pose_residual_profile"](input_dim=32, **COMMON, **kw)


def test_residual_is_registered_and_counts_its_functions():
    assert "streak_pose_residual_profile" in REGISTRY["surrogates"]
    assert _res(residual_order=3).J == 10 and _res(residual_order=0).J == 1


def test_hermite_polynomials():
    from integrator.model.distributions.streak_pose_profile import _hermite_e

    x = torch.linspace(-3, 3, 13)
    torch.testing.assert_close(_hermite_e(2, x), x**2 - 1)
    torch.testing.assert_close(_hermite_e(3, x), x**3 - 3 * x)


def test_residual_with_zero_coefficients_is_the_parent_profile(batch):
    torch.manual_seed(3)
    parent, res = _new(), _res()
    with torch.no_grad():
        for p in parent.shape_head.parameters():
            p.normal_(0, 0.3)
        res.load_state_dict(parent.state_dict(), strict=False)
        res.residual_mean_head[-1].weight.zero_()
    _, _, mask, md = batch
    x = torch.randn(B, 32)
    zp = torch.randn(4, B, 3)
    z = torch.cat([zp, torch.zeros(4, B, res.J)], -1)
    with torch.no_grad():
        torch.testing.assert_close(res.profile(md, mask[..., 0], z, x), parent.profile(md, mask[..., 0], zp, x),
                                   rtol=1e-5, atol=1e-7)


def test_residual_initial_kl_is_zero_and_profile_is_normalised(batch):
    res = _res()
    _, _, mask, md = batch
    x = torch.zeros(B, 32)
    with torch.no_grad():
        out = res(x, mc_samples=5, metadata=md, mask=mask[..., 0])
        q = res.posterior(x)
    assert q.loc.shape == (B, 3 + res.J)
    torch.testing.assert_close(out.kl, torch.zeros(B), atol=1e-3, rtol=0)
    torch.testing.assert_close(out.zp.sum(-1), torch.ones(5, B))
    assert float(out.zp[:, 0, :60].abs().max()) == 0.0


def test_first_order_coefficient_moves_mass_along_the_axis(batch):
    """b on He_1(u') shifts the centroid along the streak axis (the radial direction), not across it."""
    res = _res(residual_order=1)
    _, _, _, md = batch
    x = torch.zeros(B, 32)
    j = res.orders.index((1, 0))
    with torch.no_grad():
        p0 = res.profile(md, None, torch.zeros(1, B, 3 + res.J), x)[0]
        z = torch.zeros(1, B, 3 + res.J)
        z[..., 3 + j] = 2.0 / res.residual_sd
        p1 = res.profile(md, None, z, x)[0]
    _, _, phi = detector_polar(md, BEAM)
    shift_x = ((p1 - p0) * res._px).sum(-1)
    shift_y = ((p1 - p0) * res._py).sum(-1)
    along = shift_x * torch.cos(phi) + shift_y * torch.sin(phi)
    across = -shift_x * torch.sin(phi) + shift_y * torch.cos(phi)
    assert float(along.min()) > 0.05
    assert float(across.abs().max()) < 0.02 * float(along.abs().max()) + 1e-4


def test_residual_config_differs_only_in_the_surrogate_and_trains_through_the_factory(batch):
    yaml = pytest.importorskip("yaml")
    poly = ROOT / "configs" / "poly"
    new = yaml.safe_load((poly / "dhfr_1117_geomfix_svae_bg_streak_pose_residual.yaml").read_text())
    base = yaml.safe_load((poly / "dhfr_1117_geomfix_2x2_svae_bg_streak_pose.yaml").read_text())
    assert new["surrogates"]["qp"]["name"] == "streak_pose_residual_profile"
    new["surrogates"]["qp"]["name"] = "streak_pose_profile"
    assert new == base
    new["surrogates"]["qp"]["name"] = "streak_pose_residual_profile"
    model = construct_integrator(new).train()
    qp = model.surrogates["qp"]
    assert type(qp).__name__ == "StreakPoseResidualProfile"
    counts, shoebox, mask, md = batch
    md = {**md, "group_label": torch.zeros(B, dtype=torch.long)}
    out = model(counts, shoebox, mask, md)
    out["forward_out"]["rates"].sum().backward()
    dead = [n for n, p in qp.named_parameters() if p.grad is None or float(p.grad.abs().sum()) == 0]
    assert not dead, dead
    g = sum(float(p.grad.abs().sum()) for p in model.encoders["profile"].parameters() if p.grad is not None)
    assert g > 0


# ---- streak_pose_image_profile: the same mixture, its shape and shift also a function of a per-image vector ----


def _img(**kw):
    return REGISTRY["surrogates"]["streak_pose_image_profile"](input_dim=32, **COMMON, **kw)


def _with_images(md, images=(0, 0, 1, 1, 2, 5)):
    return {**md, "image_num": torch.tensor(images, dtype=torch.float32)}


def test_image_profile_at_initialisation_is_the_parent_profile(batch):
    """e_i = 0 and the geometry columns copied, so the profile is the parent's until training moves e."""
    torch.manual_seed(5)
    img = _img()
    parent = _new()
    with torch.no_grad():
        for p in img.shape_head.parameters():
            p.normal_(0, 0.3)
        sd = {k: v for k, v in img.state_dict().items() if k in parent.state_dict()}
        sd["shape_head.0.weight"] = sd["shape_head.0.weight"][:, : parent.shape_head[0].in_features]
        parent.load_state_dict(sd)
        img.image_embed.weight.zero_()
    _, _, mask, md = batch
    x = torch.randn(B, 32)
    z = torch.randn(4, B, 3)
    with torch.no_grad():
        torch.testing.assert_close(img.profile(_with_images(md), mask[..., 0], z, x),
                                   parent.profile(md, mask[..., 0], z, x), rtol=1e-5, atol=1e-7)


def test_image_vector_changes_the_profile_of_its_own_image_only(batch):
    img = _img()
    _, _, mask, md = batch
    md = _with_images(md)
    x = torch.zeros(B, 32)
    z = torch.zeros(1, B, 3)
    with torch.no_grad():
        p0 = img.profile(md, mask[..., 0], z, x)[0]
        img.image_embed.weight[1].fill_(3.0)
        p1 = img.profile(md, mask[..., 0], z, x)[0]
    moved = (p1 - p0).abs().sum(-1)
    assert float(moved[2:4].min()) > 1e-5  # through last-layer weights of sd 1e-3
    assert float(torch.cat([moved[:2], moved[4:]]).max()) == 0.0
    torch.testing.assert_close(p1.sum(-1), torch.ones(B))


def test_image_profile_rejects_missing_or_out_of_range_image_numbers(batch):
    img = _img(n_images=4)
    _, _, mask, md = batch
    z = torch.zeros(1, B, 3)
    with pytest.raises(ValueError, match="image_num"):
        img.profile(md, mask[..., 0], z, torch.zeros(B, 32))
    with pytest.raises(ValueError, match="n_images"):
        img.profile(_with_images(md), mask[..., 0], z, torch.zeros(B, 32))


def test_image_config_differs_only_in_the_surrogate_and_trains_through_the_factory(batch):
    yaml = pytest.importorskip("yaml")
    poly = ROOT / "configs" / "poly"
    new = yaml.safe_load((poly / "dhfr_1117_geomfix_svae_bg_streak_pose_image.yaml").read_text())
    base = yaml.safe_load((poly / "dhfr_1117_geomfix_2x2_svae_bg_streak_pose.yaml").read_text())
    assert new["surrogates"]["qp"]["name"] == "streak_pose_image_profile"
    new["surrogates"]["qp"]["name"] = "streak_pose_profile"
    assert new == base
    new["surrogates"]["qp"]["name"] = "streak_pose_image_profile"
    model = construct_integrator(new).train()
    qp = model.surrogates["qp"]
    assert type(qp).__name__ == "StreakPoseImageProfile"
    counts, shoebox, mask, md = batch
    md = _with_images({**md, "group_label": torch.zeros(B, dtype=torch.long)})
    model(counts, shoebox, mask, md)["forward_out"]["rates"].sum().backward()
    used = torch.tensor([0, 1, 2, 5])
    assert float(qp.image_embed.weight.grad[used].abs().sum(-1).min()) > 0  # e = 0 still receives gradient
    # once e has moved, the embedding columns of f's first layer receive gradient too
    with torch.no_grad():
        qp.image_embed.weight.normal_(0, 0.1)
    model.zero_grad()
    model(counts, shoebox, mask, md)["forward_out"]["rates"].sum().backward()
    dead = [n for n, p in qp.named_parameters() if p.grad is None or float(p.grad.abs().sum()) == 0]
    assert not dead, dead
    assert float(qp.shape_head[0].weight.grad[:, -qp.image_embed.embedding_dim:].abs().sum()) > 0
