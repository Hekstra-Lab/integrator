"""The neighbour-pooled streak_pose surrogates: each is the parent at initialisation, reads only its
own context, survives a reflection without neighbours, and trains through the factory."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from integrator.registry import REGISTRY
from integrator.utils.factory_utils import construct_integrator

ROOT = Path(__file__).resolve().parents[1]
SIDE = 25
P = SIDE * SIDE
B = 6
BEAM = (2074.5, 2181.5)
COMMON = dict(output_dim=P, beam_center=BEAM, profile_shape=(1, SIDE, SIDE), lambda_min=1.01, lambda_max=1.19)
NAMES = ("setpool", "attention", "graph", "gp")
K = 4


def _metadata():
    x = torch.tensor([600.0, 3500.0, 2074.5, 900.0, 3000.0, 1500.0])
    y = torch.tensor([700.0, 900.0, 3600.0, 3400.0, 2181.5, 1200.0])
    return {
        "group_label": torch.zeros(B, dtype=torch.long),
        "refl_ids": torch.arange(B, dtype=torch.float32),
        "image_num": torch.tensor([0, 0, 1, 1, 2, 2], dtype=torch.float32),
        "xyzcal.px.0": x,
        "xyzcal.px.1": y,
        "bbox.0": torch.floor(x) - SIDE // 2,
        "bbox.2": torch.floor(y) - SIDE // 2,
        "d": torch.full((B,), 2.0),
        "wavelength": torch.tensor([1.02, 1.05, 1.1, 1.13, 1.16, 1.18]),
    }


def make_context(path: Path, seed: int = 0) -> Path:
    """40 reflections, the first 6 the batch's; strong spots are rows 6-29, 8 per image near the
    batch's reflections; reflection 5 has no neighbours."""
    rng = np.random.default_rng(seed)
    md = _metadata()
    n, strong = 40, np.arange(6, 30)
    img = np.concatenate([md["image_num"].numpy(), np.repeat([0, 1, 2], 8), rng.integers(0, 3, 10)])
    xy = np.concatenate([torch.stack([md["xyzcal.px.0"], md["xyzcal.px.1"]], 1).numpy(),
                         rng.uniform(200, 3800, (n - 6, 2))])
    for i in range(6):  # place the image's strong spots around the batch reflection's image mates
        s = strong[img[strong] == img[i]]
        xy[s] = xy[i] + rng.normal(0, 150, (len(s), 2))
    M = len(strong)
    nbr = np.full((n, K), -1, dtype=np.int32)
    for r in range(n):
        pool = np.flatnonzero((img[strong] == img[r]) & (strong != r))
        d = np.hypot(*(xy[strong[pool]] - xy[r]).T)
        nbr[r, : min(K, len(pool))] = pool[np.argsort(d)][:K]
    nbr[5] = -1
    np.savez(path, strong_rows=strong, strong_image=img[strong], strong_xy=xy[strong].astype(np.float32),
             strong_wavelength=rng.uniform(1.02, 1.18, M).astype(np.float32), nbr=nbr,
             S=rng.uniform(50, 500, M), snr=rng.uniform(3, 30, M), du=rng.normal(0, 0.3, M),
             dv=rng.normal(0, 0.3, M), suu=rng.uniform(1, 4, M), svv=rng.uniform(0.5, 3, M),
             suv=rng.normal(0, 0.2, M), patch=rng.dirichlet(np.ones(81), M).astype(np.float32),
             beam_center=np.asarray(BEAM, np.float32), radius=np.float32(5))
    return path


@pytest.fixture
def ctx(tmp_path):
    return str(make_context(tmp_path / "ctx.npz"))


@pytest.fixture
def batch():
    torch.manual_seed(0)
    counts = torch.poisson(torch.full((B, P), 20.0))
    counts[:, P // 2] += 400.0
    mask = torch.ones(B, P, 1)
    mask[0, :60] = 0.0
    return counts, counts.clone().unsqueeze(-1), mask, _metadata()


def _make(name, ctx, **kw):
    return REGISTRY["surrogates"][f"streak_pose_{name}_profile"](input_dim=32, context_file=ctx,
                                                                  n_neighbours=K, **COMMON, **kw)


def _parent():
    return REGISTRY["surrogates"]["streak_pose_profile"](input_dim=32, **COMMON)


def _open_context_columns(m, sd=0.3):
    with torch.no_grad():
        m.shape_head[0].weight[:, -m.context_dim:].normal_(0, sd)


@pytest.mark.parametrize("name", NAMES)
def test_registered_and_context_arrays_are_not_checkpointed(name, ctx):
    m = _make(name, ctx)
    assert not any(k in m.state_dict() for k in ("nbr", "meas", "patch", "s_xy"))
    assert m.nbr.shape == (40, K) and m.meas.shape == (24, 7)


def test_missing_context_file_raises():
    with pytest.raises(ValueError, match="context_file"):
        REGISTRY["surrogates"]["streak_pose_attention_profile"](input_dim=32, **COMMON)


@pytest.mark.parametrize("name", NAMES)
def test_at_initialisation_the_profile_is_the_parents(name, ctx, batch):
    torch.manual_seed(5)
    m, parent = _make(name, ctx), _parent()
    with torch.no_grad():
        for p in m.shape_head.parameters():
            p.normal_(0, 0.3)
        m.shape_head[0].weight[:, -m.context_dim:].zero_()
        sd = {k: v for k, v in m.state_dict().items() if k in parent.state_dict()}
        sd["shape_head.0.weight"] = sd["shape_head.0.weight"][:, : parent.shape_head[0].in_features]
        parent.load_state_dict(sd)
    _, _, mask, md = batch
    x, z = torch.randn(B, 32), torch.randn(3, B, 3)
    with torch.no_grad():
        torch.testing.assert_close(m.profile(md, mask[..., 0], z, x), parent.profile(md, mask[..., 0], z, x),
                                   rtol=1e-5, atol=1e-7)


def _context(m, md):
    from integrator.model.distributions.profile_geometry import (
        geometry_features,
    )

    feats, phi = geometry_features(md, m.beam_center, m.lambda_min, m.lambda_max)
    return m.context(md, feats, phi, torch.zeros(()))


@pytest.mark.parametrize("name", NAMES)
def test_context_reads_only_its_own_neighbours_and_is_finite_without_any(name, ctx):
    torch.manual_seed(1)
    m = _make(name, ctx)
    md = _metadata()
    with torch.no_grad():
        if name == "gp":  # a 1000 px length scale, so no neighbour is beyond float32 reach of the kernel
            m.log_l.fill_(2.3)
        e0 = _context(m, md)
        assert torch.isfinite(e0).all()
        # move the measurement of one strong spot on image 1
        j = int(torch.nonzero(m.s_image == 1)[0])
        m.meas[j] += 3.0
        e1 = _context(m, md)
    moved = (e1 - e0).abs().sum(-1)
    if name == "setpool":
        reads = md["image_num"] == 1
    else:
        reads = (m.nbr[:B] == j).any(-1)
        if name == "graph":  # also through a neighbour's own neighbours
            reads |= (m.nbr[m.s_rows[m.nbr[:B].clamp_min(0)]][..., : m.k2] == j).any((-1, -2)) & (m.nbr[:B] >= 0).any(-1)
    assert reads.any()
    assert float(moved[reads].min()) > 0
    assert float(moved[~reads].sum()) == 0.0


def test_gp_interpolates_a_noise_free_neighbour(ctx):
    """With negligible noise and the reflection on top of neighbour 0, the posterior mean is that neighbour's moments."""
    m = _make("gp", ctx)
    md = _metadata()
    j = int(m.nbr[0, 0])
    md["xyzcal.px.0"][0], md["xyzcal.px.1"][0] = m.s_xy[j, 0].item(), m.s_xy[j, 1].item()
    md["wavelength"][0] = m.s_lam[j].item()
    with torch.no_grad():
        m.log_sn.fill_(-6.0)
        m.log_tau.fill_(-8.0)
        m.log_l.fill_(-3.0)  # 5 px: the other neighbours are uncorrelated
        m.out.weight.zero_()
        m.out.weight[:5, :5] = torch.eye(5)
        m.out.bias.zero_()
        e = _context(m, md)
    torch.testing.assert_close(e[0, :5], m.meas[j, :5], atol=2e-3, rtol=0)


@pytest.mark.parametrize("name", NAMES)
def test_config_differs_only_in_the_surrogate_and_trains_through_the_factory(name, ctx, batch):
    yaml = pytest.importorskip("yaml")
    poly = ROOT / "configs" / "poly"
    new = yaml.safe_load((poly / f"dhfr_1117_geomfix_svae_bg_streak_pose_{name}.yaml").read_text())
    base = yaml.safe_load((poly / "dhfr_1117_geomfix_2x2_svae_bg_streak_pose.yaml").read_text())
    qp = new["surrogates"]["qp"]
    assert qp["name"] == f"streak_pose_{name}_profile"
    assert qp["args"].pop("context_file").endswith("shoeboxes_25_geomfix/profile_context_k16.npz")
    qp["name"] = "streak_pose_profile"
    assert new == base
    # the factory build, on the test's context file and window
    qp["name"] = f"streak_pose_{name}_profile"
    qp["args"]["context_file"] = ctx
    qp["args"]["n_neighbours"] = K
    model = construct_integrator(new).train()
    sur = model.surrogates["qp"]
    assert type(sur).__name__.startswith("StreakPose") and hasattr(sur, "context")
    counts, shoebox, mask, md = batch
    md = {**md, "refl_ids": torch.arange(B, dtype=torch.float32)}
    _open_context_columns(sur)  # once the context columns have moved, h receives gradient
    model(counts, shoebox, mask, md)["forward_out"]["rates"].sum().backward()
    dead = [n for n, p in sur.named_parameters() if p.grad is None or float(p.grad.abs().sum()) == 0]
    assert not dead, dead
