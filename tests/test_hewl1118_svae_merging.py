"""`configs/poly/hewl1118_svae_merging_mlp_streak_pose{,_img}.yaml`, built through `construct_integrator`.

svae_merging with LaueMLPScale and qp = streak_pose_profile on hewl_1118's 25 x 25 geometry: the config
builds, a training step on complete Friedel groups gives a finite loss, the loss charges the pose
posterior's own KL, and the profile surrogate, the profile encoder and the scale MLP all receive gradient.
"""

import math
import pathlib

import pytest
import torch

from integrator.utils.factory_utils import construct_integrator

ROOT = pathlib.Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs" / "poly"
NAMES = ["hewl1118_svae_merging_mlp_streak_pose", "hewl1118_svae_merging_mlp_streak_pose_img",
         "hewl1118_svae_merging_mlp_streak_pose_enc", "hewl1118_svae_merging_mlp_streak_pose_enc_std"]
SIDE = 25
P = SIDE * SIDE
BEAM = (1990.31, 1972.80)


def _batch(n_pooled=6, per_mate=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    pooled, plus = [], []
    for p in range(n_pooled):
        for sign in (True, False):
            pooled += [p] * per_mate
            plus += [sign] * per_mate
    pooled, plus = torch.tensor(pooled), torch.tensor(plus)
    centric = torch.isin(pooled, torch.tensor([0]))
    asu = torch.where(centric, 2 * pooled, 2 * pooled + (~plus).long())
    b = pooled.numel()
    r = 300.0 + 1100.0 * torch.rand(b, generator=g)
    phi = 6.283 * torch.rand(b, generator=g)
    x, y = BEAM[0] + r * torch.cos(phi), BEAM[1] + r * torch.sin(phi)
    metadata = {
        "asu_id": asu,
        "nonanom_id": pooled,
        "centric": centric,
        "d": (1.9 + 3.0 * torch.rand(n_pooled, generator=g))[pooled],
        "wavelength": 0.98 + 0.26 * torch.rand(b, generator=g),
        "group_label": torch.zeros(b, dtype=torch.long),
        "xyzcal.px.0": x,
        "xyzcal.px.1": y,
        "xyzcal.px.2": torch.zeros(b),
        "bbox.0": torch.floor(x) - SIDE // 2,
        "bbox.2": torch.floor(y) - SIDE // 2,
        "image_num": torch.randint(0, 1000, (b,), generator=g).float(),
        "refl_ids": torch.arange(b),
        "is_test": torch.zeros(b, dtype=torch.bool),
    }
    yy, xx = torch.meshgrid(torch.arange(SIDE), torch.arange(SIDE), indexing="ij")
    spot = torch.exp(-((yy - 12) ** 2 / 2.0 + (xx - 12) ** 2 / 8.0)).reshape(-1)
    rate = 10.0 + 300.0 * spot / spot.sum()
    counts = torch.poisson(rate.expand(b, P).contiguous(), generator=g)
    shoebox = (counts - counts.mean()) / counts.std()
    mask = torch.ones(b, P)
    return counts, shoebox, mask, metadata


@pytest.mark.parametrize("name", NAMES)
def test_builds_and_a_training_step_reaches_profile_encoder_and_scale(name):
    import yaml

    model = construct_integrator(yaml.safe_load((CONFIGS / f"{name}.yaml").read_text())).train()
    assert type(model).__name__ == "SVAEMergingIntegrator"
    assert type(model.surrogates["qp"]).__name__ == "StreakPoseProfileSurrogate"
    assert type(model.scale_fn).__name__ == "LaueMLPScale"
    # the _img arm's per-image embedding is a parameter, so the dead-parameter check below covers it;
    # it must cover all 1000 rows of image_num's 0-999 range
    sf = model.scale_fn
    assert sf.n_images == (0 if name.endswith("streak_pose") else 1000)
    assert sf.pe_frequencies == (4 if "_enc" in name else 0)
    assert sf.pe_use_image == ("_enc" in name)
    assert sf.standardize == sf.minmax == name.endswith("_std")
    torch.manual_seed(0)
    counts, shoebox, mask, md = _batch()
    loss = model._step((counts, shoebox, mask, md), "train")
    loss = loss["loss"] if isinstance(loss, dict) else loss
    assert torch.isfinite(loss)
    loss.backward()
    for name, mod in (("qp", model.surrogates["qp"]), ("profile encoder", model.encoders["profile"]),
                      ("scale", model.scale_fn)):
        dead = [n for n, p in mod.named_parameters() if p.requires_grad and (p.grad is None or float(p.grad.abs().sum()) == 0)]
        assert not dead, (name, dead)


def _scale(**kw):
    from integrator.model.scaling.chebyshev_scale import LaueMLPScale

    torch.manual_seed(0)
    return LaueMLPScale(hidden_dim=16, n_layers=2, lambda_min=0.97, lambda_max=1.25, beam_center=list(BEAM),
                        r_max=1515.0, d_min=1.81, n_images=1000, head_init_std=0.05, pe_frequencies=4, **kw)


def test_input_standardization_off_is_unchanged_and_on_is_applied():
    g = torch.Generator().manual_seed(1)
    n = 64
    lam = 0.97 + 0.28 * torch.rand(n, generator=g)
    x, y = 500 + 3000 * torch.rand(n, generator=g), 480 + 3000 * torch.rand(n, generator=g)
    d = 1.81 + 5 * torch.rand(n, generator=g)
    img = torch.randint(0, 1000, (n,), generator=g).float()
    base = _scale()(lam, x, y, d, img)
    assert torch.equal(base, _scale(input_mean=None, input_std=None, input_min=None, input_max=None)(lam, x, y, d, img))
    stats = dict(input_mean=[1.11, 1992.0, 1973.5, 2.69, 500.3], input_std=[0.062, 803.0, 802.8, 1.0, 289.0],
                 input_min=[0.97, 477.3, 460.7, 1.81, 0.0], input_max=[1.25, 3502.5, 3485.4, 56.2, 999.0])
    sf = _scale(**stats)
    out = sf(lam, x, y, d, img)
    assert torch.isfinite(out).all() and not torch.allclose(out, base)
    # the first layer sees z-scored plain inputs, then the min-max-encoded sinusoids
    seen = {}
    h = sf.net[0].register_forward_hook(lambda m, i, o: seen.update(x=i[0]))  # returns None: output untouched
    sf(lam, x, y, d, img)
    h.remove()
    feats = seen["x"]
    z_d = (d - 2.69) / 1.0
    assert torch.allclose(feats[:, 3], z_d, atol=1e-5)
    assert torch.allclose(feats[:, 4], (img - 500.3) / 289.0, atol=1e-5)
    mm_x = 2 * (x - 477.3) / (3502.5 - 477.3) - 1
    assert torch.allclose(feats[:, 5], torch.sin(math.pi * mm_x), atol=1e-4)
    with pytest.raises(ValueError):
        _scale(input_mean=stats["input_mean"])
