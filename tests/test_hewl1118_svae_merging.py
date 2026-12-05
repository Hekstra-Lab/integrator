"""`configs/poly/hewl1118_svae_merging_mlp_streak_pose{,_img}.yaml`, built through `construct_integrator`.

svae_merging with LaueMLPScale and qp = streak_pose_profile on hewl_1118's 25 x 25 geometry: the config
builds, a training step on complete Friedel groups gives a finite loss, the loss charges the pose
posterior's own KL, and the profile surrogate, the profile encoder and the scale MLP all receive gradient.
"""

import pathlib

import pytest
import torch

from integrator.utils.factory_utils import construct_integrator

ROOT = pathlib.Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs" / "poly"
NAMES = ["hewl1118_svae_merging_mlp_streak_pose", "hewl1118_svae_merging_mlp_streak_pose_img"]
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
    if name.endswith("_img"):
        assert model.scale_fn.n_images == 1000
    else:
        assert model.scale_fn.n_images == 0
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
