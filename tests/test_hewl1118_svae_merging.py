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


def test_stochastic_scale_config_builds_trains_and_adds_the_scale_entropy():
    """`_enc_std_stoch`: svae_merging_stochastic_scale, the `_enc_std` config but for integrator.name."""
    import yaml

    from integrator.model.scaling.chebyshev_scale import LaueMLPScaleStochastic

    cfg = yaml.safe_load((CONFIGS / "hewl1118_svae_merging_mlp_streak_pose_enc_std_stoch.yaml").read_text())
    model = construct_integrator(cfg).train()
    assert type(model).__name__ == "SVAEMergingStochasticScaleIntegrator"
    assert isinstance(model.scale_fn, LaueMLPScaleStochastic)
    assert model.scale_fn.standardize and model.scale_fn.pe_use_image
    assert math.isclose(float(model.scale_fn.sd_head.bias), math.log(0.05), rel_tol=1e-6)
    counts, shoebox, mask, md = _batch()
    torch.manual_seed(0)
    out = model._step((counts, shoebox, mask, md), "train")
    loss = out["loss"]
    assert torch.isfinite(loss)
    neg_h = -model.scale_fn.last_log_sd.mean()
    assert math.isclose(float(neg_h), -math.log(0.05), rel_tol=1e-5)  # constant width head at init
    loss.backward()
    for name, mod in (("qp", model.surrogates["qp"]), ("profile encoder", model.encoders["profile"]),
                      ("scale", model.scale_fn)):
        dead = [n for n, p in mod.named_parameters() if p.requires_grad and (p.grad is None or float(p.grad.abs().sum()) == 0)]
        assert not dead, (name, dead)
    # the entropy term is exactly scale_entropy_weight * (-mean log sd): same draws, weight 1 against 0
    model.zero_grad()
    model.scale_entropy_weight = 0.0
    torch.manual_seed(0)
    loss0 = model._step((counts, shoebox, mask, md), "train")["loss"]
    assert torch.allclose(loss - loss0, neg_h, rtol=1e-5, atol=1e-6)


def test_stochastic_scale_mean_is_the_lognormal_mean_and_mu_is_the_parent_scale():
    from integrator.model.scaling.chebyshev_scale import (
        LaueMLPScale,
        LaueMLPScaleStochastic,
    )

    kw = dict(hidden_dim=16, n_layers=2, lambda_min=0.97, lambda_max=1.25, beam_center=list(BEAM), r_max=1515.0,
              d_min=1.81, n_images=1000, head_init_std=0.05, pe_frequencies=4)
    torch.manual_seed(0)
    det = LaueMLPScale(**kw)
    sto = LaueMLPScaleStochastic(**kw, sd_init=0.3)
    sto.load_state_dict({**sto.state_dict(), **det.state_dict()})
    with torch.no_grad():
        sto.sd_head.weight.normal_(std=0.1)
        det.image_log_scale.weight.normal_()
        sto.image_log_scale.weight.copy_(det.image_log_scale.weight)
    g = torch.Generator().manual_seed(2)
    n = 32
    lam = 0.97 + 0.28 * torch.rand(n, generator=g)
    x, y = 500 + 3000 * torch.rand(n, generator=g), 480 + 3000 * torch.rand(n, generator=g)
    d = 1.81 + 5 * torch.rand(n, generator=g)
    img = torch.randint(0, 1000, (n,), generator=g).float()
    mean = sto(lam, x, y, d, img)
    assert torch.allclose(torch.exp(sto.last_mu), det(lam, x, y, d, img), rtol=1e-5)
    sd = torch.exp(sto.last_log_sd)
    assert not torch.allclose(sd, sd[0].expand_as(sd))  # the width varies by observation
    assert torch.allclose(mean, torch.exp(sto.last_mu + 0.5 * sd**2), rtol=1e-5)
    torch.manual_seed(3)
    draws = sto.rsample(200_000)
    assert draws.shape == (200_000, n) and (draws > 0).all()
    assert torch.allclose(draws.mean(0), mean, rtol=0.01)
    assert torch.allclose(draws.log().std(0), sd, rtol=0.01)
    with pytest.raises(ValueError):
        LaueMLPScaleStochastic(**kw, sd_init=0.0)


def test_scale_prior_config_builds_trains_and_adds_the_width_kl():
    """`_enc_std_scaleprior`: svae_merging_scale_prior, the `_enc_std` config but for integrator.name."""
    import yaml

    from integrator.model.scaling.chebyshev_scale import (
        LaueMLPScaleStochasticMedian,
    )

    cfg = yaml.safe_load((CONFIGS / "hewl1118_svae_merging_mlp_streak_pose_enc_std_scaleprior.yaml").read_text())
    model = construct_integrator(cfg).train()
    assert type(model).__name__ == "SVAEMergingScalePriorIntegrator"
    assert isinstance(model.scale_fn, LaueMLPScaleStochasticMedian)
    assert model.scale_entropy_weight == 0.0 and model.scale_kl_weight == 1.0 and model.scale_prior_sd == 0.1
    counts, shoebox, mask, md = _batch()
    torch.manual_seed(0)
    out = model._step((counts, shoebox, mask, md), "train")
    loss = out["loss"]
    assert torch.isfinite(loss)
    log_sd = model.scale_fn.last_log_sd
    tau = 0.1
    kl = (math.log(tau) - log_sd + 0.5 * (log_sd.exp() / tau) ** 2 - 0.5).mean()
    sd0 = 0.05  # constant width head at init
    assert math.isclose(float(kl), math.log(tau / sd0) + sd0**2 / (2 * tau**2) - 0.5, rel_tol=1e-5)
    loss.backward()
    for name, mod in (("qp", model.surrogates["qp"]), ("profile encoder", model.encoders["profile"]),
                      ("scale", model.scale_fn)):
        dead = [n for n, p in mod.named_parameters() if p.requires_grad and (p.grad is None or float(p.grad.abs().sum()) == 0)]
        assert not dead, (name, dead)
    # the added term is exactly scale_kl_weight * KL: same draws, weight 1 against 0
    model.zero_grad()
    model.scale_kl_weight = 0.0
    torch.manual_seed(0)
    loss0 = model._step((counts, shoebox, mask, md), "train")["loss"]
    assert torch.allclose(loss - loss0, kl, rtol=0, atol=1e-3)  # loss ~1.7e3 in float32


def test_median_scale_is_exp_mu_and_the_width_kl_is_minimised_at_tau():
    from integrator.model.scaling.chebyshev_scale import (
        LaueMLPScaleStochastic,
        LaueMLPScaleStochasticMedian,
    )

    kw = dict(hidden_dim=16, n_layers=2, lambda_min=0.97, lambda_max=1.25, beam_center=list(BEAM), r_max=1515.0,
              d_min=1.81, n_images=1000, head_init_std=0.05, pe_frequencies=4, sd_init=0.3)
    torch.manual_seed(0)
    sto = LaueMLPScaleStochastic(**kw)
    med = LaueMLPScaleStochasticMedian(**kw)
    with torch.no_grad():
        sto.sd_head.weight.normal_(std=0.5)
    med.load_state_dict(sto.state_dict())
    g = torch.Generator().manual_seed(2)
    n = 32
    lam = 0.97 + 0.28 * torch.rand(n, generator=g)
    x, y = 500 + 3000 * torch.rand(n, generator=g), 480 + 3000 * torch.rand(n, generator=g)
    d = 1.81 + 5 * torch.rand(n, generator=g)
    img = torch.randint(0, 1000, (n,), generator=g).float()
    mean = sto(lam, x, y, d, img)
    s = med(lam, x, y, d, img)
    assert torch.equal(med.last_mu, sto.last_mu) and torch.equal(med.last_log_sd, sto.last_log_sd)
    assert torch.allclose(s, torch.exp(sto.last_mu), rtol=1e-6)
    assert (mean > s).all()  # E[s] = exp(mu + sd^2/2) exceeds the median for every sd > 0
    # KL(N(m, sd^2) || N(m, tau^2)) in log sd has its minimum, 0, at sd = tau
    tau = 0.1
    log_sd = torch.linspace(-5, 1, 6001)
    kl = math.log(tau) - log_sd + 0.5 * (log_sd.exp() / tau) ** 2 - 0.5
    assert abs(float(log_sd[kl.argmin()]) - math.log(tau)) < 2e-3 and float(kl.min()) < 1e-5


def test_crlsinit_config_warm_starts_the_scale_only(tmp_path):
    """`_enc_crlsinit`: `_enc` plus init_from_checkpoint, a scale_fn.* state as fit_scale_to_careless.py saves it."""
    import yaml

    cfg = yaml.safe_load((CONFIGS / "hewl1118_svae_merging_mlp_streak_pose_enc_crlsinit.yaml").read_text())
    base = yaml.safe_load((CONFIGS / "hewl1118_svae_merging_mlp_streak_pose_enc.yaml").read_text())
    path = cfg["integrator"]["args"].pop("init_from_checkpoint")
    assert path.endswith("scale_fit_crls_enc.ckpt") and cfg == base  # nothing else differs
    torch.manual_seed(0)
    src = construct_integrator(base).scale_fn
    with torch.no_grad():
        for p in src.parameters():
            p.add_(torch.randn_like(p))
    torch.save({"state_dict": {f"scale_fn.{k}": v for k, v in src.state_dict().items()}}, tmp_path / "s.ckpt")
    cfg["integrator"]["args"]["init_from_checkpoint"] = str(tmp_path / "s.ckpt")
    torch.manual_seed(1)
    model = construct_integrator(cfg)
    for k, v in src.state_dict().items():
        assert torch.equal(model.scale_fn.state_dict()[k], v), k
    torch.manual_seed(1)
    fresh = construct_integrator(base)
    other = [k for k in fresh.state_dict() if not k.startswith("scale_fn.")]
    assert other and all(torch.equal(model.state_dict()[k], fresh.state_dict()[k]) for k in other)
    counts, shoebox, mask, md = _batch()
    assert torch.isfinite(model.train()._step((counts, shoebox, mask, md), "train")["loss"])


@pytest.mark.parametrize("suffix,cls_name,link", [("", "SVAEMergingCarelessScaleIntegrator", "linear"),
                                                  ("_log", "SVAEMergingCarelessScaleLogIntegrator", "exp")])
def test_careless_net_configs_build_train_and_reach_every_scale_layer(suffix, cls_name, link):
    """`_enc_std_crlsnet{,_log}`: careless's 10 x 32 LeakyReLU scale network, identity kernels."""
    import yaml

    cfg = yaml.safe_load((CONFIGS / f"hewl1118_svae_merging_mlp_streak_pose_enc_std_crlsnet{suffix}.yaml").read_text())
    base = yaml.safe_load((CONFIGS / "hewl1118_svae_merging_mlp_streak_pose_enc_std.yaml").read_text())
    assert {**cfg, "integrator": {**cfg["integrator"], "name": "svae_merging"}} == base
    model = construct_integrator(cfg).train()
    assert type(model).__name__ == cls_name
    sf = model.scale_fn
    assert sf.link == link
    lins = [m for m in sf.net if isinstance(m, torch.nn.Linear)]
    acts = [m for m in sf.net if isinstance(m, torch.nn.LeakyReLU)]
    assert len(lins) == 11 and len(acts) == 10 and all(a.negative_slope == 0.01 for a in acts)
    assert all(m.out_features == 32 for m in lins[:-1]) and lins[-1].out_features == 1
    assert torch.equal(lins[1].weight, torch.eye(32)) and torch.equal(lins[0].weight, torch.eye(32, lins[0].in_features))
    counts, shoebox, mask, md = _batch()
    torch.manual_seed(0)
    out = model._step((counts, shoebox, mask, md), "train")
    assert torch.isfinite(out["loss"])
    out["loss"].backward()
    dead = [n for n, p in sf.named_parameters() if p.requires_grad and (p.grad is None or float(p.grad.abs().sum()) == 0)]
    assert not dead, dead


def test_careless_net_links():
    """linear: s = softplus_10(loc) * exp(image offset); exp: s = exp(loc) * exp(image offset)."""
    from integrator.model.scaling.chebyshev_scale import (
        LaueCarelessMLPScale,
        LaueCarelessMLPScaleLog,
    )

    kw = dict(lambda_min=0.97, lambda_max=1.25, beam_center=list(BEAM), r_max=1515.0, d_min=1.81, n_images=10,
              pe_frequencies=4)
    n = 7
    lam, x, y = torch.rand(n) * 0.28 + 0.97, torch.rand(n) * 3000 + 500, torch.rand(n) * 3000 + 500
    d, img = torch.rand(n) * 10 + 1.9, torch.randint(0, 10, (n,))
    for cls, at_init in ((LaueCarelessMLPScale, torch.nn.functional.softplus(torch.tensor(1.0), beta=10.0)),
                         (LaueCarelessMLPScaleLog, torch.tensor(1.0))):
        sf = cls(**kw)
        assert torch.allclose(sf(lam, x, y, d, img), at_init.expand(n), rtol=1e-6)
        with torch.no_grad():
            sf.image_log_scale.weight.normal_()
            sf.net[-1].weight.normal_(std=0.3)
        loc = sf.net(sf._features(lam, x, y, d, img, None)).squeeze(-1)
        core = torch.nn.functional.softplus(loc, beta=10.0) if sf.link == "linear" else loc.exp()
        assert torch.allclose(sf(lam, x, y, d, img), core * sf.image_log_scale(img).squeeze(-1).exp(), rtol=1e-5)


def test_difference_merging_config_builds_trains_and_reaches_scale_and_encoders():
    """`_enc_std_diff`: svae_difference_merging, the `_enc_std` config with only `integrator.name` changed."""
    import yaml

    cfg = yaml.safe_load((CONFIGS / "hewl1118_svae_merging_mlp_streak_pose_enc_std_diff.yaml").read_text())
    base = yaml.safe_load((CONFIGS / "hewl1118_svae_merging_mlp_streak_pose_enc_std.yaml").read_text())
    files = cfg["data_loader"]["args"]["shoebox_file_names"]
    assert files["reference"] == "metadata_merge_friedel.pt"
    same = {**cfg, "integrator": {**cfg["integrator"], "name": "svae_merging"}}
    same["data_loader"] = {**cfg["data_loader"], "args": {**cfg["data_loader"]["args"],
                           "shoebox_file_names": {**files, "reference": "metadata_merge.pt"}}}
    assert same == base
    model = construct_integrator(cfg).train()
    assert type(model).__name__ == "SVAEDifferenceMergingIntegrator"
    assert type(model.scale_fn).__name__ == "LaueMLPScale"
    counts, shoebox, mask, md = _batch()
    md["friedel_plus"] = md["centric"] | (md["asu_id"] % 2 == 0)
    torch.manual_seed(0)
    out = model._step((counts, shoebox, mask, md), "train")
    assert torch.isfinite(out["loss"])
    out["loss"].backward()
    dead = [n for n, p in model.named_parameters()
            if p.requires_grad and (n.startswith("scale_fn.") or n.startswith("encoders."))
            and (p.grad is None or float(p.grad.abs().sum()) == 0)]
    assert not dead, dead


def test_scaleonly_config_loads_trained_integration_freezes_it_and_trains_only_the_scale(tmp_path):
    """`_enc_scaleonly`: `_enc` warm-started from a checkpoint without scale_fn.*, everything but the scale frozen."""
    import yaml

    base = yaml.safe_load((CONFIGS / "hewl1118_svae_merging_mlp_streak_pose_enc.yaml").read_text())
    cfg = yaml.safe_load((CONFIGS / "hewl1118_svae_merging_mlp_streak_pose_enc_scaleonly.yaml").read_text())
    same = {**cfg, "integrator": {**cfg["integrator"], "args": dict(cfg["integrator"]["args"])},
            "optimizer": dict(cfg["optimizer"])}
    assert same["integrator"]["args"].pop("init_from_checkpoint").endswith("enc_e59_noscale.ckpt")
    assert same["optimizer"].pop("frozen_params") == ["encoders.", "surrogates.", "responsibility_head.", "loss."]
    assert same == base
    # a stand-in "trained" source: a fresh _enc model with every non-scale tensor perturbed, scale keys removed
    torch.manual_seed(1)
    src = construct_integrator(base)
    with torch.no_grad():
        for n, p in src.named_parameters():
            p.add_(0.01 * torch.randn_like(p))
    sd = {k: v for k, v in src.state_dict().items() if not k.startswith("scale_fn.")}
    ckpt = tmp_path / "noscale.ckpt"
    torch.save({"state_dict": sd}, ckpt)
    cfg["integrator"]["args"]["init_from_checkpoint"] = str(ckpt)
    torch.manual_seed(0)
    model = construct_integrator(cfg).train()
    fresh_scale = construct_integrator(base).scale_fn.state_dict()
    for k, v in model.state_dict().items():
        if k in sd:
            assert torch.equal(v, sd[k]), k
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    assert trainable and all(n.startswith("scale_fn.") for n in trainable)
    assert {n for n, _ in model.scale_fn.named_parameters()} == {n[len("scale_fn."):] for n in trainable}
    assert set(fresh_scale) == set(model.scale_fn.state_dict())
    opt = model.configure_optimizers()
    opt = opt["optimizer"] if isinstance(opt, dict) else (opt[0][0] if isinstance(opt, tuple) else opt)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    counts, shoebox, mask, md = _batch()
    out = model._step((counts, shoebox, mask, md), "train")
    assert torch.isfinite(out["loss"])
    opt.zero_grad()
    out["loss"].backward()
    opt.step()
    after = model.state_dict()
    moved = [k for k in before if not torch.equal(before[k], after[k])]
    assert moved and all(k.startswith("scale_fn.") for k in moved), moved


def test_bg_gate_config_builds_computes_svae_bg_responsibility_and_reaches_its_head():
    """`_enc_bggate`: svae_merging_bg_gate, `_enc` with only `integrator.name` changed."""
    import yaml

    cfg = yaml.safe_load((CONFIGS / "hewl1118_svae_merging_mlp_streak_pose_enc_bggate.yaml").read_text())
    base = yaml.safe_load((CONFIGS / "hewl1118_svae_merging_mlp_streak_pose_enc.yaml").read_text())
    assert {**cfg, "integrator": {**cfg["integrator"], "name": "svae_merging"}} == base
    model = construct_integrator(cfg).train()
    assert type(model).__name__ == "SVAEMergingBgGateIntegrator"
    assert model.responsibility_head is None
    assert not any(n.startswith("responsibility_head") for n, _ in model.named_parameters())
    counts, shoebox, mask, md = _batch()
    # the per-pixel gate the merge receives reproduces svae_bg's r = I0 p / (I0 p + B)
    b = counts.shape[0]
    raw = torch.randn(b) * 0.5 + 2.0
    prf = torch.softmax(torch.randn(b, P), -1)
    logits = prf.log() + torch.randn(b, 1)
    seen = {}

    def spy(self, logits_, gate_, *a, **k):
        seen["r"] = torch.sigmoid(logits_ + gate_)
        raise StopIteration

    from integrator.model.scaling.svae_merging import SVAEMergingIntegrator

    orig = SVAEMergingIntegrator._responsibility_merge
    SVAEMergingIntegrator._responsibility_merge = spy
    try:
        with pytest.raises(StopIteration):
            model._responsibility_merge(logits, raw, counts, torch.ones(b), prf, mask)
    finally:
        SVAEMergingIntegrator._responsibility_merge = orig
    b0 = torch.nn.functional.softplus(raw).unsqueeze(-1)
    i0 = ((prf * (counts - b0)).sum(-1, keepdim=True) / prf.pow(2).sum(-1, keepdim=True)).clamp_min(0)
    want = (i0 * prf / (i0 * prf + b0)).clamp(1e-6, 1 - 1e-6)
    assert torch.allclose(seen["r"], want, rtol=1e-4, atol=1e-6)
    torch.manual_seed(0)
    out = model._step((counts, shoebox, mask, md), "train")
    assert torch.isfinite(out["loss"])
    out["loss"].backward()
    dead = [n for n, p in model.named_parameters()
            if p.requires_grad and (n.startswith(("bg_head.", "encoders.", "scale_fn.")))
            and (p.grad is None or float(p.grad.abs().sum()) == 0)]
    assert not dead, dead


def _gig_model():
    import yaml

    cfg = yaml.safe_load((CONFIGS / "hewl1118_svae_merging_mlp_streak_pose_enc_gig.yaml").read_text())
    base = yaml.safe_load((CONFIGS / "hewl1118_svae_merging_mlp_streak_pose_enc.yaml").read_text())
    assert {**cfg, "integrator": {**cfg["integrator"], "name": "svae_merging"}} == base
    return construct_integrator(cfg)


def test_gig_config_builds_trains_and_reaches_nu_scale_bg_head_encoders_and_wilson():
    """`_enc_gig`: svae_merging_gig, `_enc` with only `integrator.name` changed."""
    model = _gig_model().train()
    assert type(model).__name__ == "SVAEMergingGIGIntegrator"
    assert float(model.nu()) == pytest.approx(50.0)
    counts, shoebox, mask, md = _batch()
    torch.manual_seed(0)
    out = model._step((counts, shoebox, mask, md), "train")
    assert torch.isfinite(out["loss"])
    out["loss"].backward()
    dead = [n for n, p in model.named_parameters()
            if p.requires_grad and n.startswith(("log_nu", "bg_head.", "encoders.", "scale_fn.", "loss."))
            and (p.grad is None or float(p.grad.abs().sum()) == 0)]
    assert not dead, dead
    assert not any(n.startswith("responsibility_head") for n, _ in model.named_parameters())


def test_gig_intensity_elbo_blocks_equal_their_monte_carlo_expectation():
    """At the returned fixed point, J-block + I-block = E_q[log p(I) + sum log p(J|I) - log q(I) - sum log q(J)]."""
    import numpy as np
    from scipy import stats

    from integrator.model.distributions.gig import gig_intensity_elbo

    model = _gig_model()
    torch.manual_seed(3)
    n_obs, P_ = 5, 49
    asu = torch.zeros(n_obs, dtype=torch.long)
    prf = torch.softmax(torch.randn(n_obs, P_), -1)
    counts = torch.poisson(3.0 + 400.0 * prf)
    r = torch.rand(n_obs, P_)
    mask = torch.ones(n_obs, P_)
    scale = 0.5 + torch.rand(n_obs)
    tau = torch.tensor([1.0 / 300.0])
    alpha = torch.tensor([1.0])
    with torch.no_grad():
        g = model._gig_merge(r, counts, mask, scale, prf, tau, alpha, asu, asu)
    nu = float(model.nu())
    p, a, b = (float(g[k][0]) for k in ("p_h", "a_h", "b_h"))
    ai, bi = g["a_i"].double().numpy(), g["b_i"].double().numpy()
    rng = np.random.default_rng(0)
    n = 400_000
    w = math.sqrt(a * b)
    I_ = stats.geninvgauss.rvs(p, w, scale=math.sqrt(b / a), size=n, random_state=rng)
    J = rng.gamma(ai[None, :], 1.0 / bi[None, :], size=(n, n_obs))
    logz = float(gig_intensity_elbo(*(torch.tensor(x, dtype=torch.float64) for x in (p, a, b))))
    log_q_i = -logz + (p - 1) * np.log(I_) - 0.5 * (a * I_ + b / I_)
    log_p_i = stats.gamma.logpdf(I_, 1.0, scale=300.0)
    log_p_j = stats.gamma.logpdf(J, nu, scale=I_[:, None] / nu).sum(1)
    log_q_j = stats.gamma.logpdf(J, ai[None, :], scale=1.0 / bi[None, :]).sum(1)
    f = log_p_i + log_p_j - log_q_i - log_q_j
    mc, se = f.mean(), f.std() / math.sqrt(n)
    analytic = float(g["j_block"].double().sum() + g["i_block"].double().sum())
    assert abs(mc - analytic) < 5 * se + 1e-3 * abs(analytic), (mc, se, analytic)


def test_gig_finalize_merge_fills_buffers_with_the_moment_matched_gig():
    from integrator.model.distributions.gig import gig_mean_var

    model = _gig_model()
    counts, shoebox, mask, md = _batch()
    model.finalize_merge([(counts, shoebox, mask, md)])
    unique = torch.unique(md["asu_id"])
    assert bool(model.buffer_seen[unique].all())
    with torch.no_grad():
        *_, uq, _, _, _, g = model._merge_inputs(counts, shoebox, mask, md, 1)
    mean, var = gig_mean_var(g["p_h"], g["a_h"], g["b_h"])
    qi = model.get_merged_qi()
    assert torch.allclose(qi.mean[uq], mean.float(), rtol=1e-4)
    assert torch.allclose(qi.variance[uq], var.float(), rtol=1e-3)


def test_lorentz_d2_config_fixes_d2_in_the_scale_drops_d_from_the_mlp_and_trains():
    """`_enc_lorentz_d2`: svae_merging_lorentz_d2, `_enc` with only `integrator.name` changed."""
    import yaml

    cfg = yaml.safe_load((CONFIGS / "hewl1118_svae_merging_mlp_streak_pose_enc_lorentz_d2.yaml").read_text())
    base = yaml.safe_load((CONFIGS / "hewl1118_svae_merging_mlp_streak_pose_enc.yaml").read_text())
    assert {**cfg, "integrator": {**cfg["integrator"], "name": "svae_merging"}} == base
    model = construct_integrator(cfg).train()
    ref = construct_integrator(base)
    assert type(model).__name__ == "SVAEMergingLorentzD2Integrator"
    sf = model.scale_fn
    assert type(sf).__name__ == "LaueMLPScaleLorentzD2"
    assert sf.net[0].in_features == ref.scale_fn.net[0].in_features - 1
    # s / d^2 does not depend on d: the MLP has no d input
    b = 64
    g = torch.Generator().manual_seed(3)
    lam = 0.98 + 0.26 * torch.rand(b, generator=g)
    x, y = BEAM[0] + 500 * torch.rand(b, generator=g), BEAM[1] + 500 * torch.rand(b, generator=g)
    img = torch.randint(0, 1000, (b,), generator=g)
    with torch.no_grad():
        s1 = sf(lam, x, y, torch.full((b,), 2.0), img)
        s2 = sf(lam, x, y, torch.full((b,), 5.0), img)
    torch.testing.assert_close(s2 / s1, torch.full((b,), 6.25), rtol=1e-5, atol=0)
    torch.manual_seed(0)
    counts, shoebox, mask, md = _batch()
    out = model._step((counts, shoebox, mask, md), "train")
    assert torch.isfinite(out["loss"])
    out["loss"].backward()
    dead = [n for n, p in model.named_parameters()
            if p.requires_grad and n.startswith(("encoders.", "scale_fn."))
            and (p.grad is None or float(p.grad.abs().sum()) == 0)]
    assert not dead, dead


@pytest.mark.parametrize("base", ["enc", "enc_lorentz_d2"])
def test_ema_configs_differ_only_in_the_trainer_ema_and_checkpoint_the_average(base, tmp_path):
    """`_enc_ema`, `_enc_lorentz_d2_ema`: the base with trainer.ema_decay 0.9999 from epoch 40 and nothing else."""
    import yaml

    from integrator.callbacks.ema import ParameterEMA
    from integrator.utils.factory_utils import construct_trainer

    cfg = yaml.safe_load((CONFIGS / f"hewl1118_svae_merging_mlp_streak_pose_{base}_ema.yaml").read_text())
    ref = yaml.safe_load((CONFIGS / f"hewl1118_svae_merging_mlp_streak_pose_{base}.yaml").read_text())
    assert (cfg["trainer"].pop("ema_decay"), cfg["trainer"].pop("ema_start_epoch")) == (0.9999, 40)
    assert cfg == ref
    cfg = yaml.safe_load((CONFIGS / f"hewl1118_svae_merging_mlp_streak_pose_{base}_ema.yaml").read_text())
    cfg["trainer"].update(accelerator="cpu", logger=False)
    assert any(isinstance(c, ParameterEMA) for c in construct_trainer(cfg).callbacks)
    # a 2-epoch CPU fit with the average starting at epoch 1. The epoch checkpoints, which the scoring
    # chain reads, hold the average as state_dict and the live parameters under current_model_state.
    from pytorch_lightning.callbacks import ModelCheckpoint

    cfg["trainer"].update(max_epochs=2, check_val_every_n_epoch=1, ema_start_epoch=1, ema_decay=0.5)
    torch.manual_seed(0)
    model = construct_integrator(cfg)
    batches = [_batch(seed=s) for s in range(3)]
    loader = torch.utils.data.DataLoader(batches, batch_size=None, collate_fn=lambda x: x)
    ckpt = ModelCheckpoint(dirpath=tmp_path, filename="{epoch:04d}", save_top_k=-1, save_on_train_epoch_end=True)
    t = construct_trainer(cfg, callbacks=[ckpt])
    t.fit(model, loader, torch.utils.data.DataLoader(batches[:1], batch_size=None, collate_fn=lambda x: x))
    ck = torch.load(tmp_path / "epoch=0001.ckpt", map_location="cpu", weights_only=False)
    sd, live = ck["state_dict"], ck["current_model_state"]
    names = [n for n, p in model.named_parameters() if n.startswith("scale_fn.")]
    assert names and all(torch.isfinite(sd[n]).all() for n in names)
    assert any(not torch.equal(sd[n], live[n]) for n in names)


def test_base_lorentz_d2_ema_config_fixes_d2_without_careless_inputs():
    """`_lorentz_d2_ema`: the base (no positional encoding, no per-image offset) on svae_merging_lorentz_d2 with EMA."""
    import yaml

    cfg = yaml.safe_load((CONFIGS / "hewl1118_svae_merging_mlp_streak_pose_lorentz_d2_ema.yaml").read_text())
    base = yaml.safe_load((CONFIGS / "hewl1118_svae_merging_mlp_streak_pose.yaml").read_text())
    assert (cfg["trainer"].pop("ema_decay"), cfg["trainer"].pop("ema_start_epoch")) == (0.9999, 40)
    assert {**cfg, "integrator": {**cfg["integrator"], "name": "svae_merging"}} == base
    model = construct_integrator(cfg).train()
    sf = model.scale_fn
    assert type(model).__name__ == "SVAEMergingLorentzD2Integrator"
    assert type(sf).__name__ == "LaueMLPScaleLorentzD2"
    # inputs are (lambda, x, y) only: no d, no encoded columns, no per-image term
    assert sf.net[0].in_features == 3 and sf.pe_frequencies == 0 and sf.n_images == 0
    assert not any("image_log_scale" in n for n, _ in sf.named_parameters())
    b = 64
    g = torch.Generator().manual_seed(3)
    lam = 0.98 + 0.26 * torch.rand(b, generator=g)
    x, y = BEAM[0] + 500 * torch.rand(b, generator=g), BEAM[1] + 500 * torch.rand(b, generator=g)
    with torch.no_grad():
        s1 = sf(lam, x, y, torch.full((b,), 2.0))
        s2 = sf(lam, x, y, torch.full((b,), 5.0))
    torch.testing.assert_close(s2 / s1, torch.full((b,), 6.25), rtol=1e-5, atol=0)
    torch.manual_seed(0)
    counts, shoebox, mask, md = _batch()
    out = model._step((counts, shoebox, mask, md), "train")
    assert torch.isfinite(out["loss"])
    out["loss"].backward()
    dead = [n for n, p in model.named_parameters()
            if p.requires_grad and n.startswith(("encoders.", "scale_fn."))
            and (p.grad is None or float(p.grad.abs().sum()) == 0)]
    assert not dead, dead


def test_fast_config_changes_only_the_schedule_and_samples():
    """`_lorentz_d2_ema_fast`: `_lorentz_d2_ema` with mc 4, 15 epochs, warmup 2, EMA 0.9998 from epoch 7."""
    import yaml

    cfg = yaml.safe_load((CONFIGS / "hewl1118_svae_merging_mlp_streak_pose_lorentz_d2_ema_fast.yaml").read_text())
    ref = yaml.safe_load((CONFIGS / "hewl1118_svae_merging_mlp_streak_pose_lorentz_d2_ema.yaml").read_text())
    assert cfg["integrator"]["args"].pop("mc_samples") == 4 and ref["integrator"]["args"].pop("mc_samples") == 50
    assert cfg["optimizer"].pop("warmup_epochs") == 2 and ref["optimizer"].pop("warmup_epochs") == 5
    for k, v, w in (("max_epochs", 15, 60), ("ema_decay", 0.9998, 0.9999), ("ema_start_epoch", 7, 40)):
        assert cfg["trainer"].pop(k) == v and ref["trainer"].pop(k) == w
    assert cfg == ref
    cfg = yaml.safe_load((CONFIGS / "hewl1118_svae_merging_mlp_streak_pose_lorentz_d2_ema_fast.yaml").read_text())
    model = construct_integrator(cfg).train()
    assert type(model.scale_fn).__name__ == "LaueMLPScaleLorentzD2" and model.mc_samples == 4
    torch.manual_seed(0)
    counts, shoebox, mask, md = _batch()
    out = model._step((counts, shoebox, mask, md), "train")
    assert torch.isfinite(out["loss"])


def test_img_config_adds_only_the_per_image_offset_and_it_trains():
    """`_lorentz_d2_img_ema`: `_lorentz_d2_ema` plus `scale_n_images` 1000; the offset starts at 0 and gets gradient."""
    import yaml

    cfg = yaml.safe_load((CONFIGS / "hewl1118_svae_merging_mlp_streak_pose_lorentz_d2_img_ema.yaml").read_text())
    ref = yaml.safe_load((CONFIGS / "hewl1118_svae_merging_mlp_streak_pose_lorentz_d2_ema.yaml").read_text())
    assert cfg["integrator"]["args"].pop("scale_n_images") == 1000
    assert cfg == ref
    cfg["integrator"]["args"]["scale_n_images"] = 1000
    model = construct_integrator(cfg).train()
    sf = model.scale_fn
    assert type(sf).__name__ == "LaueMLPScaleLorentzD2"
    assert sf.net[0].in_features == 3 and sf.pe_frequencies == 0 and sf.n_images == 1000
    offsets = [p for n, p in sf.named_parameters() if "image_log_scale" in n]
    assert len(offsets) == 1 and offsets[0].numel() == 1000 and float(offsets[0].detach().abs().sum()) == 0.0
    torch.manual_seed(0)
    counts, shoebox, mask, md = _batch()
    out = model._step((counts, shoebox, mask, md), "train")
    assert torch.isfinite(out["loss"])
    out["loss"].backward()
    dead = [n for n, p in model.named_parameters()
            if p.requires_grad and n.startswith(("encoders.", "scale_fn."))
            and (p.grad is None or float(p.grad.abs().sum()) == 0)]
    assert not dead, dead
    seen = md["image_num"].long().unique()
    assert bool((offsets[0].grad[seen] != 0).all())


def test_mc4_config_changes_only_the_sample_count():
    """`_lorentz_d2_ema_mc4`: `_lorentz_d2_ema` with mc_samples 4 and the 60-epoch schedule kept."""
    import yaml

    cfg = yaml.safe_load((CONFIGS / "hewl1118_svae_merging_mlp_streak_pose_lorentz_d2_ema_mc4.yaml").read_text())
    ref = yaml.safe_load((CONFIGS / "hewl1118_svae_merging_mlp_streak_pose_lorentz_d2_ema.yaml").read_text())
    assert cfg["integrator"]["args"].pop("mc_samples") == 4 and ref["integrator"]["args"].pop("mc_samples") == 50
    assert cfg == ref
    cfg["integrator"]["args"]["mc_samples"] = 4
    model = construct_integrator(cfg).train()
    assert model.mc_samples == 4 and type(model.scale_fn).__name__ == "LaueMLPScaleLorentzD2"
    torch.manual_seed(0)
    counts, shoebox, mask, md = _batch()
    out = model._step((counts, shoebox, mask, md), "train")
    assert torch.isfinite(out["loss"])
