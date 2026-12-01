"""`svae_difference_merging`, built through `construct_integrator`.

The class is `svae_merging` with the merge regrouped on the Friedel-pooled id
and an empirical-Bayes anomalous difference on top, ported from
`amortized-merging` 5aab1f0e. These tests pin the parts a port can get wrong
without anything failing at run time: the common mode is the parent's merge,
every parameter is reached by the gradient, the method-of-moments sigma moves
only in training, and the export writes both mates with centric pairs equal.
"""

import copy

import pytest
import torch

from integrator.utils.factory_utils import construct_integrator

N_PIX = 441


def _cfg(tmp_path, name="svae_difference_merging", **extra):
    args = {
        "data_dim": "2d",
        "d": 1,
        "h": 21,
        "w": 21,
        "n_hkl": 40,
        "mc_samples": 4,
        "scale_frame_max": 1000.0,
        "responsibility_gate_init": -2.0,
        "wilson_centric_prior": True,
        "scaling_lr": 1e-3,
    }
    args.update(extra)
    return {
        "integrator": {"name": name, "args": args},
        "optimizer": {"lr": 2e-3},
        "encoders": [
            {"name": "profile_encoder", "args": {"data_dim": "2d"}},
            {"name": "intensity_encoder", "args": {"data_dim": "2d"}},
        ],
        "surrogates": {
            "qp": {
                "name": "learned_basis_profile",
                "args": {"input_dim": 64, "output_dim": N_PIX},
            },
        },
        "loss": {
            "name": "monochromatic_wilson",
            "args": {
                "eps": 1e-6,
                "lp_correction": False,
                "intensity_kl_weight": 0.0,
            },
        },
        "data_loader": {
            "name": "rotation_data",
            "args": {"data_dir": str(tmp_path)},
        },
    }


def _batch(n_pooled=8, per_mate=3, centric=(0, 5), seed=0):
    """Complete Friedel pairs: `asu_id = 2*pooled + minus`, one id if centric."""
    g = torch.Generator().manual_seed(seed)
    pooled, plus = [], []
    for p in range(n_pooled):
        for sign in (True, False):
            pooled += [p] * per_mate
            plus += [sign] * per_mate
    pooled = torch.tensor(pooled)
    plus = torch.tensor(plus)
    is_centric = torch.isin(pooled, torch.tensor(centric))
    asu = torch.where(is_centric, 2 * pooled, 2 * pooled + (~plus).long())
    b = pooled.numel()
    metadata = {
        "asu_id": asu,
        "nonanom_id": pooled,
        "friedel_plus": plus,
        "centric": is_centric,
        "d": (torch.rand(b, generator=g) + 1.5)[pooled % n_pooled],
        "group_label": torch.zeros(b),
        "xyzcal.px.0": torch.rand(b, generator=g) * 2000,
        "xyzcal.px.1": torch.rand(b, generator=g) * 2000,
        "xyzcal.px.2": torch.rand(b, generator=g) * 1000,
        "lp": torch.rand(b, generator=g) * 0.5 + 0.5,
    }
    # a bright spot on a flat background, brighter on the + side so the
    # acentric pairs carry a Bijvoet difference
    yy, xx = torch.meshgrid(torch.arange(21), torch.arange(21), indexing="ij")
    spot = torch.exp(-((yy - 10) ** 2 + (xx - 10) ** 2) / 6.0).reshape(-1)
    level = 200.0 * (1.0 + 0.3 * plus.float() * (~is_centric).float())
    rate = 5.0 + level[:, None] * spot[None, :] / spot.sum()
    counts = torch.poisson(rate, generator=g)
    shoebox = (counts - counts.mean()) / counts.std()
    mask = torch.ones(b, N_PIX)
    return counts, shoebox, mask, metadata


def test_it_builds_through_the_factory(tmp_path):
    from integrator.model.scaling import SVAEDifferenceMergingIntegrator

    model = construct_integrator(_cfg(tmp_path))
    assert isinstance(model, SVAEDifferenceMergingIntegrator)
    assert float(model.sigma_delta_sq) == pytest.approx(0.05**2)
    assert "sigma_delta_sq" in model.state_dict()
    # the parent's potential head and the qbg/qi surrogates are dropped
    assert not hasattr(model, "alpha_head")
    assert "qbg" not in model.surrogates


def test_the_optimizer_block_reaches_the_model(tmp_path):
    """svae_merging ignores `optimizer:`; this class must not (June lr 0.002)."""
    cfg = _cfg(tmp_path)
    cfg["optimizer"] = {"lr": 2e-3}
    model = construct_integrator(cfg)
    assert model.lr == pytest.approx(2e-3)
    groups = model._build_optimizer().param_groups
    scale_group = [g for g in groups if g.get("lr") == pytest.approx(1e-3)]
    other = [g for g in groups if g.get("lr") == pytest.approx(2e-3)]
    assert scale_group and other


def test_common_mode_is_the_parent_merge_on_the_pooled_id(tmp_path):
    """Same weights: I0 equals svae_merging's merge with asu_id := nonanom_id."""
    torch.manual_seed(0)
    child = construct_integrator(_cfg(tmp_path))
    parent = construct_integrator(_cfg(tmp_path, name="svae_merging"))
    missing = parent.load_state_dict(child.state_dict(), strict=False)
    assert missing.missing_keys == []
    assert missing.unexpected_keys == ["sigma_delta_sq"]
    child.eval()
    parent.eval()

    counts, shoebox, mask, metadata = _batch()
    meta_parent = copy.copy(metadata)
    meta_parent["asu_id"] = metadata["nonanom_id"]
    with torch.no_grad():
        out_c = child(counts, shoebox, mask, metadata)
        out_p = parent(counts, shoebox, mask, meta_parent)
    assert torch.allclose(out_c["alpha_h"], out_p["alpha_h"])
    assert torch.allclose(out_c["beta_h"], out_p["beta_h"])
    assert torch.allclose(out_c["tau_h"], out_p["tau_h"])
    assert torch.equal(out_c["inverse"], out_p["inverse"])


def test_centric_pairs_carry_no_difference(tmp_path):
    model = construct_integrator(_cfg(tmp_path))
    counts, shoebox, mask, metadata = _batch()
    out = model(counts, shoebox, mask, metadata)
    centric = out["centric_pooled"]
    assert centric.sum() == 2
    assert torch.all(out["mu_delta"][centric] == 0)
    assert torch.all(out["mu_delta"][~centric].abs() <= 0.95)


def test_every_trainable_parameter_receives_gradient(tmp_path):
    """A module built and never reached is invisible; this is the guard."""
    torch.manual_seed(1)
    model = construct_integrator(_cfg(tmp_path))
    model.train()
    counts, shoebox, mask, metadata = _batch()
    out = model(counts, shoebox, mask, metadata)
    fwd = out["forward_out"]
    loss = model.loss(
        rate=fwd["rates"],
        counts=fwd["counts"],
        qp=out["qp"],
        qi=out["qi"],
        qbg=out["qbg"],
        mask=fwd["mask"],
        group_labels=metadata["group_label"].long(),
        metadata=metadata,
    )["loss"]
    kl = model._wilson_kl_per_hkl(out["qi_h"], out["tau_h"]).sum()
    (loss + kl / counts.shape[0]).backward()

    dead = [
        n
        for n, p in model.named_parameters()
        if p.requires_grad and (p.grad is None or not torch.any(p.grad != 0))
    ]
    assert dead == []


def test_sigma_moves_in_training_and_not_in_eval(tmp_path):
    model = construct_integrator(_cfg(tmp_path))
    counts, shoebox, mask, metadata = _batch()
    s0 = float(model.sigma_delta_sq)

    model.eval()
    with torch.no_grad():
        model(counts, shoebox, mask, metadata)
    assert float(model.sigma_delta_sq) == s0

    model.train()
    with torch.no_grad():
        model(counts, shoebox, mask, metadata)
    assert float(model.sigma_delta_sq) != s0


def test_finalize_writes_both_mates_and_centrics_once(tmp_path):
    model = construct_integrator(_cfg(tmp_path))
    batch = _batch()
    model.finalize_merge([batch])

    _, _, _, metadata = batch
    asu = metadata["asu_id"]
    assert torch.equal(
        model.buffer_seen.nonzero().squeeze(-1), torch.unique(asu)
    )
    mean = model.alpha_buffer / model.beta_buffer
    # acentric pairs: + and - differ, and their average is the common mode
    acentric_pooled = [p for p in range(8) if p not in (0, 5)]
    plus_ids = torch.tensor([2 * p for p in acentric_pooled])
    minus_ids = plus_ids + 1
    assert torch.all(mean[plus_ids] != mean[minus_ids])
    # centric pairs have one id and were written exactly once (no raise)
    assert bool(model.buffer_seen[0]) and not bool(model.buffer_seen[1])


def test_finalize_refuses_a_pair_split_across_batches(tmp_path):
    model = construct_integrator(_cfg(tmp_path))
    counts, shoebox, mask, metadata = _batch()
    half = counts.shape[0] // 2 + 1  # cuts one pair in two
    first = (
        counts[:half],
        shoebox[:half],
        mask[:half],
        {k: v[:half] for k, v in metadata.items()},
    )
    second = (
        counts[half - 1 :],
        shoebox[half - 1 :],
        mask[half - 1 :],
        {k: v[half - 1 :] for k, v in metadata.items()},
    )
    with pytest.raises(RuntimeError, match="nonanom_id"):
        model.finalize_merge([first, second])


@pytest.mark.parametrize(
    "key,value", [("gate_em_iters", 2), ("responsibility_per_pixel", True)]
)
def test_parent_diagnostics_are_refused(tmp_path, key, value):
    with pytest.raises(ValueError, match=key):
        construct_integrator(_cfg(tmp_path, **{key: value}))


def test_missing_friedel_columns_fail_with_a_message(tmp_path):
    model = construct_integrator(_cfg(tmp_path))
    counts, shoebox, mask, metadata = _batch()
    del metadata["friedel_plus"]
    with pytest.raises(KeyError, match="friedel_plus"):
        model(counts, shoebox, mask, metadata)
