"""Laue harmonic overlaps: `svae_merging_lorentz_d2_harmonic`, its rb export, and `drop_harmonic_overlaps`.

A spot indexed n*h0 also holds every order m*h0 of its ray that falls in the band, so its pixel rate is
sum_k s_k I_{h_k} p + b.  The class splits the spot's signal among its orders by EM and reduces to
`svae_merging_lorentz_d2` when a batch carries no other orders; the rb export does the same with
least squares; the loader option leaves the overlapped rows out instead.
"""

import importlib.util
import pathlib

import numpy as np
import pytest
import torch
import yaml

from integrator.cli.utils.merged_rb import merge
from integrator.data_loaders.poly_data_module import PolychromaticDataModule
from integrator.utils.factory_utils import construct_integrator

ROOT = pathlib.Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs" / "poly"
BASE = "hewl1118_svae_merging_mlp_streak_pose_lorentz_d2_img_ema"

_spec = importlib.util.spec_from_file_location("hewl1118_tests", ROOT / "tests" / "test_hewl1118_svae_merging.py")
_hewl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_hewl)
_batch = _hewl._batch


def _cfg(suffix):
    return yaml.safe_load((CONFIGS / f"{BASE}{suffix}.yaml").read_text())


def test_configs_change_only_the_harmonic_keys():
    base, drop, harm = _cfg(""), _cfg("_dropharm"), _cfg("_harmonic")
    for c in (drop, harm):
        files = c["data_loader"]["args"]["shoebox_file_names"]
        assert files.pop("reference") == "metadata_merge_harmonic.pt"
        base["data_loader"]["args"]["shoebox_file_names"]["reference"] = files["reference"] = "-"
    assert drop["data_loader"]["args"].pop("drop_harmonic_overlaps") is True
    assert drop == base
    assert harm["integrator"].pop("name") == "svae_merging_lorentz_d2_harmonic"
    assert harm["integrator"]["args"].pop("n_hkl") == 23040
    assert harm["integrator"]["args"].pop("asu_id_to_hkl_path") == "asu_id_to_hkl_harmonic.pt"
    assert harm["data_loader"]["args"].pop("group_by_key") == "harmonic_group_id"
    extra = harm["data_loader"]["args"].pop("extra_columns")
    assert extra == [f"harmonic_{q}_{k}" for k in range(1, 10) for q in ("asu_id", "wavelength", "d")]
    b = {**base, "integrator": {k: v for k, v in base["integrator"].items() if k != "name"}}
    b["integrator"]["args"] = {k: v for k, v in base["integrator"]["args"].items() if k != "n_hkl"}
    b["data_loader"] = {**base["data_loader"], "args": {k: v for k, v in base["data_loader"]["args"].items()
                                                        if k != "group_by_key"}}
    assert harm == b


def _models():
    torch.manual_seed(0)
    parent = construct_integrator(_cfg(""))
    child = construct_integrator(_cfg("_harmonic"))
    params = {n: p for n, p in parent.state_dict().items() if "buffer" not in n and "seen" not in n}
    missing = child.load_state_dict(params, strict=False)
    assert not missing.unexpected_keys
    assert type(child).__name__ == "SVAEMergingLorentzD2HarmonicIntegrator"
    return parent.train(), child.train()


def _with_orders(md, rows, orders, k_max=2):
    """Add harmonic columns: rows[i] carries orders[i] = [(asu, wl_factor), ...] (wavelength and d times factor)."""
    md = dict(md)
    b = md["asu_id"].shape[0]
    for k in range(1, k_max + 1):
        md[f"harmonic_asu_id_{k}"] = torch.full((b,), -1, dtype=torch.long)
        md[f"harmonic_wavelength_{k}"] = torch.zeros(b)
        md[f"harmonic_d_{k}"] = torch.zeros(b)
    for r, ords in zip(rows, orders):
        for k, (aid, f) in enumerate(ords, start=1):
            md[f"harmonic_asu_id_{k}"][r] = aid
            md[f"harmonic_wavelength_{k}"][r] = md["wavelength"][r] * f
            md[f"harmonic_d_{k}"][r] = md["d"][r] * f
    return md


def test_reduces_to_the_parent_without_other_orders():
    parent, child = _models()
    counts, shoebox, mask, md = _batch()
    for md_child in (md, _with_orders(md, [], [])):
        torch.manual_seed(1)
        a = parent._step((counts, shoebox, mask, md), "train")["loss"]
        torch.manual_seed(1)
        b = child._step((counts, shoebox, mask, md_child), "train")["loss"]
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-5)


def test_split_conserves_signal_is_the_em_fixed_point_and_reaches_an_unobserved_order():
    _, child = _models()
    counts, shoebox, mask, md = _batch()
    asu = md["asu_id"]
    r_over = int(torch.nonzero(asu == 6)[0])  # an observation of reflection 6 also holds 8 and 99
    md = _with_orders(md, [r_over], [[(8, 0.9), (99, 0.8)]])
    out = child._forward_impl(counts, shoebox, mask, md)
    ctx = child._ctx
    w, pobs, pinv = ctx["pair_weight"], ctx["pair_obs"], ctx["pair_inv"]
    b = counts.shape[0]
    torch.testing.assert_close(torch.zeros(b).index_add_(0, pobs, w), torch.ones(b))
    # signal conserved: sum over reflections of (alpha_h - alpha_W) equals the summed signal counts
    m = mask.float()
    r = out["responsibility"]
    torch.testing.assert_close((out["alpha_h"] - child.alpha_W).sum(), (r * counts * m).sum(), rtol=1e-4, atol=1e-3)
    # the overlapped observation's weights are s_k I_k / sum_j s_j I_j at the returned posterior means
    i_hat = (out["alpha_h"] / out["beta_h"]).detach()
    sel = pobs == r_over
    s_k = ctx["pair_scale"][sel]
    want = s_k * i_hat[pinv[sel]]
    torch.testing.assert_close(w[sel], (want / want.sum()).detach(), rtol=2e-2, atol=1e-4)
    # 99 is reached only through that spot: a row of its own with the spot's exposure for its scale
    unique = out["unique_hkls"]
    assert 99 in unique.tolist() and 8 in unique.tolist()
    row99 = int((unique == 99).nonzero())
    pmean = child._profile_terms(out["qp"], b, counts.device)[0].reshape(b, -1)
    expo = (ctx["pair_scale"][sel][2] * (pmean[r_over] * m[r_over]).sum()).detach()
    torch.testing.assert_close((out["beta_h"][row99] - out["tau_h"][row99]).detach(), expo, rtol=1e-4, atol=1e-6)
    # each order's scale is the scale model at that order's wavelength and d
    s_direct = child.scale_fn(md["harmonic_wavelength_1"][r_over:r_over + 1], md["xyzcal.px.0"][r_over:r_over + 1],
                              md["xyzcal.px.1"][r_over:r_over + 1], md["harmonic_d_1"][r_over:r_over + 1],
                              md["image_num"][r_over:r_over + 1])
    torch.testing.assert_close(ctx["scale"][r_over, 1], s_direct.reshape(()))


def test_unobserved_order_takes_the_centric_flag_and_the_step_trains(monkeypatch):
    _, child = _models()
    counts, shoebox, mask, md = _batch()
    r_c = int(torch.nonzero(md["centric"])[0])
    md = _with_orders(md, [r_c], [[(99, 0.85)]])
    parent_cls = type(child).__mro__[1]
    orig = parent_cls._wilson_kl_per_hkl
    seen = {}

    def spy(self, qi_h, tau_h, centric=None):
        seen["c"] = centric
        return orig(self, qi_h, tau_h, centric)

    monkeypatch.setattr(parent_cls, "_wilson_kl_per_hkl", spy)
    torch.manual_seed(0)
    res = child._step((counts, shoebox, mask, md), "train")
    out = child._forward_impl(counts, shoebox, mask, md)
    row99 = int((out["unique_hkls"] == 99).nonzero())
    assert bool(seen["c"][row99])  # set from the centric observation whose spot carries it
    loss = res["loss"]
    assert torch.isfinite(loss)
    loss.backward()
    dead = [n for n, p in child.named_parameters()
            if p.requires_grad and n.startswith(("encoders.", "scale_fn."))
            and (p.grad is None or float(p.grad.abs().sum()) == 0)]
    assert not dead, dead


def test_finalize_merge_fills_the_unobserved_order():
    _, child = _models()
    counts, shoebox, mask, md = _batch()
    r_over = int(torch.nonzero(md["asu_id"] == 6)[0])
    md = _with_orders(md, [r_over], [[(99, 0.8)]])
    child.finalize_merge([(counts, shoebox, mask, md)])
    assert bool(child.buffer_seen[99]) and float(child.beta_buffer[99]) > 0
    assert int(child.buffer_seen.sum()) == len(set(md["asu_id"].tolist())) + 1


def test_rb_merge_recovers_overlapped_intensities_from_noise_free_counts():
    """Two reflections seen alone, plus spots that hold both: x_1 and x_2 exactly, with the orders; biased without."""
    p_pix = 49
    prof = torch.exp(-((torch.arange(p_pix) - 24.0) ** 2) / 20.0)
    prof = prof / prof.sum()
    truth = np.array([400.0, 900.0])
    rows = []  # (asu of indexed order, scale0, [(asu, scale)] other orders)
    for _ in range(4):
        rows.append((0, 1.0, []))
        rows.append((1, 0.7, []))
    for s0, s1 in ((0.9, 0.5), (1.1, 0.6), (0.8, 0.4)):
        rows.append((0, s0, [(1, s1)]))
    n = len(rows)
    bg = torch.full((n,), 2.0)
    order_asu = torch.full((n, 2), -1, dtype=torch.long)
    order_scale = torch.zeros(n, 2)
    counts = torch.zeros(n, p_pix)
    for i, (a0, s0, others) in enumerate(rows):
        order_asu[i, 0], order_scale[i, 0] = a0, s0
        total = s0 * truth[a0]
        for k, (a, s) in enumerate(others, start=1):
            order_asu[i, k], order_scale[i, k] = a, s
            total += s * truth[a]
        counts[i] = total * prof + bg[i]
    obs = {"counts": counts, "mask": torch.ones(n, p_pix), "profile": prof.expand(n, -1).clone(), "background": bg,
           "scale": order_scale[:, 0].clone(), "d": torch.full((n,), 2.5), "asu_id": order_asu[:, 0].clone()}
    plain = merge(obs, 2, truth * 1.2, n_iter=8, estimate_scale_error=False)
    harm = merge(dict(obs, order_asu=order_asu, order_scale=order_scale, order_d=torch.full((n, 2), 2.5)),
                 2, truth * 1.2, n_iter=8, estimate_scale_error=False)
    np.testing.assert_allclose(harm.I, truth, rtol=1e-3)
    assert plain.I[0] > truth[0] * 1.2  # the indexed order takes the other order's photons
    assert harm.n_obs.tolist() == [7, 7]


def _write(tmp_path, n=60, p=25):
    g = np.random.default_rng(0)
    np.save(tmp_path / "counts.npy", g.poisson(5.0, size=(n, p)).astype(np.float32))
    np.save(tmp_path / "masks.npy", np.ones((n, p), np.float32))
    ref = {"image_num": torch.arange(n).float(), "d": torch.full((n,), 2.0), "asu_id": torch.arange(n),
           "refl_ids": torch.arange(n), "H": torch.zeros(n), "K": torch.zeros(n), "L": torch.zeros(n),
           "n_harmonics": torch.tensor([1] * 50 + [2] * 7 + [3] * 3)}
    torch.save(ref, tmp_path / "with.pt")
    torch.save({k: v for k, v in ref.items() if k != "n_harmonics"}, tmp_path / "without.pt")
    (tmp_path / "dataset.yaml").write_text(yaml.safe_dump({"polychromatic": True,
                                                            "stats": {"raw": [0.0, 1.0], "anscombe": [0.0, 1.0]}}))


@pytest.mark.parametrize("drop", [False, True])
def test_drop_option_removes_exactly_the_overlapped_rows(tmp_path, drop):
    _write(tmp_path)
    dm = PolychromaticDataModule(data_dir=tmp_path, num_workers=0, min_valid_pixels=1, drop_harmonic_overlaps=drop,
                                 shoebox_file_names={"counts": "counts.npy", "masks": "masks.npy", "reference": "with.pt"})
    dm.setup()
    kept = dm.full_dataset.reference["refl_ids"]
    assert kept.tolist() == (list(range(50)) if drop else list(range(60)))


def test_drop_option_needs_the_column(tmp_path):
    _write(tmp_path)
    dm = PolychromaticDataModule(data_dir=tmp_path, num_workers=0, min_valid_pixels=1, drop_harmonic_overlaps=True,
                                 shoebox_file_names={"counts": "counts.npy", "masks": "masks.npy", "reference": "without.pt"})
    with pytest.raises(KeyError, match="n_harmonics"):
        dm.setup()


def _harmonic_obs(rows, truth, p_pix=49):
    prof = torch.exp(-((torch.arange(p_pix) - 24.0) ** 2) / 20.0)
    prof = prof / prof.sum()
    n, k_max = len(rows), 1 + max(len(r[2]) for r in rows)
    bg = torch.full((n,), 2.0)
    order_asu = torch.full((n, k_max), -1, dtype=torch.long)
    order_scale = torch.zeros(n, k_max)
    counts = torch.zeros(n, p_pix)
    for i, (a0, s0, others) in enumerate(rows):
        order_asu[i, 0], order_scale[i, 0] = a0, s0
        total = s0 * truth[a0]
        for k, (a, s) in enumerate(others, start=1):
            order_asu[i, k], order_scale[i, k] = a, s
            total += s * truth[a]
        counts[i] = total * prof + bg[i]
    return {"counts": counts, "mask": torch.ones(n, p_pix), "profile": prof.expand(n, -1).clone(), "background": bg,
            "scale": order_scale[:, 0].clone(), "d": torch.full((n,), 2.5), "asu_id": order_asu[:, 0].clone(),
            "order_asu": order_asu, "order_scale": order_scale, "order_d": torch.full((n, k_max), 2.5)}


def test_em_split_recovers_overlapped_intensities_when_each_order_is_also_seen_alone():
    truth = np.array([400.0, 900.0])
    rows = [(0, 1.0, []), (1, 0.7, [])] * 4 + [(0, s0, [(1, s1)]) for s0, s1 in ((0.9, 0.5), (1.1, 0.6), (0.8, 0.4))]
    em = merge(_harmonic_obs(rows, truth), 2, truth * 1.2, n_iter=60, estimate_scale_error=False,
               harmonic_split="em")
    np.testing.assert_allclose(em.I, truth, rtol=1e-3)
    assert em.n_obs.tolist() == [7, 7]


def test_em_split_of_orders_only_seen_together_stays_finite_and_reproduces_each_spot():
    truth = np.array([400.0, 900.0])
    rows = [(0, s0, [(1, s1)]) for s0, s1 in ((0.9, 0.85), (1.1, 1.0), (0.8, 0.78), (1.0, 0.95))]
    obs = _harmonic_obs(rows, truth)
    em = merge(obs, 2, np.array([700.0, 600.0]), n_iter=3, estimate_scale_error=False, harmonic_split="em")
    assert np.all(np.isfinite(em.I)) and np.all(em.I > 0)
    s = obs["order_scale"].double().numpy()
    totals = s @ em.I
    np.testing.assert_allclose(totals, s @ truth, rtol=0.02)


def test_harmonic_split_must_be_known():
    with pytest.raises(ValueError, match="harmonic_split"):
        merge(_harmonic_obs([(0, 1.0, [])], np.array([1.0])), 1, np.ones(1), harmonic_split="bad")
