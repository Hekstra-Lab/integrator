"""`svae_refinement`, built through `construct_integrator`.

`svae_bg` with the geometric profile, as in the DHFR sim arms, whose intensity
prior is the sigma_A distribution given an atomic model. Built from the shaken
7LVC model and the pinned R-free flags at 3 A so the structure factors take
seconds.
"""

from pathlib import Path

import numpy as np
import pytest
import torch
from torch.distributions import Gamma, kl_divergence

pytest.importorskip("SFC_Torch")

from integrator.utils.factory_utils import construct_integrator  # noqa: E402

REF = Path(__file__).resolve().parents[1] / "reference_data"
PDB = REF / "shaken_7lvc_noh.pdb"
RFREE = REF / "sim_7lvc_rfree.mtz"
DMIN = 3.0
SIDE = 25
BEAM = [2074.5, 2181.5]


def _cfg(tmp_path, name="svae_refinement", integrator=None, loss=None):
    args = {
        "encoder_out": 32,
        "mc_samples": 4,
        "data_dim": "2d",
        "d": 1,
        "h": SIDE,
        "w": SIDE,
        "gate": "responsibility",
        "pdb_path": str(PDB),
        "rfree_mtz_path": str(RFREE),
        "dmin": DMIN,
        "anomalous": False,
        "bulk_solvent": True,
        "kl_atom_weight": 1e-5,
        "atom_lr": 1e-4,
        "atom_anisou": "drop",
    }
    args.update(integrator or {})
    loss_args = {
        "degree": 5,
        "lambda_min": 1.01,
        "lambda_max": 1.19,
        "init_G": 1528.8,
        "init_B": 14.9,
        "b_min": 1.0,
        "intensity_kl_weight": 0.0,
        "n_bins": 30,
        "beam_center": BEAM,
    }
    loss_args.update(loss or {})
    gamma = {"reparameterization": "mean_fano", "eps": 1e-6, "k_min": 0.01, "in_features": 32}
    return {
        "mode": "polychromatic",
        "integrator": {"name": name, "args": args},
        "optimizer": {"lr": 1e-3, "weight_decay": 0.0},
        "surrogates": {
            "qp": {
                "name": "geometric_basis_profile",
                "args": {
                    "latent_dim": 12,
                    "init_std": 0.5,
                    "prior_scale": 3.0,
                    "output_dim": SIDE * SIDE,
                    "local_shift": True,
                    "steer": True,
                    "beam_center": BEAM,
                    "lambda_min": 1.01,
                    "lambda_max": 1.19,
                    "profile_shape": [1, SIDE, SIDE],
                    "input_dim": 32,
                },
            },
            "qbg": {"name": "gamma", "args": gamma},
            "qi": {"name": "gamma", "args": gamma},
        },
        "loss": {"name": "polychromatic_wilson", "args": loss_args},
        "encoders": [
            {
                "name": "profile_encoder",
                "args": {
                    "data_dim": "2d",
                    "encoder_out": 32,
                    "input_shape": [SIDE, SIDE],
                    "output_activation": "none",
                },
            },
            {"name": "intensity_encoder", "args": {"data_dim": "2d", "encoder_out": 32}},
        ],
        "data_loader": {"name": "polychromatic_data", "args": {"data_dir": str(tmp_path)}},
    }


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    return construct_integrator(_cfg(tmp_path_factory.mktemp("svr")))


@pytest.fixture
def fresh(tmp_path):
    """A model of its own, for tests that change parameters or gradients."""
    return construct_integrator(_cfg(tmp_path))


def _batch(model, b=24, seed=0, rows=None):
    """Observations of reflections in the model's list, under a random rotation."""
    g = torch.Generator().manual_seed(seed)
    hasu = np.asarray(model.atoms.sfcalc.Hasu_array, dtype=np.int64)
    if rows is None:
        rows = torch.randint(0, len(hasu), (b,), generator=g)
    ops = list(model.atoms.sfcalc.space_group.operations())
    hkl = []
    for r in rows.tolist():
        h = ops[r % len(ops)].apply_to_hkl(hasu[r].tolist())
        hkl.append(h if r % 2 else [-x for x in h])
    hkl = torch.tensor(hkl)
    b = len(rows)
    yy, xx = torch.meshgrid(torch.arange(SIDE), torch.arange(SIDE), indexing="ij")
    spot = torch.exp(-((yy - 12) ** 2 + (xx - 12) ** 2) / 4.0).reshape(-1)
    counts = torch.poisson(3.0 + 80.0 * spot[None, :].expand(b, -1), generator=g)
    shoebox = (counts - counts.mean()) / counts.std()
    metadata = {
        "H": hkl[:, 0].float(),
        "K": hkl[:, 1].float(),
        "L": hkl[:, 2].float(),
        "d": model.atoms.d_hasu[rows],
        "wavelength": torch.rand(b, generator=g) * 0.16 + 1.02,
        "group_label": torch.randint(0, 30, (b,), generator=g).float(),
        "xyzcal.px.0": torch.rand(b, generator=g) * 4000,
        "xyzcal.px.1": torch.rand(b, generator=g) * 4000,
        "xyzcal.px.2": torch.zeros(b),
    }
    return counts, shoebox, torch.ones(b, SIDE * SIDE), metadata


def test_it_builds_through_the_factory(model):
    from integrator.model.integrators.svae_refinement_integrator import (
        SVAERefinementIntegrator,
    )

    assert isinstance(model, SVAERefinementIntegrator)
    # the pinned flags mark about a tenth of the list free
    frac = float(model.free_row.float().mean())
    assert 0.05 < frac < 0.15


def test_the_lookup_folds_symmetry_and_friedel(model):
    _, _, _, metadata = _batch(model)
    rows = model._rows(metadata, torch.device("cpu"))
    hkl = torch.stack([metadata[k] for k in "HKL"], 1).long()
    neg = model.atoms.lookup(-hkl[:, 0], -hkl[:, 1], -hkl[:, 2])
    assert torch.equal(rows, neg)
    assert torch.allclose(model.atoms.d_hasu[rows], metadata["d"])


def test_sigma_a_zero_is_the_wilson_prior(fresh):
    """At sigma_A = 0 the prior is the loss's own Wilson Gamma(1, 1/m_W)."""
    m = fresh
    with torch.no_grad():
        m.sigma_a_coef.zero_()
        m.sigma_a_coef[0] = -30.0
    _, _, _, metadata = _batch(m)
    k, rate = m._intensity_prior(metadata, torch.device("cpu"))
    c_w, r_w = m.loss.intensity_prior_params(metadata, torch.device("cpu"))
    assert torch.allclose(k, c_w, atol=1e-4)
    assert torch.allclose(rate, r_w, rtol=1e-4)


def test_free_reflections_keep_the_wilson_prior(model):
    free = model.free_row.nonzero().squeeze(-1)[:8]
    _, _, _, metadata = _batch(model, rows=free)
    k, rate = model._intensity_prior(metadata, torch.device("cpu"))
    c_w, r_w = model.loss.intensity_prior_params(metadata, torch.device("cpu"))
    assert torch.allclose(k, c_w, atol=1e-4)
    assert torch.allclose(rate, r_w, rtol=1e-4)


def test_working_prior_follows_the_atoms(model):
    """Strong |E_c| raises the prior mean; the mean is m_W * E[J]."""
    work = (~model.free_row).nonzero().squeeze(-1)[:200]
    _, _, _, metadata = _batch(model, rows=work)
    k, rate = model._intensity_prior(metadata, torch.device("cpu"))
    c_w, r_w = model.loss.intensity_prior_params(metadata, torch.device("cpu"))
    with torch.no_grad():
        e2 = model.atoms.e_sq()[work]
    ratio = (k / rate) / (c_w / r_w)
    assert np.corrcoef(ratio.detach().numpy(), e2.numpy())[0, 1] > 0.99


def test_free_reflections_send_no_gradient_to_the_atoms(fresh):
    m = fresh
    free = m.free_row.nonzero().squeeze(-1)[:16]
    _, _, _, metadata = _batch(m, rows=free)
    m.zero_grad()
    k, rate = m._intensity_prior(metadata, torch.device("cpu"))
    q = Gamma(torch.full_like(k, 2.0), rate * 0.5)
    kl_divergence(q, Gamma(k, rate)).sum().backward()
    g = m.atoms.atom_pos_mu.grad
    assert g is None or torch.all(g == 0)


def test_every_trainable_parameter_receives_gradient(fresh):
    """Checked after one optimizer step.

    The geometric profile zero-initializes the last layer of its shift and
    extent MLPs, so their first layers see no gradient at step 0 by design and
    do from step 1 on.
    """
    m = fresh
    m.train()
    opt = m._build_optimizer()
    for step in range(2):
        opt.zero_grad()
        out = m._step(_batch(m, b=48, seed=step), "train")
        out["loss"].backward()
        if step == 0:
            opt.step()
    dead = [
        n
        for n, p in m.named_parameters()
        if p.requires_grad and (p.grad is None or not torch.any(p.grad != 0))
    ]
    assert dead == []
    assert "qbg" not in m.surrogates and "qi" not in m.surrogates


def test_the_optimizer_puts_the_atoms_at_atom_lr(model):
    groups = model._build_optimizer().param_groups
    atoms = [g for g in groups if any(p is model.atoms.atom_pos_mu for p in g["params"])]
    assert len(atoms) == 1 and atoms[0]["lr"] == pytest.approx(1e-4)
    n = sum(len(g["params"]) for g in groups)
    assert n == sum(1 for p in model.parameters() if p.requires_grad)


@pytest.mark.parametrize(
    "integrator,loss,match",
    [
        ({"anomalous": True}, None, "anomalous"),
        (None, {"intensity_kl_weight": 1.0}, "intensity_kl_weight"),
    ],
)
def test_misconfigurations_raise(tmp_path, integrator, loss, match):
    with pytest.raises(ValueError, match=match):
        construct_integrator(_cfg(tmp_path, integrator=integrator, loss=loss))


def test_the_deconvolved_export_does_not_depend_on_the_prior(fresh):
    """Dividing out the sigma_A prior leaves the likelihood: the same whatever sigma_A is."""
    m = fresh
    m.eval()
    m.predict_keys = list(m.predict_keys) + ["i_deconv", "var_deconv", "deconv_floored", "qi_mean"]
    batch = _batch(m, b=32)
    outs = []
    for c0 in (2.0, -2.0):  # sigma_A about 0.88 and 0.12
        with torch.no_grad():
            m.sigma_a_coef.zero_()
            m.sigma_a_coef[0] = c0
            outs.append(m.predict_step(batch, 0))
    a, b = outs
    # the posterior moved with the prior ...
    assert not torch.allclose(a["qi_mean"], b["qi_mean"])
    # ... and the export did not
    ok = (a["deconv_floored"] == 0) & (b["deconv_floored"] == 0)
    assert ok.float().mean() > 0.9
    assert torch.allclose(a["i_deconv"][ok], b["i_deconv"][ok], rtol=1e-4)
    assert torch.allclose(a["var_deconv"][ok], b["var_deconv"][ok], rtol=1e-4)


@pytest.mark.parametrize("anisou,moves", [("drop", True), ("keep", False)])
def test_the_b_posterior_reaches_f_calc_only_without_anisou(tmp_path, anisou, moves):
    """shaken_7lvc_noh.pdb has ANISOU for every atom; with them kept, B is inert."""
    m = construct_integrator(_cfg(tmp_path, integrator={"atom_anisou": anisou}))
    assert m.atoms.n_anisou == m.atoms.atom_pos_mu.shape[0]
    with torch.no_grad():
        f0 = m.atoms.f_sq().clone()
        m.atoms.atom_raw_sigma.add_(0.2)
        f1 = m.atoms.f_sq()
    rel = float(((f1 - f0).abs() / f0.clamp_min(1e-6)).median())
    assert (rel > 1e-2) == moves


def test_an_observation_beyond_dmin_raises(model):
    _, _, _, metadata = _batch(model)
    metadata["H"][0] = 30.0  # d about 1.1 A, outside the 3 A list
    with pytest.raises(ValueError, match="set dmin"):
        model._rows(metadata, torch.device("cpu"))
