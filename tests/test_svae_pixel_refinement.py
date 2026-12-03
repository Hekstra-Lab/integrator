"""`svae_pixel_refinement`, built through `construct_integrator`, both `atom_intensity` links.

Pins: it builds; the atoms are outside the network's Adam; working reflections take
the atoms' prior and free ones keep the Wilson prior; in `direct` the working
posterior is k|F_c|^2 to 1/sqrt(K) with zero KL; a training step sends gradient to the
atoms only through the accumulator, and an atom step moves them.
"""

import math
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_atom_refinement import CHEM_DATA_CANDIDATES  # noqa: E402
from test_svae_difference_merging import _batch, _cfg  # noqa: E402

from integrator.utils.factory_utils import construct_integrator  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PDB = str(ROOT / "reference_data/shaken_7lvc_noh.pdb")
RFREE = str(ROOT / "reference_data/sim_7lvc_rfree.mtz")


def _chem():
    return next(p for p in CHEM_DATA_CANDIDATES if p and Path(p, "geostd").is_dir())


def _pix_cfg(tmp_path, link="latent", **extra):
    args = dict(pdb_path=PDB, dmin=3.0, chem_data=_chem(), rfree_mtz_path=RFREE, atom_anisou="drop",
                bulk_solvent=True, solvent_units="e_per_A3", k_sol_init=0.40, B_sol_init=120.0,
                atom_intensity=link, refine_occupancy=True, atom_accumulate_batches=1)
    args.update(extra)
    return _cfg(tmp_path, name="svae_pixel_refinement", **args)


def _batch_with_hkl(atoms, free_row=None):
    """The merging test batch, with real Miller indices from the atoms' list attached
    (half of them free reflections when `free_row` is given)."""
    counts, shoebox, mask, metadata = _batch()
    allh = torch.as_tensor(atoms.asf.sfcalc.Hasu_array, dtype=torch.long)
    if free_row is not None:
        idx = torch.cat([torch.nonzero(free_row).flatten()[:20], torch.nonzero(~free_row).flatten()[:20]])
        idx = idx[torch.randperm(len(idx), generator=torch.Generator().manual_seed(0))]
        hasu = allh[idx]
    else:
        hasu = allh[:40]
    pooled = metadata["nonanom_id"]
    hkl = hasu[pooled]
    metadata["H"], metadata["K"], metadata["L"] = hkl[:, 0], hkl[:, 1], hkl[:, 2]
    return counts, shoebox, mask, metadata


@pytest.mark.parametrize("link", ["latent", "direct"])
def test_builds_and_keeps_atoms_out_of_adam(tmp_path, link):
    from integrator.model.scaling.svae_pixel_refinement import SVAEPixelRefinementIntegrator

    m = construct_integrator(_pix_cfg(tmp_path, link))
    assert isinstance(m, SVAEPixelRefinementIntegrator)
    atom = {id(p) for p in m.model_atoms.parameters()}
    in_opt = {id(p) for g in m._build_optimizer().param_groups for p in g["params"]}
    assert not (atom & in_opt)


@pytest.mark.parametrize("link", ["latent", "direct"])
def test_working_rows_take_the_atoms_prior(tmp_path, link):
    m = construct_integrator(_pix_cfg(tmp_path, link))
    counts, shoebox, mask, metadata = _batch_with_hkl(m.model_atoms)
    out = m(counts, shoebox, mask, metadata)
    working, k0, r0 = m._prior_working
    assert working.any()
    qi = out["qi_h"]
    if link == "direct":
        fsq = m.model_atoms.f_sq().detach()[m._prior_rows]
        mu = m.log_k.exp()[m.row_shell[m._prior_rows]] * fsq
        assert torch.allclose(qi.mean[working], mu[working], rtol=1e-4)
        kl = m._wilson_kl_per_hkl(qi, out["tau_h"])
        assert torch.all(kl[working] == 0)
    else:
        # posterior = prior + data: concentration exceeds the prior's by the signal counts
        assert torch.all(qi.concentration[working] >= k0[working] - 1e-4)


@pytest.mark.parametrize("link", ["latent", "direct"])
def test_a_training_step_moves_the_atoms_through_the_accumulator(tmp_path, link):
    m = construct_integrator(_pix_cfg(tmp_path, link))
    m.train()
    batch = _batch_with_hkl(m.model_atoms, m.row_free)

    class _T:
        num_training_batches = 1
        log_dir = None

    object.__setattr__(m, "_pix_trainer", _T())
    cls = m.__class__
    saved = cls.__dict__.get("trainer")
    cls.trainer = property(lambda self: getattr(self, "_pix_trainer"))
    try:
        x0 = m.model_atoms.x.detach().clone()
        m.on_train_batch_start(batch, 0)
        out = m.training_step(batch, 0)
        (out["loss"] if isinstance(out, dict) else out).backward()
        assert m.model_atoms.x.grad is not None and m.model_atoms.x.grad.abs().sum() > 0
        if link == "latent":
            assert m.log_d2.grad is not None and m.log_d2.grad.abs().sum() > 0
        m.on_after_backward()
        assert not torch.equal(m.model_atoms.x.detach(), x0)
        assert m.model_atoms.x.grad is None
    finally:
        if saved is None:
            del cls.trainer
        else:
            cls.trainer = saved


def test_an_atom_step_keeps_the_mean_b(tmp_path):
    m = construct_integrator(_pix_cfg(tmp_path, "latent"))
    b0 = float(m.model_atoms.b_iso.mean())
    for p in m.model_atoms.refinable()["b"]:
        p._acc = torch.randn_like(p) * 100.0
    m._acc_batches = 1
    m._atom_step(1)
    assert float(m.model_atoms.b_iso.mean()) == pytest.approx(b0, abs=1e-3)


def test_atoms_only_from_loads_and_freezes_the_network(tmp_path):
    parent = construct_integrator(_cfg(tmp_path, name="svae_merging"))
    with torch.no_grad():
        for p in parent.parameters():
            p.add_(0.01)
    ckpt = tmp_path / "parent.ckpt"
    torch.save({"state_dict": parent.state_dict()}, ckpt)
    m = construct_integrator(_pix_cfg(tmp_path, "latent", atoms_only_from=str(ckpt)))
    sd_p = parent.state_dict()
    for k, v in m.state_dict().items():
        if k in sd_p and sd_p[k].shape == v.shape and not k.startswith(("model_atoms.", "restraints.")):
            assert torch.equal(v, sd_p[k]), k
    trainable = {n for n, p in m.named_parameters() if p.requires_grad and not n.startswith("model_atoms.")}
    assert trainable == {"log_d2", "log_sigma"}
    in_opt = [p for g in m._build_optimizer().param_groups for p in g["params"]]
    assert {id(p) for p in in_opt} == {id(m.log_d2), id(m.log_sigma)}


def test_no_atom_step_before_atom_start_epoch(tmp_path):
    m = construct_integrator(_pix_cfg(tmp_path, "latent", atom_start_epoch=5))
    x0 = m.model_atoms.x.detach().clone()
    for p in m.model_atoms.refinable()["xyz"]:
        p._acc = torch.randn_like(p)
    m._acc_batches = 1
    m._discard_atom_gradient()
    assert torch.equal(m.model_atoms.x.detach(), x0)
    assert all(getattr(p, "_acc", None) is None for p in m.model_atoms.refinable()["xyz"])


def test_marginal_quadrature_matches_the_closed_form_without_background(tmp_path):
    """b = 0: int Gamma(I; k, r) prod_p Poisson(c_p | s I p_p) dI is closed form (negative binomial)."""
    m = construct_integrator(_pix_cfg(tmp_path, "marginal"))
    m.train()
    rows = torch.tensor([5, 9])
    fsq = m.model_atoms.f_sq().detach()[rows]
    with torch.no_grad():
        m.log_d2.fill_(math.log(1e-3))
        m.log_sigma.fill_(math.log(2.0))
    mean, var = m._sigma_a_moments(fsq, rows, m.log_d2.exp(), m.log_sigma.exp())
    k, r = (mean**2 / var), (mean / var)
    g = torch.Generator().manual_seed(0)
    n_obs, n_pix = 4, 25
    prof = torch.rand(n_obs, n_pix, generator=g)
    prof = prof / prof.sum(1, keepdim=True)
    s = torch.rand(n_obs, generator=g) + 0.5
    inverse = torch.tensor([0, 0, 1, 1])
    i_true = mean[inverse]
    counts = torch.poisson((s * i_true)[:, None] * prof, generator=g)
    mask = torch.ones(n_obs, n_pix)

    class _Bg:
        mean = torch.full((n_obs,), 1e-12)

    working = torch.tensor([True, True])
    # posterior used only to place the nodes
    C = torch.zeros(2).index_add_(0, inverse, counts.sum(1))
    E = torch.zeros(2).index_add_(0, inverse, s * prof.sum(1))
    nll = m._pixel_marginal_nll(counts, mask, prof, s, _Bg(), inverse, rows, working, fsq,
                                k + C, r + E, k, r)
    log_closed = (k * r.log() - torch.lgamma(k) + torch.lgamma(k + C) - (k + C) * (r + E).log())
    log_closed = log_closed + torch.zeros(2).index_add_(0, inverse, (counts * torch.log(s[:, None] * prof)).sum(1))
    assert float(nll) == pytest.approx(float(-log_closed.sum()), rel=1e-3)


def test_marginal_training_step_moves_the_atoms(tmp_path):
    m = construct_integrator(_pix_cfg(tmp_path, "marginal"))
    m.train()
    batch = _batch_with_hkl(m.model_atoms, m.row_free)

    class _T:
        num_training_batches = 1
        log_dir = None

    object.__setattr__(m, "_pix_trainer", _T())
    cls = m.__class__
    saved = cls.__dict__.get("trainer")
    cls.trainer = property(lambda self: getattr(self, "_pix_trainer"))
    try:
        x0 = m.model_atoms.x.detach().clone()
        m.on_train_batch_start(batch, 0)
        out = m.training_step(batch, 0)
        assert m._marginal_nll is not None and torch.isfinite(m._marginal_nll)
        (out["loss"] if isinstance(out, dict) else out).backward()
        assert m.model_atoms.x.grad is not None and m.model_atoms.x.grad.abs().sum() > 0
        m.on_after_backward()
        assert not torch.equal(m.model_atoms.x.detach(), x0)
    finally:
        if saved is None:
            del cls.trainer
        else:
            cls.trainer = saved


def test_b_takes_no_step_before_atom_b_start_epoch(tmp_path):
    m = construct_integrator(_pix_cfg(tmp_path, "marginal", atom_b_start_epoch=5))
    b0 = m.model_atoms.b_iso.detach().clone()
    x0 = m.model_atoms.x.detach().clone()
    groups = m.model_atoms.refinable()
    for p in groups["b"] + groups["xyz"]:
        p._acc = torch.randn_like(p) * 100.0
    m._acc_batches = 1
    m._atom_step(1)
    assert torch.equal(m.model_atoms.b_iso.detach(), b0)
    assert not torch.equal(m.model_atoms.x.detach(), x0)


def test_without_prior_to_network_the_posterior_is_the_parents(tmp_path):
    torch.manual_seed(0)
    m = construct_integrator(_pix_cfg(tmp_path, "marginal", atom_prior_to_network=False))
    parent = construct_integrator(_cfg(tmp_path, name="svae_merging"))
    parent.load_state_dict(m.state_dict(), strict=False)
    m.eval()
    parent.eval()
    counts, shoebox, mask, metadata = _batch_with_hkl(m.model_atoms, m.row_free)
    with torch.no_grad():
        a = m(counts, shoebox, mask, metadata)["qi_h"]
        b = parent(counts, shoebox, mask, metadata)["qi_h"]
    assert torch.allclose(a.concentration, b.concentration) and torch.allclose(a.rate, b.rate)
