"""`integrator.model.scaling.atom_refinement`: the MLF likelihood and the monomer-library restraints.

The restraint tests need a phenix `chem_data` (the monomer library). They read it from
`INTEGRATOR_CHEM_DATA`, else the first of the known installs below, and FAIL when none
exists rather than skipping, so a machine without phenix reports it.
"""

import math
import os
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy import stats

from integrator.model.scaling.atom_refinement import GeometryRestraints, build_monomer_library, mlf_nll

CHEM_DATA_CANDIDATES = (
    os.environ.get("INTEGRATOR_CHEM_DATA", ""),
    "/Applications/phenix-2.1-6048/lib/python3.9/site-packages/chem_data",
    "/n/lab_storage/hekstra_lab/garden_2/phenix-2.0-5729/lib/python3.9/site-packages/chem_data",
)
START = "reference_data/shaken_7lvc_noh.pdb"
TRUTH = "reference_data/7lvc.pdb"


def _t(x):
    return torch.as_tensor(np.asarray(x, dtype=np.float64))


def test_mlf_acentric_is_rice_without_measurement_error():
    f = np.linspace(0.1, 30, 50)
    a, v = 12.0, 40.0  # D|F_c| and the complex variance eps*Sigma
    nll = mlf_nll(_t(f), _t(np.zeros_like(f)), _t(np.full_like(f, a)), _t(np.ones_like(f)),
                  _t(np.full_like(f, v)), _t(np.ones_like(f)), torch.zeros(len(f), dtype=torch.bool))
    ref = -stats.rice.logpdf(f, a / math.sqrt(v / 2), scale=math.sqrt(v / 2))
    np.testing.assert_allclose(nll.numpy(), ref, rtol=1e-6, atol=1e-8)


def test_mlf_centric_is_folded_normal_without_measurement_error():
    f = np.linspace(0.1, 30, 50)
    a, v = 9.0, 25.0
    nll = mlf_nll(_t(f), _t(np.zeros_like(f)), _t(np.full_like(f, a)), _t(np.ones_like(f)),
                  _t(np.full_like(f, v)), _t(np.ones_like(f)), torch.ones(len(f), dtype=torch.bool))
    ref = -stats.foldnorm.logpdf(f, a / math.sqrt(v), scale=math.sqrt(v))
    np.testing.assert_allclose(nll.numpy(), ref, rtol=1e-6, atol=1e-8)


def test_mlf_measurement_error_adds_to_the_variance():
    f, a, v, s = _t([10.0]), _t([8.0]), _t([30.0]), _t([2.0])
    one, ac = _t([1.0]), torch.zeros(1, dtype=torch.bool)
    with_err = mlf_nll(f, s, a, one, v, one, ac)
    folded = mlf_nll(f, _t([0.0]), a, one, v + 2.0 * s**2, one, ac)
    assert torch.allclose(with_err, folded)


@pytest.fixture(scope="module")
def restraints(tmp_path_factory):
    chem = next((p for p in CHEM_DATA_CANDIDATES if p and Path(p, "geostd").is_dir()), None)
    if chem is None:
        pytest.fail("no phenix chem_data found; set INTEGRATOR_CHEM_DATA")
    import gemmi

    st = gemmi.read_structure(START)
    names = sorted({r.name for ch in st[0] for r in ch})
    lib = build_monomer_library(chem, names, tmp_path_factory.mktemp("monlib"))
    return GeometryRestraints(START, lib)


def _keyed(path):
    import gemmi

    st = gemmi.read_structure(path)
    return [((c.chain.name, c.residue.seqid.num, c.residue.name, c.atom.name, c.atom.altloc), c.atom.pos.tolist())
            for c in st[0].all() if c.atom.element.name not in ("H", "D")]


def _xyz(path, order=START):
    """Positions of `path` in the atom order of `order` (file order of the start model)."""
    pos = dict(_keyed(path))
    return torch.tensor([pos[k] for k, _ in _keyed(order)])


def test_restraints_are_found(restraints):
    c = restraints.counts
    assert c["bonds"] > 1400 and c["angles"] > 1900 and c["planes"] > 200 and c["chirals"] > 150


def test_true_model_satisfies_the_library_better_than_the_shaken_one(restraints):
    true_z = restraints.rmsz(_xyz(TRUTH))
    shaken_z = restraints.rmsz(_xyz(START))
    assert true_z["bonds"] < 2.0 and true_z["angles"] < 2.5
    assert shaken_z["bonds"] > 3 * true_z["bonds"]


def test_restraint_energy_is_differentiable(restraints):
    x = _xyz(START).clone().requires_grad_(True)
    sum(restraints.energy(x).values()).backward()
    assert torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0


@pytest.fixture(scope="module")
def monlib_dir(tmp_path_factory):
    chem = next((p for p in CHEM_DATA_CANDIDATES if p and Path(p, "geostd").is_dir()), None)
    if chem is None:
        pytest.fail("no phenix chem_data found; set INTEGRATOR_CHEM_DATA")
    import gemmi

    st = gemmi.read_structure(START)
    return build_monomer_library(chem, sorted({r.name for ch in st[0] for r in ch}), tmp_path_factory.mktemp("lib2"))


def test_refinable_model_without_extras_is_the_plain_structure_factor(monlib_dir, tmp_path):
    from integrator.model.scaling.atom_refinement import RefinableModel
    from integrator.model.scaling.atomic_structure_factors import AtomicStructureFactors

    m = RefinableModel(START, monlib_dir, dmin=3.0, work_dir=tmp_path, bulk_solvent=False)
    ref = AtomicStructureFactors(START, dmin=3.0, anisou="drop", bulk_solvent=False)
    with torch.no_grad():
        ref.atom_raw_sigma.copy_(torch.log(torch.expm1((m.b_iso / (8 * math.pi**2)).sqrt() - 1e-6)))
        assert torch.allclose(m.f_sq(), ref.f_sq(), rtol=1e-3)


def test_conformer_occupancies_sum_to_one_and_hydrogens_ride(monlib_dir, tmp_path):
    from integrator.model.scaling.atom_refinement import RefinableModel

    m = RefinableModel(START, monlib_dir, dmin=3.0, riding_hydrogens=True, refine_occupancy=True,
                       work_dir=tmp_path, bulk_solvent=False)
    assert m.n_h > 1300 and m.n_occ_groups >= 16
    occ = m.occupancy()
    g = m.occ_group
    for k in range(m.n_occ_groups):
        a, b = occ[(g == k) & (m.occ_sign > 0)], occ[(g == k) & (m.occ_sign < 0)]
        if len(b):
            assert torch.allclose(a[0] + b[0], torch.tensor(1.0))
    # gradient reaches positions, B and occupancy through the hydrogens' structure factors
    m.f_sq().sum().backward()
    for p in (m.x, m.raw_b, m.occ_logit):
        assert p.grad is not None and p.grad.abs().sum() > 0
    # re-placing on unchanged heavy atoms leaves the offsets unchanged
    before = m.h_offset.clone()
    m.replace_hydrogens()
    assert torch.allclose(before, m.h_offset, atol=1e-4)


@pytest.mark.parametrize("y,sig,fc,centric", [(50.0, 5.0, 7.0, False), (-3.0, 4.0, 2.0, False),
                                              (400.0, 15.0, 20.0, True), (5.0, 20.0, 3.0, False)])
def test_intensity_marginal_matches_numerical_integration(y, sig, fc, centric):
    from scipy import integrate, stats

    from integrator.model.scaling.atom_refinement import intensity_marginal_nll

    d, sigma, eps = 0.9, 6.0, 1.0
    a2, es = d**2 * fc**2, eps * sigma
    mean = a2 + es
    var = es**2 + 2 * a2 * es
    var = 2 * var if centric else var
    k, r = mean**2 / var, mean / var
    f = lambda i: stats.gamma.pdf(i, k, scale=1 / r) * stats.norm.pdf(y, i, sig)  # noqa: E731
    ref = -math.log(integrate.quad(f, 0, mean + 60 * math.sqrt(var) + abs(y) + 60 * sig, limit=500, points=[max(y, 0.0)])[0])
    got = intensity_marginal_nll(_t([y]), _t([sig]), _t([fc]), _t([d]), _t([sigma]), _t([eps]),
                                 torch.tensor([centric]))
    assert float(got) == pytest.approx(ref, abs=2e-3)


@pytest.mark.parametrize("y,sig,fc,centric,eta", [(50.0, 5.0, 7.0, False, 0.2), (400.0, 15.0, 20.0, True, 0.1),
                                                  (-3.0, 4.0, 2.0, False, 0.3)])
def test_intensity_marginal_with_dispersion_matches_numerical_integration(y, sig, fc, centric, eta):
    from scipy import integrate, stats

    from integrator.model.scaling.atom_refinement import intensity_marginal_nll

    d, sigma, eps = 0.9, 6.0, 1.0
    a2, es = d**2 * fc**2, eps * sigma
    mean = a2 + es
    var = es**2 + 2 * a2 * es
    var = 2 * var if centric else var
    k, r = mean**2 / var, mean / var
    f = lambda i: stats.gamma.pdf(i, k, scale=1 / r) * stats.norm.pdf(y, i, math.sqrt(sig**2 + (eta * i) ** 2))  # noqa: E731
    ref = -math.log(integrate.quad(f, 0, mean + 60 * math.sqrt(var) + abs(y) + 60 * sig, limit=500, points=[max(y, 0.0)])[0])
    got = intensity_marginal_nll(_t([y]), _t([sig]), _t([fc]), _t([d]), _t([sigma]), _t([eps]),
                                 torch.tensor([centric]), eta=_t([eta]))
    assert float(got) == pytest.approx(ref, abs=2e-3)
    # eta = 0 is the default
    zero = intensity_marginal_nll(_t([y]), _t([sig]), _t([fc]), _t([d]), _t([sigma]), _t([eps]),
                                  torch.tensor([centric]), eta=_t([0.0]))
    none = intensity_marginal_nll(_t([y]), _t([sig]), _t([fc]), _t([d]), _t([sigma]), _t([eps]), torch.tensor([centric]))
    assert float(zero) == pytest.approx(float(none), abs=1e-9)


def test_fit_sigma_a_recovers_a_dispersion_on_synthetic_intensities():
    """I ~ sigma_A Gamma; y = I (1 + eta z1) + sig z2. The free-set fit recovers eta = 0.25.

    eta = 0.05 is not identifiable at this size (Sigma and eta trade, and the fit from the
    true values runs to eta ~ 0 at a higher likelihood), so that shell is only bounded.
    """
    torch.manual_seed(0)
    from integrator.model.scaling.atom_refinement import MergedAmplitudes, fit_sigma_a

    g = torch.Generator().manual_seed(0)
    n, n_shells, eta_true = 20000, 2, torch.tensor([0.05, 0.25], dtype=torch.float32)
    shell = torch.arange(n) % n_shells
    fc = torch.distributions.Gamma(torch.tensor(2.0), torch.tensor(0.02)).sample((n,)).sqrt()
    d, sigma = 1.0, 20.0
    a2 = d**2 * fc**2
    mean, var = a2 + sigma, sigma**2 + 2 * a2 * sigma
    i_true = torch.distributions.Gamma(mean**2 / var, mean / var).sample()
    sig = torch.full((n,), 5.0, dtype=torch.float32)
    y = i_true * (1 + eta_true[shell] * torch.randn(n, generator=g, dtype=torch.float32)) \
        + sig * torch.randn(n, generator=g, dtype=torch.float32)
    data = MergedAmplitudes(rows=torch.arange(n), f_obs=y, sig_f=sig, free=torch.ones(n, dtype=torch.bool),
                            eps=torch.ones(n, dtype=torch.float32), centric=torch.zeros(n, dtype=torch.bool),
                            shell=shell, n_shells=n_shells, target="intensity", obs_dispersion=True)
    d_s, sig_s = fit_sigma_a(data, fc, data.free)
    assert data.eta is not None
    assert abs(float(data.eta[1]) - 0.25) < 0.04, data.eta
    assert float(data.eta[0]) < 0.1, data.eta
    assert torch.allclose(d_s, torch.full_like(d_s, d), rtol=0.1), d_s
    # off by default: no eta is fitted or stored
    data2 = MergedAmplitudes(rows=torch.arange(n), f_obs=y, sig_f=sig, free=torch.ones(n, dtype=torch.bool),
                             eps=torch.ones(n, dtype=torch.float32), centric=torch.zeros(n, dtype=torch.bool),
                             shell=shell, n_shells=n_shells, target="intensity")
    fit_sigma_a(data2, fc, data2.free)
    assert data2.eta is None


def test_a_failing_lbfgs_step_restores_the_block(monkeypatch):
    """A line search that raises (the plane eigendecomposition on non-finite positions) leaves the block unchanged."""
    from integrator.model.scaling import atom_refinement as ar

    x = torch.nn.Parameter(torch.tensor([1.0, 2.0]))

    def boom(self, closure):
        with torch.no_grad():
            x.add_(float("nan"))
        raise torch.linalg.LinAlgError("ill-conditioned")

    monkeypatch.setattr(torch.optim.LBFGS, "step", boom)
    ar._lbfgs_step([x], [x], None, None, None, None, None, None, ar.RefineConfig(), None, None, 0.0)
    assert torch.equal(x.detach(), torch.tensor([1.0, 2.0]))
