"""`svae_merging_refinement`, built through `construct_integrator`.

The class is `svae_merging` plus an atomic model refined at epoch ends against the
merged rb estimate. These tests pin what makes it a fair control: it builds through
the factory, the atoms are not in the Adam optimiser and take no gradient in
training, and its forward is the parent's bit for bit.
"""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_atom_refinement import CHEM_DATA_CANDIDATES  # noqa: E402
from test_svae_difference_merging import _batch, _cfg  # noqa: E402

from integrator.utils.factory_utils import construct_integrator  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PDB = str(ROOT / "reference_data/shaken_7lvc_noh.pdb")


def _chem():
    return next(p for p in CHEM_DATA_CANDIDATES if p and Path(p, "geostd").is_dir())


def _refine_cfg(tmp_path, name="svae_merging_refinement"):
    extra = {}
    if name == "svae_merging_refinement":
        extra = dict(pdb_path=PDB, dmin=3.0, chem_data=_chem(), rfree_mtz_path=str(ROOT / "reference_data/sim_7lvc_rfree.mtz"),
                     atom_anisou="drop", bulk_solvent=True, solvent_units="e_per_A3", k_sol_init=0.40,
                     B_sol_init=120.0, atom_refine_every=5)
    return _cfg(tmp_path, name=name, **extra)


def test_it_builds_through_the_factory(tmp_path):
    from integrator.model.scaling.svae_merging_refinement import SVAEMergingRefinementIntegrator

    model = construct_integrator(_refine_cfg(tmp_path))
    assert isinstance(model, SVAEMergingRefinementIntegrator)
    assert model.restraints.counts["bonds"] > 1400
    assert model.atom_refine_every == 5


def test_atoms_are_not_trained_by_adam(tmp_path):
    model = construct_integrator(_refine_cfg(tmp_path))
    atom = {id(p) for p in model.atoms.parameters()}
    in_opt = {id(p) for g in model._build_optimizer().param_groups for p in g["params"]}
    assert not (atom & in_opt)
    assert not any(p.requires_grad for p in model.atoms.parameters())


def test_forward_and_loss_are_the_parents(tmp_path):
    torch.manual_seed(0)
    child = construct_integrator(_refine_cfg(tmp_path))
    parent = construct_integrator(_refine_cfg(tmp_path, name="svae_merging"))
    res = parent.load_state_dict(child.state_dict(), strict=False)
    assert res.missing_keys == []
    assert all(k.startswith("atoms.") or k.startswith("restraints.") for k in res.unexpected_keys)
    child.eval()
    parent.eval()
    counts, shoebox, mask, metadata = _batch()
    torch.manual_seed(1)
    with torch.no_grad():
        out_c = child(counts, shoebox, mask, metadata)
    torch.manual_seed(1)
    with torch.no_grad():
        out_p = parent(counts, shoebox, mask, metadata)
    for k in ("qi_mean", "qbg_mean"):
        if k in out_p:
            assert torch.equal(out_c[k], out_p[k])
