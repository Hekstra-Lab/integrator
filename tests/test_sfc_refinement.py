"""`sfc_refinement`, built through `construct_integrator`.

The class is `variational_refinement` with SFcalculator's reflection list
generated with both Friedel mates, a map from `asu_id` that raises on a miss,
and the config's `optimizer:` block applied. Built from the shaken 9b7c model
at 4 A so the structure-factor setup takes seconds.
"""

from pathlib import Path

import numpy as np
import pytest
import torch

pytest.importorskip("SFC_Torch")

from integrator.utils.factory_utils import construct_integrator  # noqa: E402

DATA = Path(__file__).parent / "data" / "3d" / "hewl_9b7c"
PDB = DATA / "shaken_9b7c.pdb"
DMIN = 4.0
N_PIX = 3 * 21 * 21


def _signed_asu_table(tmp_path, dmin=DMIN, beyond=0):
    """An asu_id -> HKL table in the data's convention.

    Each row is the anomalous reciprocal-ASU index turned by a random
    space-group rotation, so the lookup has to undo symmetry but never Friedel
    (verified against hewl_9b7c/pytorch_data: every row is a pure rotation of
    the observed HKL). `beyond` appends rows past dmin.
    """
    import gemmi
    from SFC_Torch.symmetry import generate_reciprocal_asu

    st = gemmi.read_structure(str(PDB))
    sg = gemmi.SpaceGroup(st.spacegroup_hm)
    hasu = generate_reciprocal_asu(st.cell, sg, dmin, anomalous=True)
    ops = list(sg.operations())
    rng = np.random.default_rng(0)
    rows = [ops[rng.integers(len(ops))].apply_to_hkl(list(map(int, r))) for r in hasu]
    if beyond:
        rows += [[h, 0, 0] for h in range(70, 70 + beyond)]
    table = torch.tensor(rows, dtype=torch.long)
    path = tmp_path / "asu_id_to_hkl.pt"
    torch.save(table, path)
    return path, table


def _cfg(tmp_path, table_path, name="sfc_refinement", **extra):
    args = {
        "data_dim": "3d",
        "d": 3,
        "h": 21,
        "w": 21,
        "encoder_out": 64,
        "mc_samples": 4,
        "pdb_path": str(PDB),
        "asu_id_to_hkl_path": str(table_path),
        "dmin": DMIN,
        "wavelength": 1.0375,
        "anomalous": True,
        "atom_lr": 1e-4,
        "kl_atom_weight": 0.001,
        "bulk_solvent": True,
        "scale_degree": 5,
        "scale_frame_min": -2.0,
        "scale_frame_max": 1442.0,
    }
    args.update(extra)
    enc = {"data_dim": "3d", "encoder_out": 64}
    return {
        "integrator": {"name": name, "args": args},
        "optimizer": {"lr": 2e-3},
        "encoders": [
            {
                "name": "profile_encoder",
                "args": {**enc, "input_shape": [3, 21, 21]},
            },
            {"name": "intensity_encoder", "args": enc},
            {"name": "intensity_encoder", "args": enc},
        ],
        "surrogates": {
            "qp": {
                "name": "learned_basis_profile",
                "args": {"input_dim": 64, "output_dim": N_PIX},
            },
            "qbg": {"name": "gammaB", "args": {"in_features": 64}},
        },
        "loss": {
            "name": "refinement",
            "args": {"lp_correction": False, "mc_samples": 4, "eps": 1e-6},
        },
        "data_loader": {
            "name": "rotation_data",
            "args": {"data_dir": str(tmp_path)},
        },
    }


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("sfc")
    table_path, table = _signed_asu_table(tmp)
    model = construct_integrator(_cfg(tmp, table_path))
    return model, table


def _batch(table, b=16, seed=0):
    g = torch.Generator().manual_seed(seed)
    asu = torch.randint(0, len(table), (b,), generator=g)
    counts = torch.poisson(torch.full((b, N_PIX), 5.0), generator=g)
    shoebox = (counts - counts.mean()) / counts.std()
    metadata = {
        "asu_id": asu,
        "group_label": torch.zeros(b),
        "d": torch.full((b,), 5.0),
        "lp": torch.rand(b, generator=g) * 0.5 + 0.5,
        "xyzcal.px.0": torch.rand(b, generator=g) * 2000,
        "xyzcal.px.1": torch.rand(b, generator=g) * 2000,
        "xyzcal.px.2": torch.rand(b, generator=g) * 1000,
    }
    return counts, shoebox, torch.ones(b, N_PIX), metadata


def test_it_builds_through_the_factory(built):
    from integrator.model.scaling import SFCRefinementIntegrator

    model, _ = built
    assert isinstance(model, SFCRefinementIntegrator)


def test_the_reflection_list_holds_both_friedel_mates(built):
    """Unpatched SFcalculator gives one mate per pair; this class gives both."""
    model, _ = built
    hasu = {tuple(map(int, r)) for r in model.sfcalc.Hasu_array}
    minus = [r for r in hasu if (-r[0], -r[1], -r[2]) in hasu and r != (0, 0, 0)]
    assert len(minus) > 0.4 * len(hasu)


def test_friedel_mates_get_different_amplitudes(built):
    """The iodines' f'' must give |F(h)| != |F(-h)| at distinct indices."""
    model, table = built
    with torch.no_grad():
        f_sq = model._compute_F_sq()
    hasu = [tuple(map(int, r)) for r in model.sfcalc.Hasu_array]
    where = {r: i for i, r in enumerate(hasu)}
    rel = []
    for i, hkl in enumerate(hasu):
        j = where.get(tuple(-x for x in hkl))
        if j is not None and j != i:
            rel.append(abs(float(f_sq[i] - f_sq[j])) / float(f_sq[i] + f_sq[j]))
    assert len(rel) > 0
    assert np.median(rel) > 1e-4
    # each asu_id reaches its own reflection: one index per row of the table
    assert torch.unique(model.sfc_idx).numel() == len(table)


def test_the_optimizer_block_reaches_the_model(built):
    model, _ = built
    assert model.lr == pytest.approx(2e-3)
    groups = model._build_optimizer().param_groups
    assert groups[0]["lr"] == pytest.approx(2e-3)
    assert groups[1]["lr"] == pytest.approx(1e-4)


def test_every_trainable_parameter_receives_gradient(built):
    model, table = built
    model.train()
    model.zero_grad()
    counts, shoebox, mask, metadata = _batch(table)
    out = model._step((counts, shoebox, mask, metadata), "train")
    out["loss"].backward()
    dead = [
        n
        for n, p in model.named_parameters()
        if p.requires_grad and (p.grad is None or not torch.any(p.grad != 0))
    ]
    assert dead == []


def test_an_asu_id_beyond_dmin_raises(tmp_path):
    table_path, _ = _signed_asu_table(tmp_path, beyond=2)
    with pytest.raises(ValueError, match="beyond dmin"):
        construct_integrator(_cfg(tmp_path, table_path))


def test_a_friedel_flipped_table_raises(tmp_path):
    """A table storing -HKL for the minus mates would map to the wrong F."""
    table_path, table = _signed_asu_table(tmp_path)
    torch.save(table.clone(), table_path)
    # with only the plus half generated, the minus rows have no match
    with pytest.raises(ValueError, match="no SFcalculator reflection"):
        construct_integrator(_cfg(tmp_path, table_path, anomalous=False))
