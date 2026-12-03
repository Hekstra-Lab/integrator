"""`AtomicStructureFactors(solvent_units=...)`: k_sol has a fixed unit only under `e_per_A3`."""

import numpy as np
import pytest

from integrator.model.scaling.atomic_structure_factors import AtomicStructureFactors

PDB = "reference_data/shaken_7lvc_noh.pdb"


def _mask_at_low_res(dmin, units):
    m = AtomicStructureFactors(PDB, dmin=dmin, anisou="drop", solvent_units=units)
    h = np.asarray(m.sfcalc.Hasu_array)
    d = m.d_hasu.numpy()
    fm = m.F_mask.abs().numpy()
    return {tuple(r): v for r, v, dd in zip(h.tolist(), fm, d) if dd > 6}


def _median_ratio(units):
    a, b = _mask_at_low_res(2.0, units), _mask_at_low_res(3.0, units)
    common = [k for k in a if k in b and b[k] > 0]
    return float(np.median([a[k] / b[k] for k in common]))


def test_e_per_a3_mask_does_not_depend_on_dmin():
    assert _median_ratio("e_per_A3") == pytest.approx(1.0, abs=0.05)


def test_grid_mask_scales_with_the_grid():
    # the default, kept so existing runs rebuild the same: |F_mask| follows N_grid
    assert _median_ratio("grid") > 2.0


def test_unknown_units_raise():
    with pytest.raises(ValueError):
        AtomicStructureFactors(PDB, dmin=3.0, anisou="drop", solvent_units="bogus")


def test_sigmoid_falloff_at_n_1_is_debye_waller():
    import math

    import torch

    dw = AtomicStructureFactors(PDB, dmin=3.0, anisou="drop", solvent_units="e_per_A3", B_sol_init=60.0)
    # n = 1: exp(-ln2 s^2 / s_half^2) = exp(-B s^2) with s_half^2 = ln2 / B, s_half = 1 / (2 d_half)
    d_half = math.sqrt(60.0 / (4.0 * math.log(2.0)))
    sg = AtomicStructureFactors(PDB, dmin=3.0, anisou="drop", solvent_units="e_per_A3",
                                solvent_falloff="sigmoid", solvent_d_half_init=d_half, solvent_n_init=1.0)
    with torch.no_grad():
        assert torch.allclose(dw.solvent_scale(), sg.solvent_scale(), rtol=1e-4)
