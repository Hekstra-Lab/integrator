"""`scripts/poly/add_harmonic_orders.py`: which orders of a Laue ray fall in band, and the grouping they imply."""

import importlib.util
import pathlib

import numpy as np

spec = importlib.util.spec_from_file_location(
    "add_harmonic_orders", pathlib.Path(__file__).parents[1] / "scripts/poly/add_harmonic_orders.py"
)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def test_orders_in_band_by_hand():
    # (8,0,0) at 1.20 A, d 5: orders m diffract at 9.6/m -> m = 8 (self), 9 (1.067), 10 (0.96); d 40/m >= 1.81 for all
    # (4,0,0) at 1.00 A: 4/m in [0.96, 1.26] only for m = 4 (4/3 = 1.33, 4/5 = 0.8)
    # (2,2,0) at 1.00 A, d 2.0: n = 2, 2/m in band only for m = 2
    # (12,0,0) at 1.00 A, d 2.0: 12/m in band for m = 10, 11, 12; d 24/m >= 1.81 for m <= 13 -> others 10, 11
    hkl = np.array([[8, 0, 0], [4, 0, 0], [2, 2, 0], [12, 0, 0]])
    rows, ms, n = mod.other_orders(hkl, np.array([1.2, 1.0, 1.0, 1.0]), np.array([5.0, 5.0, 2.0, 2.0]), 0.96, 1.26, 1.81)
    assert n.tolist() == [8, 4, 2, 12]
    assert list(zip(rows.tolist(), ms.tolist())) == [(0, 9), (0, 10), (3, 10), (3, 11)]
    rows, ms, _ = mod.other_orders(hkl[3:], np.array([1.0]), np.array([2.0]), 0.96, 1.26, 2.19)
    assert ms.tolist() == [10]  # 24/11 = 2.18 < 2.19 drops m = 11; 24/10 = 2.4 stays


def test_components_link_chains_and_leave_singletons():
    comp = mod.components(np.array([0, 3, 4]), np.array([1, 4, 5]), 7)
    assert comp[0] == comp[1] and comp[3] == comp[4] == comp[5]
    assert len({comp[0], comp[2], comp[3], comp[6]}) == 4 and sorted(set(comp.tolist())) == list(range(4))
