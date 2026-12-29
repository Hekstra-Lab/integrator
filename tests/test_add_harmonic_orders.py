"""`scripts/poly/add_harmonic_orders.py`: which orders of a Laue ray fall in band, and the grouping they imply."""

import importlib.util
import pathlib

import numpy as np
import pytest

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


def _run_main(monkeypatch, data_dir, *args):
    import sys

    monkeypatch.setattr(sys, "argv", ["add_harmonic_orders.py", str(data_dir), "P 21 21 21", *args])
    mod.main()


def test_canonical_asu_key_reads_the_simulation_convention(tmp_path, monkeypatch):
    import gemmi
    import pytest
    import torch

    from integrator.utils.asu import canonical_hkl

    # P 21 21 21 cell; (2,4,6) at 1.8 A has order 3 at 1.2 A, which is the row (3,6,9); (1,0,2) is centric and
    # observed as both (+) and (-), one id under canonical_hkl(anomalous=True) and two under the isym key
    sg = gemmi.SpaceGroup("P 21 21 21")
    cell = gemmi.UnitCell(34.3, 45.6, 99.0, 90, 90, 90)
    hkl = np.array([[2, 4, 6], [3, 6, 9], [1, 0, 2], [-1, 0, -2], [1, 2, 3]])
    canon = canonical_hkl(hkl, sg, anomalous=True)
    _, asu = np.unique(canon, axis=0, return_inverse=True)
    _, nonanom = np.unique(canonical_hkl(hkl, sg, anomalous=False), axis=0, return_inverse=True)
    table = np.unique(canon, axis=0)
    ref = {
        "H": torch.tensor(hkl[:, 0], dtype=torch.float32),
        "K": torch.tensor(hkl[:, 1], dtype=torch.float32),
        "L": torch.tensor(hkl[:, 2], dtype=torch.float32),
        "wavelength": torch.tensor([1.8, 1.2, 1.5, 1.5, 1.5]),
        "d": torch.tensor([cell.calculate_d(list(map(int, h))) for h in hkl], dtype=torch.float32),
        "asu_id": torch.as_tensor(asu.ravel()),
        "nonanom_id": torch.as_tensor(nonanom.ravel()),
    }
    torch.save(ref, tmp_path / "metadata.pt")
    torch.save(torch.as_tensor(table), tmp_path / "asu_id_to_hkl.pt")
    band = ["--ref", "metadata.pt", "--lambda-min", "1.0", "--lambda-max", "1.9", "--dmin", "0.5"]

    with pytest.raises(ValueError, match="asu_id is not a function"):
        _run_main(monkeypatch, tmp_path, *band, "--out", "isym.pt")
    _run_main(monkeypatch, tmp_path, *band, "--out", "canon.pt", "--asu-key", "canonical", "--table-out", "t.pt")
    out = torch.load(tmp_path / "canon.pt", weights_only=False)
    assert int(out["harmonic_asu_id_1"][0]) == int(asu.ravel()[1])
    assert float(out["harmonic_wavelength_1"][0]) == pytest.approx(1.2)
    assert out["harmonic_group_id"][0] == out["harmonic_group_id"][1]
    assert torch.load(tmp_path / "t.pt", weights_only=False).shape[0] == table.shape[0]


def test_systematically_absent_orders_are_dropped(tmp_path, monkeypatch):
    import gemmi
    import torch

    from integrator.utils.asu import canonical_hkl

    # (6,0,0) at 1.4 A in [1.0, 1.9]: orders 5 (1.68), 7 (1.20), 8 (1.05); h00 needs h even in P 21 21 21
    sg = gemmi.SpaceGroup("P 21 21 21")
    cell = gemmi.UnitCell(34.3, 45.6, 99.0, 90, 90, 90)
    hkl = np.array([[6, 0, 0], [1, 2, 3]])
    canon = canonical_hkl(hkl, sg, anomalous=True)
    ref = {
        "H": torch.tensor(hkl[:, 0], dtype=torch.float32),
        "K": torch.tensor(hkl[:, 1], dtype=torch.float32),
        "L": torch.tensor(hkl[:, 2], dtype=torch.float32),
        "wavelength": torch.tensor([1.4, 1.5]),
        "d": torch.tensor([cell.calculate_d(list(map(int, h))) for h in hkl], dtype=torch.float32),
        "asu_id": torch.tensor([0, 1]),
        "nonanom_id": torch.tensor([0, 1]),
    }
    torch.save(ref, tmp_path / "metadata.pt")
    torch.save(torch.as_tensor(canon), tmp_path / "asu_id_to_hkl.pt")
    band = ["--ref", "metadata.pt", "--lambda-min", "1.0", "--lambda-max", "1.9", "--dmin", "0.5", "--asu-key", "canonical"]
    _run_main(monkeypatch, tmp_path, *band, "--out", "a.pt", "--table-out", "ta.pt")
    out = torch.load(tmp_path / "a.pt", weights_only=False)
    assert out["n_harmonics"].tolist() == [2, 1]
    assert float(out["harmonic_wavelength_1"][0]) == pytest.approx(1.05)
    assert torch.load(tmp_path / "ta.pt", weights_only=False)[2].tolist() == [8, 0, 0]
    _run_main(monkeypatch, tmp_path, *band, "--out", "b.pt", "--table-out", "tb.pt", "--keep-absent")
    assert torch.load(tmp_path / "b.pt", weights_only=False)["n_harmonics"].tolist() == [4, 1]
