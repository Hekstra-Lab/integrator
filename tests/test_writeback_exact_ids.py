"""Regression tests for the MFX write-back reflection-ID bug (float32 IDs).

BatchPredWriter used to cast int64 refl_ids to float32. float32 is exact
only up to 2**24 = 16,777,216, so larger IDs were rounded to neighbouring
valid IDs and the old write-back placed predictions on the wrong rows
(and left the other rows with CCTBX intensities).

All IDs below are above 16.8 million. Everything is synthetic and written
to pytest's tmp_path only. dials is not needed: the write-back test injects
a minimal fake ``dials.array_family.flex`` / ``dxtbx.flumpy``.
"""

from __future__ import annotations

import importlib
import json
import pickle
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import yaml

REPO = Path(__file__).resolve().parents[1]
WB_DIR = REPO / "workflows/mfx101555026/scripts/writeback"
sys.path.insert(0, str(WB_DIR))

wbm = importlib.import_module("wb_mapping")
export_mod = importlib.import_module("export_preds_for_dials")
check_mod = importlib.import_module("check_writeback_mapping")

TWO24 = 2**24  # 16,777,216
BASE_ID = TWO24 + 1_000  # every refl_id in the synthetic data is > 16.8 M
N_ROWS = 120
CHUNK = 50  # -> 3 chunks: 50, 50, 20
N_FILES = 4


# --------------------------------------------------------------------------
# synthetic dataset
# --------------------------------------------------------------------------


def _make_dataset(tmp_path: Path, extra_source_rows: int = 2):
    """metadata.npy + chunk dir + source .refl/.expt files.

    Each source file holds its predicted rows plus ``extra_source_rows`` rows
    that were never extracted (no prediction) and carry CCTBX values.
    """
    rng = np.random.default_rng(0)
    n = N_ROWS
    refl_ids = BASE_ID + np.arange(n, dtype=np.int64)
    file_of = np.arange(n) % N_FILES
    reflection_id = np.zeros(n, dtype=np.int64)
    for f in range(N_FILES):
        sel = np.flatnonzero(file_of == f)
        # predicted rows are the odd rows; even rows 0, 2, ... stay unpredicted
        reflection_id[sel] = 2 * np.arange(len(sel)) + 1
    H = rng.integers(-30, 30, n).astype(np.float32)
    K = rng.integers(-30, 30, n).astype(np.float32)
    L = rng.integers(-30, 30, n).astype(np.float32)
    d = rng.uniform(2, 20, n).astype(np.float32)
    src_refl = np.array([f"r0269_idx-data_{f:05d}_integrated.refl" for f in file_of], dtype=object)
    src_expt = np.array([s.replace(".refl", ".expt") for s in src_refl], dtype=object)
    md = {
        "refl_ids": refl_ids,
        "reflection_id": reflection_id.astype(np.float32),  # as make_shoeboxes stores it
        "source_refl": src_refl,
        "source_expt": src_expt,
        "H": H, "K": K, "L": L, "d": d,
        "intensity.sum.value": rng.uniform(1, 100, n).astype(np.float32),
    }
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    np.save(data_dir / "metadata.npy", md)

    chunk_dir = data_dir / "chunks"
    chunk_dir.mkdir()
    chunks = []
    for ci, s in enumerate(range(0, n, CHUNK)):
        rows = np.arange(s, min(n, s + CHUNK), dtype=np.int64)
        cd = chunk_dir / f"chunk_{ci:05d}"
        cd.mkdir()
        np.savez(
            cd / "metadata.npz",
            row_id=rows,
            is_train=np.ones(len(rows), bool),
            is_val=np.zeros(len(rows), bool),
            refl_ids=refl_ids[rows],
            reflection_id=md["reflection_id"][rows],
            H=H[rows], K=K[rows], L=L[rows], d=d[rows],
        )
        chunks.append({"dir": cd.name, "n_rows": int(len(rows))})
    (chunk_dir / "manifest.yaml").write_text(
        yaml.safe_dump({"version": 2, "n_valid_rows": n, "chunks": chunks})
    )

    refl_dir = tmp_path / "refl"
    refl_dir.mkdir()
    for f in range(N_FILES):
        name = f"r0269_idx-data_{f:05d}_integrated.refl"
        n_pred = int((file_of == f).sum())
        n_tab = 2 * n_pred + extra_source_rows - 1  # rows 0..2*n_pred-1 (+extra)
        n_tab = max(n_tab, 2 * n_pred)
        cols = {
            "intensity.sum.value": np.full(n_tab, -777.0),  # CCTBX sentinel
            "intensity.sum.variance": np.full(n_tab, -777.0),
            "intensity.prf.value": np.full(n_tab, -777.0),
            "intensity.prf.variance": np.full(n_tab, -777.0),
            "background.mean": np.full(n_tab, -777.0),
            "orig_row": np.arange(n_tab, dtype=np.int64),
        }
        with open(refl_dir / name, "wb") as fh:
            pickle.dump(cols, fh)
        (refl_dir / name.replace(".refl", ".expt")).write_text("{}")
    return {"data_dir": data_dir, "chunk_dir": chunk_dir, "refl_dir": refl_dir, "md": md}


def _model_values(n):
    i = np.arange(n, dtype=np.float64)
    return {"qi_mean": 1000.0 + i, "qi_var": 5.0 + i, "qbg_mean": 0.25 + i / 1000}


def _write_pred_parquet(pred_dir: Path, md, *, id_dtype, rows=None, ranks=(0,), shards=3):
    """Parquet predictions in predict order, like BatchPredWriter (partition)."""
    import polars as pl

    pred_dir.mkdir(parents=True)
    rows = np.arange(N_ROWS) if rows is None else rows
    vals = _model_values(N_ROWS)
    df = pl.DataFrame({
        "refl_ids": md["refl_ids"][rows].astype(id_dtype),
        "qi_mean": vals["qi_mean"][rows].astype(np.float32),
        "qi_var": vals["qi_var"][rows].astype(np.float32),
        "qbg_mean": vals["qbg_mean"][rows].astype(np.float32),
        "H": md["H"][rows], "K": md["K"][rows], "L": md["L"][rows], "d": md["d"][rows],
        "epoch": np.full(len(rows), 24, dtype=np.int32),
    })
    bounds = np.linspace(0, len(rows), shards + 1).astype(int)
    for r in ranks:
        for k in range(shards):
            df[bounds[k]:bounds[k + 1]].write_parquet(
                pred_dir / f"preds_epoch_0024_rank={r}_flush={k:06d}.parquet"
            )


def _export(ds, pred_dir, out):
    return export_mod.main([
        "--ckpt-dir", str(pred_dir), "--chunk-dir", str(ds["chunk_dir"]),
        "--metadata", str(ds["data_dir"] / "metadata.npy"), "--out", str(out),
    ])


# --------------------------------------------------------------------------
# 1. the bug itself
# --------------------------------------------------------------------------


def test_float32_is_inexact_above_2p24():
    ids = np.arange(TWO24 - 2, TWO24 + 8, dtype=np.int64)
    back = ids.astype(np.float32).astype(np.int64)
    assert np.array_equal(back[:3], ids[:3])  # <= 2**24 exact
    assert not np.array_equal(back, ids)
    assert len(np.unique(back)) < len(ids)  # distinct IDs collapse


def test_old_searchsorted_writeback_silently_misplaces():
    """Old logic: float32 IDs -> int64 -> searchsorted on metadata IDs.
    Every rounded ID matches some valid row, so no error was raised."""
    meta_ids = BASE_ID + np.arange(N_ROWS, dtype=np.int64)
    pred_ids = meta_ids.astype(np.float32).astype(np.int64)
    pred_ids = np.clip(pred_ids, meta_ids[0], meta_ids[-1])  # old clamp
    found = np.searchsorted(meta_ids, pred_ids)
    assert np.array_equal(meta_ids[found], pred_ids)  # old check passes
    assert (found != np.arange(N_ROWS)).sum() > 0  # ... yet rows are wrong
    never_written = np.setdiff1d(np.arange(N_ROWS), found)
    assert len(never_written) > 0  # these kept CCTBX intensities


# --------------------------------------------------------------------------
# 2. exact-integer helpers
# --------------------------------------------------------------------------


def test_as_exact_int64_rules():
    big = np.array([TWO24 + 1, TWO24 + 3], dtype=np.int64)
    assert wbm.as_exact_int64(big, "x").tolist() == big.tolist()
    with pytest.raises(wbm.MappingError):
        wbm.as_exact_int64(big.astype(np.float32), "x", allow_float=True)
    with pytest.raises(wbm.MappingError):
        wbm.as_exact_int64(np.array([1.0, 2.0], np.float32), "x")  # float refused by default
    assert wbm.as_exact_int64(np.array([1.0, 2.0], np.float32), "x", allow_float=True).dtype == np.int64
    with pytest.raises(wbm.MappingError):
        wbm.as_exact_int64(np.array([1.5]), "x", allow_float=True)
    with pytest.raises(wbm.MappingError):
        wbm.require_unique(np.array([TWO24 + 1, TWO24 + 1]), "x")


def test_reconcile_pred_ids_recovers_and_rejects():
    exp = BASE_ID + np.arange(N_ROWS, dtype=np.int64)
    ids, st = wbm.reconcile_pred_ids(exp.astype(np.float32), exp)
    assert np.array_equal(ids, exp) and st["n_rows_old_writeback_misplaced"] > 0
    ids, st = wbm.reconcile_pred_ids(exp.copy(), exp)
    assert st["mode"] == "exact_integer"
    with pytest.raises(wbm.MappingError):  # one row missing
        wbm.reconcile_pred_ids(exp[:-1], exp)
    swapped = exp.copy()
    swapped[[0, 1]] = swapped[[1, 0]]
    with pytest.raises(wbm.MappingError):  # order differs
        wbm.reconcile_pred_ids(swapped, exp)
    with pytest.raises(wbm.MappingError):  # float32 checksum detects shift
        wbm.reconcile_pred_ids(np.roll(exp, 1).astype(np.float32), exp)


# --------------------------------------------------------------------------
# 3. BatchPredWriter keeps integer IDs exact
# --------------------------------------------------------------------------


def test_batch_pred_writer_keeps_int64_refl_ids(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("pytorch_lightning")
    import polars as pl

    from integrator.callbacks.prediction_writer import BatchPredWriter

    w = BatchPredWriter(output_dir=tmp_path / "p", epoch=24, partition=False)
    trainer = types.SimpleNamespace(global_rank=0)
    ids = torch.arange(TWO24 - 3, TWO24 + 13, dtype=torch.int64)
    pred = {
        "refl_ids": ids,
        "qi_mean": torch.linspace(0, 1, len(ids), dtype=torch.float64),
        "is_test": torch.zeros(len(ids), dtype=torch.bool),
    }
    w.write_on_batch_end(trainer, None, pred, None, None, 0, 0)
    w.on_predict_epoch_end(trainer, None)
    df = pl.read_parquet(tmp_path / "p" / "pred.parquet")
    assert df["refl_ids"].dtype == pl.Int64
    assert df["refl_ids"].to_list() == ids.tolist()
    assert df["qi_mean"].dtype == pl.Float32  # floats still float32


def test_batch_pred_writer_rejects_inexact_float_ids(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("pytorch_lightning")
    from integrator.callbacks.prediction_writer import BatchPredWriter

    w = BatchPredWriter(output_dir=tmp_path / "p", epoch=0, partition=False)
    pred = {"refl_ids": torch.tensor([TWO24 + 2.0, TWO24 + 4.0], dtype=torch.float32)}
    with pytest.raises(ValueError):
        w.write_on_batch_end(types.SimpleNamespace(global_rank=0), None, pred, None, None, 0, 0)


# --------------------------------------------------------------------------
# 4. export: parquet -> exact NPZ
# --------------------------------------------------------------------------


@pytest.mark.parametrize("id_dtype", [np.float32, np.int64])
def test_export_exact_ids(tmp_path, id_dtype):
    ds = _make_dataset(tmp_path)
    pred_dir = tmp_path / "pred"
    _write_pred_parquet(pred_dir, ds["md"], id_dtype=id_dtype)
    out = tmp_path / "out.npz"
    assert _export(ds, pred_dir, out) == 0
    with np.load(out, allow_pickle=False) as z:
        assert z["refl_ids"].dtype == np.int64 and z["metadata_row"].dtype == np.int64
        assert np.array_equal(z["refl_ids"], ds["md"]["refl_ids"])
        assert z["refl_ids"].min() > TWO24
        assert np.array_equal(z["metadata_row"], np.arange(N_ROWS))
        assert np.allclose(z["qi_mean"], _model_values(N_ROWS)["qi_mean"])
        mode = str(z["id_mode"].item())
    assert mode == ("exact_integer" if id_dtype is np.int64 else "positional_recovered_from_float32")
    rep = json.loads(out.with_suffix(".mapping_report.json").read_text())
    assert rep["n_prediction_rows"] == rep["n_chunk_rows"] == N_ROWS
    # refuses to overwrite
    assert _export(ds, pred_dir, out) == 2


def test_export_rejects_missing_row(tmp_path):
    ds = _make_dataset(tmp_path)
    pred_dir = tmp_path / "pred"
    _write_pred_parquet(pred_dir, ds["md"], id_dtype=np.float32, rows=np.arange(N_ROWS - 1))
    with pytest.raises(wbm.MappingError):
        _export(ds, pred_dir, tmp_path / "o.npz")
    assert not (tmp_path / "o.npz").exists()


def test_export_rejects_reordered_rows(tmp_path):
    ds = _make_dataset(tmp_path)
    pred_dir = tmp_path / "pred"
    rows = np.arange(N_ROWS)
    rows[[10, 90]] = rows[[90, 10]]
    _write_pred_parquet(pred_dir, ds["md"], id_dtype=np.int64, rows=rows)
    with pytest.raises(wbm.MappingError):
        _export(ds, pred_dir, tmp_path / "o.npz")


def test_export_rejects_hkl_mismatch(tmp_path):
    """IDs agree but the predictions belong to other reflections."""
    import polars as pl

    ds = _make_dataset(tmp_path)
    pred_dir = tmp_path / "pred"
    _write_pred_parquet(pred_dir, ds["md"], id_dtype=np.int64, shards=1)
    f = next(pred_dir.glob("*.parquet"))
    df = pl.read_parquet(f).with_columns((pl.col("H") + 1).alias("H"))
    df.write_parquet(f)
    with pytest.raises(wbm.MappingError):
        _export(ds, pred_dir, tmp_path / "o.npz")


def test_export_rejects_multi_rank(tmp_path):
    ds = _make_dataset(tmp_path)
    pred_dir = tmp_path / "pred"
    _write_pred_parquet(pred_dir, ds["md"], id_dtype=np.float32, ranks=(0, 1))
    with pytest.raises(wbm.MappingError):
        _export(ds, pred_dir, tmp_path / "o.npz")


def test_shard_order_is_numeric(tmp_path):
    d = tmp_path / "p"
    d.mkdir()
    for k in (0, 1, 2, 10):
        (d / f"preds_epoch_0024_rank=0_flush={k:06d}.parquet").write_text("")
    with pytest.raises(wbm.MappingError):  # gap 3..9
        export_mod.list_pred_files(d)


# --------------------------------------------------------------------------
# 5. write-back plan + output columns
# --------------------------------------------------------------------------


def test_plan_writeback_exact(tmp_path):
    ds = _make_dataset(tmp_path)
    md = ds["md"]
    plan = wbm.plan_writeback(np.arange(N_ROWS), md["refl_ids"], md["refl_ids"],
                              md["reflection_id"], md["source_refl"], md["source_expt"])
    assert plan["n_files"] == N_FILES
    all_idx = np.concatenate([f[2] for f in plan["files"]])
    assert np.array_equal(np.sort(all_idx), np.arange(N_ROWS))  # each exactly once
    for _, _, idx, rows in plan["files"]:
        assert np.all(np.diff(rows) > 0)
        assert np.array_equal(rows, md["reflection_id"][idx].astype(np.int64))


def test_plan_writeback_rejects_bad_inputs(tmp_path):
    ds = _make_dataset(tmp_path)
    md = ds["md"]
    args = (md["refl_ids"], md["reflection_id"], md["source_refl"], md["source_expt"])
    mrow = np.arange(N_ROWS)
    with pytest.raises(wbm.MappingError):  # float IDs refused
        wbm.plan_writeback(mrow, md["refl_ids"].astype(np.float32), *args)
    with pytest.raises(wbm.MappingError):  # float row index refused
        wbm.plan_writeback(mrow.astype(np.float32), md["refl_ids"], *args)
    dup = mrow.copy()
    dup[5] = dup[6]
    with pytest.raises(wbm.MappingError):  # one row twice
        wbm.plan_writeback(dup, md["refl_ids"], *args)
    with pytest.raises(wbm.MappingError):  # IDs do not belong to the rows
        wbm.plan_writeback(mrow, np.roll(md["refl_ids"], 1), *args)
    same_row = md["reflection_id"].copy()
    same_row[N_FILES] = same_row[0]  # two predictions -> same (file, row)
    with pytest.raises(wbm.MappingError):
        wbm.plan_writeback(mrow, md["refl_ids"], md["refl_ids"], same_row,
                           md["source_refl"], md["source_expt"])


def test_build_output_columns_no_stale_rows():
    rows = np.array([1, 3, 5])
    vals = {"qi_mean": np.array([10.0, 30.0, 50.0])}
    keep, cols, n_drop = wbm.build_output_columns(7, rows, vals)
    assert keep.tolist() == [1, 3, 5] and n_drop == 4
    assert cols["qi_mean"].tolist() == [10.0, 30.0, 50.0]
    with pytest.raises(wbm.MappingError):
        wbm.build_output_columns(7, rows, vals, unpredicted="error")
    with pytest.raises(wbm.MappingError):  # row beyond table
        wbm.build_output_columns(5, rows, vals)
    # row indices above 2**24 stay exact
    big = np.array([TWO24 + 1, TWO24 + 2, TWO24 + 3])
    keep, _, _ = wbm.build_output_columns(TWO24 + 10, big, vals)
    assert keep.tolist() == big.tolist()


# --------------------------------------------------------------------------
# 6. full write-back with a fake dials
# --------------------------------------------------------------------------


class _FakeTable:
    def __init__(self, cols):
        self.cols = cols

    @classmethod
    def from_file(cls, path):
        with open(path, "rb") as fh:
            return cls(pickle.load(fh))

    def __len__(self):
        return len(next(iter(self.cols.values())))

    def __contains__(self, k):
        return k in self.cols

    def __getitem__(self, k):
        return self.cols[k]

    def __setitem__(self, k, v):
        assert len(v) == len(self)
        self.cols[k] = np.asarray(v)

    def select(self, idx):
        idx = np.asarray(idx, dtype=np.int64)
        return _FakeTable({k: v[idx] for k, v in self.cols.items()})

    def as_file(self, path):
        with open(path, "wb") as fh:
            pickle.dump(self.cols, fh)


@pytest.fixture
def fake_dials(monkeypatch):
    flex = types.SimpleNamespace(reflection_table=_FakeTable, size_t=lambda x: np.asarray(x, np.int64))
    af = types.ModuleType("dials.array_family")
    af.flex = flex
    dials = types.ModuleType("dials")
    dials.array_family = af
    flumpy = types.ModuleType("dxtbx.flumpy")
    flumpy.from_numpy = lambda a: np.asarray(a)
    flumpy.to_numpy = lambda a: np.asarray(a)
    dxtbx = types.ModuleType("dxtbx")
    dxtbx.flumpy = flumpy
    for name, mod in {"dials": dials, "dials.array_family": af,
                      "dxtbx": dxtbx, "dxtbx.flumpy": flumpy}.items():
        monkeypatch.setitem(sys.modules, name, mod)
    return importlib.reload(importlib.import_module("run_writeback_dials_only"))


def test_full_writeback_places_every_prediction_once(tmp_path, fake_dials):
    ds = _make_dataset(tmp_path)
    pred_dir = tmp_path / "pred"
    _write_pred_parquet(pred_dir, ds["md"], id_dtype=np.float32)  # legacy writer
    npz = tmp_path / "exact.npz"
    assert _export(ds, pred_dir, npz) == 0
    with np.load(npz) as z:
        sha = str(z["mapping_sha256"].item())

    out = tmp_path / "wb"
    rc = fake_dials.main(["--npz", str(npz), "--metadata", str(ds["data_dir"] / "metadata.npy"),
                          "--refl-dir", str(ds["refl_dir"]), "--out-dir", str(out),
                          "--expected-mapping-sha256", sha])
    assert rc == 0
    md = ds["md"]
    vals = _model_values(N_ROWS)
    n_seen = 0
    for f in sorted(out.glob("*.refl")):
        cols = pickle.loads(f.read_bytes())
        # no CCTBX sentinel anywhere in written columns
        for c in ("intensity.sum.value", "intensity.prf.value", "background.mean"):
            assert not np.any(cols[c] == -777.0)
        # every output row holds the prediction of exactly its own reflection
        sel = np.flatnonzero(md["source_refl"] == f.name)
        by_row = dict(zip(md["reflection_id"][sel].astype(int), sel))
        for orow, val in zip(cols["orig_row"], cols["intensity.sum.value"]):
            assert val == np.float64(np.float32(vals["qi_mean"][by_row[int(orow)]]))
            n_seen += 1
    assert n_seen == N_ROWS
    rep = json.loads(out.with_name(out.name + ".writeback_report.json").read_text())
    assert rep["n_predictions_written_once"] == N_ROWS
    assert rep["n_source_rows_dropped_no_prediction"] > 0
    assert len(list(out.glob("*.expt"))) == N_FILES

    # refuses to overwrite
    assert fake_dials.main(["--npz", str(npz), "--metadata", str(ds["data_dir"] / "metadata.npy"),
                            "--refl-dir", str(ds["refl_dir"]), "--out-dir", str(out)]) == 2


def test_writeback_refuses_old_npz_and_wrong_mapping(tmp_path, fake_dials):
    ds = _make_dataset(tmp_path)
    old = tmp_path / "old.npz"
    vals = _model_values(N_ROWS)
    np.savez(old, refl_ids=ds["md"]["refl_ids"].astype(np.float32).astype(np.int64), **vals)
    common = ["--metadata", str(ds["data_dir"] / "metadata.npy"), "--refl-dir", str(ds["refl_dir"])]
    with pytest.raises(wbm.MappingError):
        fake_dials.main(["--npz", str(old), "--out-dir", str(tmp_path / "a"), *common])

    pred_dir = tmp_path / "pred"
    _write_pred_parquet(pred_dir, ds["md"], id_dtype=np.int64)
    npz = tmp_path / "exact.npz"
    assert _export(ds, pred_dir, npz) == 0
    with pytest.raises(wbm.MappingError):
        fake_dials.main(["--npz", str(npz), "--out-dir", str(tmp_path / "b"),
                         "--expected-mapping-sha256", "0" * 64, *common])
    assert not (tmp_path / "b").exists()


# --------------------------------------------------------------------------
# 7. Test 8 / Test 9 share one validated mapping
# --------------------------------------------------------------------------


def test_compare_same_mapping(tmp_path):
    ds = _make_dataset(tmp_path)
    npzs = []
    for name, dt in (("t8", np.float32), ("t9", np.float32)):
        pd_ = tmp_path / f"pred_{name}"
        _write_pred_parquet(pd_, ds["md"], id_dtype=dt)
        out = tmp_path / f"{name}.npz"
        assert _export(ds, pd_, out) == 0
        npzs.append(out)
    assert check_mod.compare(npzs)["ok"]

    # a run exported against different chunks must fail the comparison
    other = tmp_path / "other"
    other.mkdir()
    ds2 = _make_dataset(other)
    pd2 = other / "pred"
    _write_pred_parquet(pd2, ds2["md"], id_dtype=np.int64)
    out2 = other / "x.npz"
    assert _export(ds2, pd2, out2) == 0
    res = check_mod.compare([npzs[0], out2])
    assert not res["ok"]


def test_audit_old_quantifies_damage(tmp_path):
    ds = _make_dataset(tmp_path)
    old = tmp_path / "old.npz"
    np.savez(old, refl_ids=ds["md"]["refl_ids"].astype(np.float32).astype(np.int64))
    res = check_mod.audit_old(old, ds["chunk_dir"])
    assert res["old_ids_equal_float32_of_true_ids"]
    assert res["n_predictions_misplaced"] > 0
    assert res["n_source_rows_never_written_kept_cctbx"] > 0
