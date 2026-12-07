"""write_refl_from_preds writes the named intensity/variance columns; defaults are qi_mean/qi_var."""

import numpy as np
import polars as pl
import pytest

import integrator.io.pred_io as pred_io


@pytest.fixture
def pred_dir(tmp_path):
    rng = np.random.default_rng(0)
    n = 6
    pl.DataFrame({
        "refl_ids": rng.permutation(n),
        "qi_mean": rng.random(n), "qi_var": rng.random(n), "qbg_mean": rng.random(n),
        "i_rb": rng.random(n), "var_rb": rng.random(n),
    }).write_parquet(tmp_path / "pred.parquet")
    return tmp_path


def _capture(monkeypatch):
    got = {}
    monkeypatch.setattr(pred_io, "write_refl_with_predictions", lambda **kw: got.update(kw))
    return got


@pytest.mark.parametrize("keys", [{}, {"intensity_key": "i_rb", "variance_key": "var_rb"}])
def test_columns_written(pred_dir, monkeypatch, keys):
    got = _capture(monkeypatch)
    pred_io.write_refl_from_preds(pred_dir, "src.refl", epoch=3, filetype="parquet", **keys)
    df = pl.read_parquet(pred_dir / "pred.parquet").sort("refl_ids")
    ik, vk = keys.get("intensity_key", "qi_mean"), keys.get("variance_key", "qi_var")
    np.testing.assert_array_equal(got["refl_ids"], df["refl_ids"].to_numpy())
    np.testing.assert_array_equal(got["i_value"], df[ik].to_numpy())
    np.testing.assert_array_equal(got["i_variance"], df[vk].to_numpy())
    assert got["out_file"] == pred_dir / "preds_epoch_0003.refl"


def test_missing_rb_column_raises(pred_dir, monkeypatch):
    _capture(monkeypatch)
    pl.read_parquet(pred_dir / "pred.parquet").drop("i_rb").write_parquet(pred_dir / "pred.parquet")
    with pytest.raises(KeyError, match="i_rb"):
        pred_io.write_refl_from_preds(pred_dir, "src.refl", epoch=3, filetype="parquet",
                                      intensity_key="i_rb", variance_key="var_rb")
