from pathlib import Path
from typing import Literal

import polars as pl
import torch

from .refl_io import unstack_preds, write_refl_with_predictions


# Load integrator predictions from disk and write them back to a DIALS .refl
def get_pred_files(
    ckpt_dir: Path,
    filetype: Literal["pt", "parquet"],
    extra_columns: tuple[str, ...] | list[str] = (),
):
    """Load predictions for MTZ/refl writeback.

    The parquet path selects named columns rather than reading the frame whole, so
    anything not listed is dropped without warning -- `sweep_id` was lost this way
    once already. `extra_columns` is how a caller asks for more, e.g. the
    Rao-Blackwellized `i_rb`/`var_rb`.
    """
    data = None
    if filetype == "pt":
        pred_files = list(ckpt_dir.glob("preds_epoch_*.pt"))
        if not pred_files:
            raise RuntimeError(f"No prediction files found in {ckpt_dir}")
        pred_file = pred_files[0]
        data = torch.load(pred_file, weights_only=False)
        data = unstack_preds(data)
    elif filetype == "parquet":
        # single consolidated file, or sharded files for profile inclusion
        single = ckpt_dir / "pred.parquet"
        pred_files = (
            [single]
            if single.exists()
            else list(ckpt_dir.glob("preds_epoch_*.parquet"))
        )
        if not pred_files:
            raise RuntimeError(f"No prediction files found in {ckpt_dir}")
        lf = pl.scan_parquet(pred_files)
        refl_ids = lf.select("refl_ids").collect().to_numpy().ravel()
        qi_mean = lf.select("qi_mean").collect().to_numpy().ravel()
        qi_var = lf.select("qi_var").collect().to_numpy().ravel()
        qbg_mean = lf.select("qbg_mean").collect().to_numpy().ravel()

        available = set(lf.collect_schema().names())
        missing = [c for c in extra_columns if c not in available]
        if missing:
            raise KeyError(
                f"get_pred_files: requested columns {missing} are not in the "
                f"predictions; add them to predict_keys. Available: {sorted(available)}"
            )
        extra = {
            c: lf.select(c).collect().to_numpy().ravel() for c in extra_columns
        }

        data = {
            "refl_ids": refl_ids,
            "qi_mean": qi_mean,
            "qi_var": qi_var,
            "qbg_mean": qbg_mean,
            **extra,
        }
    else:
        raise ValueError(f"Unsupported filetype: {filetype}")

    return data


def write_refl_from_preds(
    ckpt_dir,
    refl_file,
    epoch: int,
    filetype: Literal["pt", "parquet"],
    expt_file=None,
    intensity_key: str = "qi_mean",
    variance_key: str = "qi_var",
):
    """Write per-epoch predictions back into a copy of the source `.refl`.

    `expt_file` is forwarded to `write_refl_with_predictions`, which rewrites the
    output table's experiment identifiers to match that `.expt`. Defaults to
    `None`, leaving the source table's identifiers untouched.

    `intensity_key`/`variance_key` name the columns written as the intensity
    and its variance; the defaults are the posterior mean and variance, and
    `i_rb`/`var_rb` writes the Rao-Blackwellized profile fit instead.
    """
    extra = tuple(k for k in (intensity_key, variance_key) if k not in ("qi_mean", "qi_var"))
    data = get_pred_files(ckpt_dir=ckpt_dir, filetype=filetype, extra_columns=extra)

    # Exclude coset reflections
    if "is_coset" in data:
        is_coset = data["is_coset"]
        if hasattr(is_coset, "astype"):
            is_coset = is_coset.astype(bool)
        lattice_mask = ~is_coset
        data = {k: v[lattice_mask] for k, v in data.items()}

    fname = ckpt_dir / f"preds_epoch_{epoch:04d}.refl"
    pred_df = pl.DataFrame(data).sort("refl_ids")

    write_refl_with_predictions(
        refl_file=refl_file,
        out_file=fname,
        refl_ids=pred_df["refl_ids"].to_numpy(),
        i_value=pred_df[intensity_key].to_numpy(),
        i_variance=pred_df[variance_key].to_numpy(),
        bg_mean=pred_df["qbg_mean"].to_numpy(),
        expt_file=expt_file,
    )
    return fname
