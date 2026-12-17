import logging
from pathlib import Path

import numpy as np
import polars as pl
import torch
from pytorch_lightning.callbacks import BasePredictionWriter

logger = logging.getLogger(__name__)

# Identifier columns that must stay exact (they are used to place predictions
# back into the source reflection tables).
_ID_KEYS = ("refl_ids", "refl_id", "row_id", "reflection_id", "image_id")

# float32 represents every integer exactly only up to 2**24 = 16,777,216.
_FLOAT32_EXACT_INT_MAX = 2**24


def _to_numpy_for_parquet(name: str, v: torch.Tensor, float_dtype) -> np.ndarray:
    """Convert one prediction tensor for parquet.

    Floating tensors are cast to ``float_dtype`` (float32 by default) as
    before. Integer and bool tensors keep their exact dtype: previously they
    were also cast to float32, which rounded int64 ``refl_ids`` above 2**24
    to neighbouring IDs and corrupted MFX write-back placement.
    """
    a = v.detach().cpu().numpy()
    if a.dtype.kind == "f":
        if name in _ID_KEYS:
            # Legacy datasets may store IDs as float; only allow exact values.
            if a.size and (
                not np.all(np.isfinite(a))
                or np.any(a != np.round(a))
                or float(np.abs(a).max()) > _FLOAT32_EXACT_INT_MAX
            ):
                raise ValueError(
                    f"prediction column {name!r} is floating point ({a.dtype}) "
                    "with values that are not exactly representable in float32 "
                    f"(> {_FLOAT32_EXACT_INT_MAX:,}). Store IDs as int64."
                )
            return a.astype(np.int64)
        return a.astype(float_dtype, copy=False)
    return a  # int / uint / bool: exact, unchanged


def assign_labels(
    dataset,
    save_dir: str,
):
    # assign_labels() receives the DataModule directly (train.py:424).
    # ChunkedDataModule opts in via _CHUNKED_DATA_MODULE = True — its train/val
    # split is already baked into chunk files; iterating dataloaders here would
    # be prohibitively expensive at 100 M+ reflections.
    if getattr(dataset, "_CHUNKED_DATA_MODULE", False):
        logger.info(
            "assign_labels: ChunkedDataModule detected - "
            "train/val split is already baked into chunk files; skipping."
        )
        return

    train_id_df = pl.DataFrame(schema=[("train_ids", int)])
    val_id_df = pl.DataFrame(schema=[("val_ids", int)])

    with torch.no_grad():
        for batch in dataset.train_dataloader():
            _, _, _, reference = batch
            refl_key = "refl_ids" if "refl_ids" in reference else "refl_id"
            train_ids = pl.DataFrame(
                {"train_ids": (reference[refl_key].int()).tolist()}
            )
            train_id_df = pl.concat([train_id_df, train_ids])

        for batch in dataset.val_dataloader():
            _, _, _, reference = batch
            refl_key = "refl_ids" if "refl_ids" in reference else "refl_id"
            val_ids = pl.DataFrame(
                {"val_ids": (reference[refl_key].int()).tolist()}
            )
            val_id_df = pl.concat([val_id_df, val_ids])

    train_id_df.write_csv(save_dir + "/train_labels.csv")
    logger.debug("train labels saved to %s/train_labels.csv", save_dir)
    val_id_df.write_csv(save_dir + "/val_labels.csv")
    logger.debug("val labels saved to %s/val_labels.csv", save_dir)


class BatchPredWriter(BasePredictionWriter):
    def __init__(
        self,
        output_dir: Path,
        write_interval="batch",
        dtype=np.float32,
        epoch: int | None = None,
        filename_prefix: str = "preds",
        flush_every: int = 10,
        partition: bool = False,
    ):
        super().__init__(write_interval)
        self.output_dir = Path(output_dir)
        self.dtype = dtype
        self.epoch = epoch
        self.filename_prefix = filename_prefix
        self.flush_every = flush_every
        self.partition = partition

        self._buffer: list[pl.DataFrame] = []
        self._flush_idx = 0

    def _flush(self, trainer):
        if not self._buffer:
            return

        self.output_dir.mkdir(parents=True, exist_ok=True)

        df = pl.concat(self._buffer, rechunk=True)
        self._buffer.clear()

        rank = trainer.global_rank
        fname = (
            f"{self.filename_prefix}"
            f"_epoch_{self.epoch:04d}"
            f"_rank={rank}"
            f"_flush={self._flush_idx:06d}.parquet"
        )

        df.write_parquet(self.output_dir / fname)
        self._flush_idx += 1

    def write_on_batch_end(
        self,
        trainer,
        pl_module,
        prediction,
        batch_indices,
        batch,
        batch_idx,
        dataloader_idx,
    ):
        batch_cpu = {}

        for k, v in prediction.items():
            if isinstance(v, torch.Tensor):
                batch_cpu[k] = _to_numpy_for_parquet(k, v, self.dtype)

            elif isinstance(v, dict):
                for k_, v_ in v.items():
                    key = f"{k}.{k_}"
                    batch_cpu[key] = _to_numpy_for_parquet(key, v_, self.dtype)

            elif isinstance(v, list):
                batch_cpu[k] = np.asarray(v)

        n_rows = next(iter(batch_cpu.values())).shape[0]

        if self.epoch is not None:
            batch_cpu["epoch"] = np.full((n_rows,), self.epoch, dtype=np.int32)

        self._buffer.append(pl.DataFrame(batch_cpu))

        # only shard when partitioning; otherwise accumulate for one file
        if self.partition and len(self._buffer) >= self.flush_every:
            self._flush(trainer)

        del prediction
        torch.cuda.empty_cache()

    def on_predict_epoch_end(self, trainer, pl_module):
        if self.partition:
            self._flush(trainer)
        elif self._buffer:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            df = pl.concat(self._buffer, rechunk=True)
            self._buffer.clear()
            df.write_parquet(self.output_dir / "pred.parquet")
