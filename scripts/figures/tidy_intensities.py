"""Predicted intensities from several runs into one long table.

The comparison is model against model, so the reflections have to be
joined on their identity rather than on row order. `refl_ids` is that
identity and it is written into every prediction parquet; row order is
not, because two runs can predict in different orders and a positional
join would then compare one reflection with another and show the result
as scatter.

One row per (method, dataset, refl_id) with `qi_mean`, `qi_var` and `d`.
Small: four columns over a few hundred thousand reflections is the sort
of file `pull_figdata.sh` is for, where the parquets are gigabytes.

Usage:
    DATASET=hewl_1118 python tidy_intensities.py <out.csv> <run-dir>...

Options, all off by default so the call above is unchanged:

- `PARQUET=<path>` reads `<run-dir>/<path>` instead of the newest prediction
  parquet, e.g. `epoch_0059/pred.parquet` in an rb export directory.
- `KEYS=a,b,...` replaces the columns kept (`refl_ids` and `d` are always kept).
- `REFERENCE=<name>` adds the reference integrator the shoeboxes were cut
  from as one more method, read from the first run's parquet:
  `intensity.sum.value` and `background.sum.value` (laue.integrate's I and
  per-pixel background, carried row for row) are written under the first
  two names of `KEYS`, so both integrators share the columns a figure reads.

    DATASET=dhfr_1117 PARQUET=epoch_0059/pred.parquet KEYS=i_rb,qbg_mean \\
        REFERENCE=laue_integrate python tidy_intensities.py out.csv <export-dir>...
"""

from __future__ import annotations

import glob
import os
import sys

DATASET = os.environ.get("DATASET", "")
PARQUET = os.environ.get("PARQUET", "")
_keys = [k for k in os.environ.get("KEYS", "").split(",") if k]
WANT = (("refl_ids", *_keys, "d") if _keys
        else ("refl_ids", "qi_mean", "qi_var", "d"))
REFERENCE = os.environ.get("REFERENCE", "")
REFERENCE_COLUMNS = ("intensity.sum.value", "background.sum.value")


def latest_parquet(run_dir: str) -> str | None:
    """The newest prediction parquet under a run directory.

    `integrator.predict` writes one per scored checkpoint, so the last one
    is the trained model rather than a mid-training snapshot.
    """
    found = sorted(
        glob.glob(f"{run_dir}/predictions/**/*.parquet", recursive=True)
        + glob.glob(f"{run_dir}/**/preds_epoch_*.parquet", recursive=True)
    )
    return found[-1] if found else None


def main() -> int:
    if not DATASET:
        raise SystemExit("set DATASET to the dataset these runs trained on")
    if len(sys.argv) < 3:
        raise SystemExit("usage: tidy_intensities.py <out.csv> <run-dir>...")

    import polars as pl

    out_path, runs = sys.argv[1], sys.argv[2:]
    frames = []
    for run in runs:
        arm = os.path.basename(run.rstrip("/"))
        path = (os.path.join(run, PARQUET) if PARQUET else latest_parquet(run))
        if path is None or not os.path.exists(path):
            print(f"  {arm}: no prediction parquet")
            continue
        df = pl.read_parquet(path)
        missing = [c for c in WANT if c not in df.columns]
        if missing:
            print(f"  {arm}: parquet lacks {missing}; has {df.columns[:8]}")
            continue
        sub = (df.select(WANT)
               .rename({"refl_ids": "refl_id"})
               # Float64 throughout with KEYS, so the null reference columns stack
               .cast({c: pl.Float64 for c in WANT if c != "refl_ids"} if _keys else {})
               .with_columns(pl.lit(arm).alias("method"),
                             pl.lit(DATASET).alias("dataset")))
        if REFERENCE and not frames:
            if len(_keys) < 2:
                raise SystemExit("REFERENCE needs two KEYS: intensity, background")
            ref = (df.select(["refl_ids", *REFERENCE_COLUMNS, "d"])
                   .rename({"refl_ids": "refl_id",
                            REFERENCE_COLUMNS[0]: _keys[0],
                            REFERENCE_COLUMNS[1]: _keys[1]})
                   .cast({_keys[0]: pl.Float64, _keys[1]: pl.Float64, "d": pl.Float64})
                   .with_columns(pl.lit(REFERENCE).alias("method"),
                                 pl.lit(DATASET).alias("dataset")))
            for k in _keys[2:]:
                ref = ref.with_columns(pl.lit(None, dtype=pl.Float64).alias(k))
            frames.append(ref.select(sub.columns))
            print(f"  {REFERENCE}: {ref.height:,} reflections from {arm}'s parquet")
        frames.append(sub)
        print(f"  {arm}: {sub.height:,} reflections from "
              f"{os.path.basename(path)}")
    if not frames:
        raise SystemExit("nothing to write")
    table = pl.concat(frames, how="vertical")
    table.write_csv(out_path)
    print(f"{out_path}: {table.height:,} rows, "
          f"{table['method'].n_unique()} arms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
