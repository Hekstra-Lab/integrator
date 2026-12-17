#!/usr/bin/env python
"""Export Integrator parquet predictions to an exact-ID NPZ for write-back.

Run in the integrator env (numpy, polars, pyyaml). Read-only on inputs; the
only outputs are --out (NPZ) and --report (JSON), both refused if present.

Exact mapping (fix for the float32 reflection-ID bug)
-----------------------------------------------------
Older BatchPredWriter versions stored ``refl_ids`` as float32, which rounds
IDs above 2**24 = 16,777,216 to neighbouring IDs. The predictions are still
in the exact order of the chunk rows (deterministic predict loader), so the
exact IDs are rebuilt from the chunk directory:

    prediction row n  ->  n-th row of the chunks in predict order
                      ->  chunk row_id (int64 row of metadata.npy)
                      ->  chunk refl_ids (int64)

and every row is checked:
  * row count == number of chunk rows (every source reflection exactly once);
  * stored refl_ids == expected (int dtype) or == float32(expected) (legacy);
  * H, K, L, d in the parquet == the chunk values, row by row;
  * metadata.npy refl_ids[row_id] == refl_ids and, when both are present,
    metadata.npy reflection_id[row_id] == chunk reflection_id;
  * row_id / refl_ids unique, int64.
Any failure aborts without writing.

NPZ contents: refl_ids, metadata_row, pred_row (int64); qi_mean, qi_var,
qbg_mean (float64); string scalars mapping_sha256, manifest_sha256,
chunk_dir, metadata_path, id_mode, epoch.

Usage:
  python export_preds_for_dials.py \\
      --ckpt-dir  $RUN_DIR/predictions/ckpt_epoch_0024/epoch_0024 \\
      --chunk-dir $DATA_DIR/chunks_sqrt_squareplus \\
      --metadata  $DATA_DIR/metadata.npy \\
      --out       $RUN_DIR/predictions/preds_epoch_0024_exactid.npz
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wb_mapping as wbm  # noqa: E402

VALUE_COLS = ["qi_mean", "qi_var", "qbg_mean"]
CHECK_COLS = ["H", "K", "L", "d"]
_SHARD_RE = re.compile(r"^preds_epoch_(\d+)_rank=(\d+)_flush=(\d+)\.parquet$")


def list_pred_files(ckpt_dir: Path) -> tuple[list[Path], dict]:
    """Prediction parquet files in the order BatchPredWriter wrote them.

    pred.parquet (single file) or preds_epoch_<E>_rank=<R>_flush=<F>.parquet
    shards. Shards must be one epoch, one rank, flush 0..K-1 with no gaps;
    they are ordered by the integer flush index (not by text).
    """
    single = ckpt_dir / "pred.parquet"
    shards = sorted(ckpt_dir.glob("preds_epoch_*.parquet"))
    if single.exists():
        if shards:
            raise wbm.MappingError(f"{ckpt_dir}: both pred.parquet and shards present")
        return [single], {"layout": "single"}
    if not shards:
        raise wbm.MappingError(f"No prediction parquet files in {ckpt_dir}")
    parsed = []
    for p in shards:
        m = _SHARD_RE.match(p.name)
        if not m:
            raise wbm.MappingError(f"Unexpected prediction file name: {p.name}")
        parsed.append((int(m.group(1)), int(m.group(2)), int(m.group(3)), p))
    epochs = {e for e, _, _, _ in parsed}
    ranks = {r for _, r, _, _ in parsed}
    if len(epochs) != 1:
        raise wbm.MappingError(f"shards from several epochs: {sorted(epochs)}")
    if len(ranks) != 1:
        raise wbm.MappingError(
            f"shards from several ranks {sorted(ranks)}: row order across ranks is "
            "not positional; cannot recover exact IDs."
        )
    parsed.sort(key=lambda t: t[2])
    flushes = [f for _, _, f, _ in parsed]
    if flushes != list(range(len(flushes))):
        raise wbm.MappingError(f"flush indices not contiguous from 0: {flushes[:5]}...")
    return [p for *_, p in parsed], {
        "layout": "shards",
        "epoch": epochs.pop(),
        "rank": ranks.pop(),
        "n_shards": len(parsed),
    }


def read_predictions(files: list[Path]) -> dict:
    import polars as pl

    schema = pl.read_parquet_schema(files[0])
    need = ["refl_ids", *VALUE_COLS]
    missing = [c for c in need if c not in schema]
    if missing:
        raise wbm.MappingError(f"{files[0].name} lacks columns {missing}")
    cols = need + [c for c in CHECK_COLS if c in schema]
    if "epoch" in schema:
        cols.append("epoch")
    parts = []
    for i, p in enumerate(files, 1):
        if i <= 3 or i % 200 == 0 or i == len(files):
            print(f"  [{i}/{len(files)}] {p.name}")
        parts.append(pl.read_parquet(p, columns=cols))
    df = pl.concat(parts, how="vertical", rechunk=True)  # keeps file order
    out = {c: df[c].to_numpy() for c in cols}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--ckpt-dir", required=True, type=Path)
    ap.add_argument("--chunk-dir", required=True, type=Path,
                    help="chunks_sqrt_squareplus dir the run predicted on")
    ap.add_argument("--metadata", required=True, type=Path,
                    help="metadata.npy that the chunks were built from")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--report", type=Path, default=None,
                    help="JSON report (default: <out>.mapping_report.json)")
    a = ap.parse_args(argv)
    report_path = a.report or a.out.with_suffix(".mapping_report.json")

    for p in (a.out, report_path):
        if p.exists():
            print(f"ERROR: {p} exists (refusing to overwrite)")
            return 2

    t0 = time.time()
    files, layout = list_pred_files(a.ckpt_dir)
    print(f"Prediction files: {len(files)} ({layout})")
    pred = read_predictions(files)
    n_pred = len(pred["refl_ids"])
    print(f"  {n_pred:,} prediction rows, refl_ids dtype {pred['refl_ids'].dtype}")

    epoch = None
    if "epoch" in pred:
        ep = np.unique(pred["epoch"])
        if len(ep) != 1:
            raise wbm.MappingError(f"several epochs in prediction rows: {ep[:5]}")
        epoch = int(ep[0])

    print(f"Building expected mapping from {a.chunk_dir} ...")
    exp = wbm.load_chunk_mapping(a.chunk_dir)
    print(f"  {exp['n_rows']:,} chunk rows in {exp['n_chunks']} chunks")

    # 1) row count + ID order (exact, row by row)
    refl_ids, id_stats = wbm.reconcile_pred_ids(pred["refl_ids"], exp["refl_ids"])
    print(f"  refl_ids: {id_stats}")

    # 2) row-by-row physics columns: the predictions belong to these rows
    checked = wbm.check_columns_match(
        {c: pred[c] for c in CHECK_COLS if c in pred},
        {c: exp[c] for c in CHECK_COLS if c in exp},
    )
    print(f"  row-by-row column checks passed: {checked}")
    if not {"H", "K", "L"} <= set(checked):
        print("WARNING: H/K/L not available on both sides; only ID order was checked")

    # 3) chunk rows -> metadata.npy rows
    print(f"Loading {a.metadata} ...")
    md = np.load(a.metadata, allow_pickle=True).item()
    row_id = exp["row_id"]
    n_meta = len(md["refl_ids"])
    if row_id.max() >= n_meta:
        raise wbm.MappingError(f"chunk row_id max {row_id.max()} >= metadata rows {n_meta}")
    meta_ids = wbm.as_exact_int64(md["refl_ids"], "metadata.npy refl_ids", allow_float=True)
    if not np.array_equal(meta_ids[row_id], refl_ids):
        n_bad = int((meta_ids[row_id] != refl_ids).sum())
        raise wbm.MappingError(
            f"{n_bad:,} rows: metadata.npy refl_ids[row_id] != chunk refl_ids "
            "(metadata.npy is not the source of these chunks)"
        )
    n_reflid_checked = 0
    if "reflection_id" in exp and "reflection_id" in md:
        a_ = wbm.as_exact_int64(exp["reflection_id"], "chunk reflection_id", allow_float=True)
        b_ = wbm.as_exact_int64(md["reflection_id"], "metadata reflection_id", allow_float=True)[row_id]
        if not np.array_equal(a_, b_):
            raise wbm.MappingError("chunk reflection_id != metadata.npy reflection_id[row_id]")
        n_reflid_checked = int(len(a_))
    for k in ("source_refl", "source_expt", "reflection_id"):
        if k not in md:
            raise wbm.MappingError(f"metadata.npy lacks {k!r} (needed by write-back)")
    del md, meta_ids

    mapping_sha = wbm.sha256_int_arrays(metadata_row=row_id, refl_ids=refl_ids)
    values = {c: np.asarray(pred[c], dtype=np.float64) for c in VALUE_COLS}
    for c, v in values.items():
        if not np.all(np.isfinite(v)):
            raise wbm.MappingError(f"{c}: {int((~np.isfinite(v)).sum())} non-finite values")

    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        a.out,
        refl_ids=refl_ids,
        metadata_row=row_id,
        pred_row=exp["pred_row"],
        **values,
        mapping_sha256=np.array(mapping_sha),
        manifest_sha256=np.array(exp["manifest_sha256"]),
        chunk_dir=np.array(str(a.chunk_dir.resolve())),
        metadata_path=np.array(str(a.metadata.resolve())),
        id_mode=np.array(id_stats["mode"]),
        epoch=np.array(-1 if epoch is None else epoch, dtype=np.int64),
    )
    report = {
        "ckpt_dir": str(a.ckpt_dir.resolve()),
        "prediction_files": layout,
        "n_prediction_rows": n_pred,
        "n_chunk_rows": exp["n_rows"],
        "epoch": epoch,
        "id_check": id_stats,
        "column_checks": checked,
        "reflection_id_rows_checked": n_reflid_checked,
        "mapping_sha256": mapping_sha,
        "manifest_sha256": exp["manifest_sha256"],
        "chunk_dir": str(a.chunk_dir.resolve()),
        "metadata": str(a.metadata.resolve()),
        "out": str(a.out.resolve()),
        "elapsed_s": round(time.time() - t0, 1),
    }
    report_path.write_text(json.dumps(report, indent=2))
    print(f"Wrote {a.out}\nWrote {report_path}\nmapping_sha256 = {mapping_sha}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
