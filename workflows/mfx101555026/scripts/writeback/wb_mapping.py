"""Exact prediction-row -> source-reflection mapping for MFX write-back.

Pure NumPy (plus PyYAML in ``load_chunk_mapping`` only). It is imported by
both
  * export_preds_for_dials.py   (integrator env: numpy, polars, yaml), and
  * run_writeback_dials_only.py (cctbx/dials env: numpy only),
so it must NOT import the ``integrator`` package, torch, polars or dials at
module level.

Why this exists (2026-12 write-back reflection-ID bug)
------------------------------------------------------
BatchPredWriter cast every tensor in the prediction dict -- including the
int64 ``refl_ids`` metadata -- to float32 before writing parquet. float32
holds every integer exactly only up to 2**24 = 16,777,216. Above that the
spacing is 2, 4, 8, ..., so ``refl_ids`` were rounded to a *neighbouring,
valid* ID. In the old write-back the rounded IDs matched real metadata rows,
so no error was raised: several predictions landed on one row (last one
written wins) and the rows that were never hit kept their CCTBX intensities.

The model outputs themselves are per-row and correct; only the ID label is
corrupt. Because ``ChunkedDataModule.predict_dataloader`` is deterministic
(sorted chunk dirs, no shuffle, num_workers=0, one rank), the n-th prediction
row is the n-th row of the chunk set. This module rebuilds that exact
mapping from the chunks (int64 ``row_id`` and ``refl_ids``) and checks it
against what was stored.

Rules used everywhere below
---------------------------
* IDs are int64. A floating-point ID array is rejected, except as a
  *checksum* in ``reconcile_pred_ids`` (old parquet files), and even then
  every value must equal the float32/float64 rounding of the expected ID.
* Every ID must be unique, and every expected row must get exactly one
  prediction.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

# Largest N such that every integer in [0, N] is exactly representable.
FLOAT_EXACT_INT_MAX = {
    np.dtype(np.float16): 2**11,
    np.dtype(np.float32): 2**24,  # 16,777,216
    np.dtype(np.float64): 2**53,
}

MAPPING_VERSION = 1


class MappingError(ValueError):
    """Raised when the prediction <-> reflection mapping is not exact."""


# --------------------------------------------------------------------------
# Basic exact-integer helpers
# --------------------------------------------------------------------------


def as_exact_int64(values, name: str, *, allow_float: bool = False) -> np.ndarray:
    """Return ``values`` as int64, refusing anything that is not exact.

    Integer arrays are converted (uint64 > int64 max is rejected).
    Float arrays are rejected unless ``allow_float`` is set; then every value
    must be finite, integral and <= the dtype's exact-integer limit
    (2**24 for float32). Bool / object / string arrays are always rejected.
    """
    a = np.asarray(values)
    kind = a.dtype.kind
    if kind in "iu":
        if kind == "u" and a.size and a.max() > np.iinfo(np.int64).max:
            raise MappingError(f"{name}: uint values exceed int64 range")
        return a.astype(np.int64, copy=False)
    if kind == "f":
        if not allow_float:
            raise MappingError(
                f"{name} has floating dtype {a.dtype}; IDs / row indices must be "
                "integer (float32 is exact only up to 2**24 = 16,777,216)."
            )
        limit = FLOAT_EXACT_INT_MAX.get(a.dtype)
        if limit is None:
            raise MappingError(f"{name}: unsupported float dtype {a.dtype}")
        if a.size == 0:
            return a.astype(np.int64)
        if not np.all(np.isfinite(a)):
            raise MappingError(f"{name}: contains NaN/inf")
        if np.any(a != np.round(a)):
            raise MappingError(f"{name}: contains non-integral values")
        amax = float(np.max(np.abs(a)))
        if amax > limit:
            raise MappingError(
                f"{name}: max |value| {amax:.0f} exceeds the exact-integer limit "
                f"{limit:,} of {a.dtype}; IDs above it are not unique."
            )
        return a.astype(np.int64)
    raise MappingError(f"{name}: dtype {a.dtype} is not an integer type")


def require_unique(ids: np.ndarray, name: str) -> None:
    ids = np.asarray(ids)
    if ids.size == 0:
        return
    s = np.sort(ids, kind="stable")
    dup = s[1:] == s[:-1]
    if dup.any():
        ex = np.unique(s[1:][dup])[:5].tolist()
        raise MappingError(
            f"{name}: {int(dup.sum()):,} duplicate value(s), e.g. {ex}"
        )


def sha256_int_arrays(**arrays: np.ndarray) -> str:
    """Deterministic SHA-256 over named int64 arrays (name, shape, bytes)."""
    h = hashlib.sha256()
    h.update(f"wb_mapping_v{MAPPING_VERSION}".encode())
    for key in sorted(arrays):
        a = np.ascontiguousarray(as_exact_int64(arrays[key], key))
        h.update(key.encode())
        h.update(str(a.shape).encode())
        h.update(a.astype("<i8", copy=False).tobytes())
    return h.hexdigest()


def sha256_file(path: Path, block: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(block)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


# --------------------------------------------------------------------------
# Expected mapping from the chunk directory (what the model actually saw)
# --------------------------------------------------------------------------


def predict_chunk_order(chunk_dir: Path, manifest_dirs: list[str]) -> list[Path]:
    """Chunk order used by ChunkedDataModule.predict_dataloader.

    ``_make_loader`` passes ``sorted(self.chunk_dirs)`` (Path sort) with
    shuffle off; reproduce exactly that.
    """
    return sorted(Path(chunk_dir) / d for d in manifest_dirs)


def load_chunk_mapping(
    chunk_dir: Path,
    extra_columns: tuple[str, ...] = ("H", "K", "L", "d", "reflection_id"),
) -> dict:
    """Concatenate chunk ``row_id`` / ``refl_ids`` in predict order.

    Returns dict with int64 ``row_id`` (row in the source metadata.npy),
    int64 ``refl_ids``, ``pred_row`` (0..M-1), any of ``extra_columns``
    present in every chunk, ``n_rows`` and the manifest sha256.
    """
    import yaml  # integrator env only

    chunk_dir = Path(chunk_dir)
    manifest_path = chunk_dir / "manifest.yaml"
    m = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    if m.get("version", 1) != 2:
        raise MappingError(f"{manifest_path}: manifest version must be 2")
    entries = {e["dir"]: e for e in m["chunks"]}
    dirs = predict_chunk_order(chunk_dir, list(entries))

    row_ids, refl_ids = [], []
    extras: dict[str, list[np.ndarray]] = {c: [] for c in extra_columns}
    for d in dirs:
        with np.load(d / "metadata.npz", allow_pickle=False) as z:
            if "row_id" not in z.files or "refl_ids" not in z.files:
                raise MappingError(f"{d}/metadata.npz lacks row_id/refl_ids")
            rid = as_exact_int64(z["row_id"], f"{d.name}.row_id")
            # refl_ids in chunks come from metadata.npy; tolerate exact floats
            # (<= 2**24) from legacy datasets, refuse anything inexact.
            fid = as_exact_int64(
                z["refl_ids"], f"{d.name}.refl_ids", allow_float=True
            )
            n_expected = int(entries[d.name]["n_rows"])
            if len(rid) != n_expected or len(fid) != n_expected:
                raise MappingError(
                    f"{d.name}: {len(rid)} row_id / {len(fid)} refl_ids rows, "
                    f"manifest says {n_expected}"
                )
            row_ids.append(rid)
            refl_ids.append(fid)
            for c in list(extras):
                if c in z.files:
                    extras[c].append(np.asarray(z[c]))
                else:
                    extras.pop(c)  # only keep columns present in every chunk

    row_id = np.concatenate(row_ids) if row_ids else np.zeros(0, np.int64)
    rids = np.concatenate(refl_ids) if refl_ids else np.zeros(0, np.int64)
    n_manifest = m.get("n_valid_rows")
    if n_manifest is not None and int(n_manifest) != len(row_id):
        raise MappingError(
            f"chunks hold {len(row_id):,} rows, manifest n_valid_rows={n_manifest}"
        )
    require_unique(row_id, "chunk row_id")
    require_unique(rids, "chunk refl_ids")

    out = {
        "row_id": row_id,
        "refl_ids": rids,
        "pred_row": np.arange(len(row_id), dtype=np.int64),
        "n_rows": int(len(row_id)),
        "n_chunks": len(dirs),
        "manifest_sha256": sha256_file(manifest_path),
    }
    for c, parts in extras.items():
        out[c] = np.concatenate(parts)
    return out


# --------------------------------------------------------------------------
# Stored prediction IDs vs expected mapping
# --------------------------------------------------------------------------


def reconcile_pred_ids(stored_ids, expected_ids) -> tuple[np.ndarray, dict]:
    """Check stored parquet ``refl_ids`` row-by-row against the expected IDs.

    * integer dtype -> must equal ``expected_ids`` exactly, row by row.
    * float dtype   -> (legacy float32 writer) every stored value must equal
      ``expected_ids`` rounded to that float dtype, row by row. The exact
      IDs are then taken from ``expected_ids``; the stored floats serve only
      as a checksum on the row order.

    Returns (exact int64 ids, stats dict). Raises MappingError on any
    mismatch or row-count difference.
    """
    stored = np.asarray(stored_ids)
    expected = as_exact_int64(expected_ids, "expected refl_ids")
    if stored.shape != expected.shape:
        raise MappingError(
            f"prediction rows ({stored.shape[0]:,}) != expected source rows "
            f"({expected.shape[0]:,})"
        )
    stats = {
        "stored_dtype": str(stored.dtype),
        "n_rows": int(len(expected)),
        "max_id": int(expected.max()) if expected.size else -1,
    }
    if stored.dtype.kind in "iu":
        bad = stored.astype(np.int64) != expected
        stats["mode"] = "exact_integer"
    elif stored.dtype.kind == "f":
        limit = FLOAT_EXACT_INT_MAX[stored.dtype]
        bad = stored != expected.astype(stored.dtype)
        as_int = stored.astype(np.int64)
        stats["mode"] = f"positional_recovered_from_{stored.dtype}"
        stats["n_ids_above_exact_limit"] = int((expected > limit).sum())
        stats["n_rows_old_writeback_misplaced"] = int((as_int != expected).sum())
        stats["n_distinct_stored_ids"] = int(len(np.unique(as_int)))
    else:
        raise MappingError(f"stored refl_ids dtype {stored.dtype} not supported")
    n_bad = int(bad.sum())
    if n_bad:
        first = int(np.flatnonzero(bad)[0])
        raise MappingError(
            f"{n_bad:,} prediction rows do not match the expected row order "
            f"(first at row {first}: stored {stored[first]!r}, expected "
            f"{int(expected[first])}). Wrong chunk_dir, file order or rank."
        )
    stats["n_mismatch"] = 0
    return expected.copy(), stats


def check_columns_match(pred_cols: dict, expected_cols: dict) -> dict:
    """Row-by-row equality of shared columns (H, K, L, d, ...).

    Both sides are compared after casting to float32 (BatchPredWriter wrote
    float32; Miller indices are small integers and exact). Raises on any
    mismatch; returns {column: n_rows_checked}.
    """
    checked = {}
    for c, pv in pred_cols.items():
        if c not in expected_cols:
            continue
        a = np.asarray(pv).astype(np.float32)
        b = np.asarray(expected_cols[c]).astype(np.float32)
        if a.shape != b.shape:
            raise MappingError(f"column {c}: shape {a.shape} vs {b.shape}")
        same = (a == b) | (np.isnan(a) & np.isnan(b))
        if not same.all():
            i = int(np.flatnonzero(~same)[0])
            raise MappingError(
                f"column {c}: {int((~same).sum()):,} rows differ "
                f"(first row {i}: pred {a[i]} vs source {b[i]})"
            )
        checked[c] = int(a.size)
    return checked


# --------------------------------------------------------------------------
# Write-back plan (pure NumPy; dials only applies it)
# --------------------------------------------------------------------------


def plan_writeback(
    metadata_row,
    refl_ids,
    meta_refl_ids,
    meta_reflection_id,
    meta_source_refl,
    meta_source_expt,
) -> dict:
    """Validate the mapping and group predictions by source .refl file.

    Args:
      metadata_row:  int64 (M,) row of metadata.npy for each prediction.
      refl_ids:      int64 (M,) exact refl_id for each prediction.
      meta_*:        full metadata.npy columns (length N).

    Returns dict with
      ``files``: list of (refl_name, expt_name, pred_idx, rows_in_source),
                 ``rows_in_source`` sorted ascending, ``pred_idx`` aligned.
      ``n_predictions``, ``n_files``.
    Checks: integer dtypes, uniqueness, in-range rows, metadata refl_ids at
    each row == prediction refl_ids, unique (source_refl, reflection_id),
    one source_expt per source_refl.
    """
    mrow = as_exact_int64(metadata_row, "metadata_row")
    rids = as_exact_int64(refl_ids, "refl_ids")
    if mrow.shape != rids.shape:
        raise MappingError("metadata_row and refl_ids differ in length")
    n_meta = len(meta_refl_ids)
    meta_ids = as_exact_int64(meta_refl_ids, "metadata.npy refl_ids", allow_float=True)
    # reflection_id is a row index inside one source .refl (small); stored
    # float32 by make_shoeboxes -> allowed only while exact.
    refl_row = as_exact_int64(
        meta_reflection_id, "metadata.npy reflection_id", allow_float=True
    )

    require_unique(mrow, "metadata_row")
    require_unique(rids, "refl_ids")
    if mrow.size and (mrow.min() < 0 or mrow.max() >= n_meta):
        raise MappingError(f"metadata_row out of range [0, {n_meta})")
    if not np.array_equal(meta_ids[mrow], rids):
        n_bad = int((meta_ids[mrow] != rids).sum())
        raise MappingError(
            f"{n_bad:,} predictions: metadata.npy refl_ids[metadata_row] != refl_ids "
            "(wrong metadata.npy for these chunks?)"
        )

    src_refl = np.asarray(meta_source_refl)[mrow]
    src_expt = np.asarray(meta_source_expt)[mrow]
    rows = refl_row[mrow]
    if rows.size and rows.min() < 0:
        raise MappingError("negative reflection_id")

    unique_refl, enc = np.unique(src_refl, return_inverse=True)
    # sort by (file, row-in-file) so each group is ascending in source row
    order = np.lexsort((rows, enc))
    enc_s = enc[order]
    rows_s = rows[order]
    dup = (enc_s[1:] == enc_s[:-1]) & (rows_s[1:] == rows_s[:-1])
    if dup.any():
        i = int(np.flatnonzero(dup)[0])
        raise MappingError(
            f"{int(dup.sum()):,} predictions share a (source_refl, reflection_id); "
            f"e.g. {unique_refl[enc_s[i]]!s} row {int(rows_s[i])}"
        )
    bounds = np.flatnonzero(enc_s[1:] != enc_s[:-1]) + 1
    starts = np.concatenate(([0], bounds)).astype(np.int64)
    ends = np.concatenate((bounds, [len(order)])).astype(np.int64)

    files = []
    for s, e in zip(starts, ends):
        if e <= s:
            continue
        idx = order[s:e]
        expts = np.unique(src_expt[idx])
        if len(expts) != 1:
            raise MappingError(
                f"{unique_refl[enc_s[s]]!s}: expected one source_expt, got {expts.tolist()}"
            )
        files.append((_text(unique_refl[enc_s[s]]), _text(expts[0]), idx, rows_s[s:e]))
    n_planned = sum(len(f[2]) for f in files)
    if n_planned != len(mrow):
        raise MappingError(f"planned {n_planned} rows for {len(mrow)} predictions")
    return {"files": files, "n_predictions": int(len(mrow)), "n_files": len(files)}


def build_output_columns(
    n_table_rows: int,
    rows_in_source: np.ndarray,
    values: dict[str, np.ndarray],
    unpredicted: str = "drop",
) -> tuple[np.ndarray, dict[str, np.ndarray], int]:
    """Decide which source rows are kept and the full output columns.

    The output table is ``source.select(keep_rows)``; every column in
    ``values`` is written for EVERY kept row, so no source (CCTBX) value can
    survive in those columns.

    unpredicted="drop":  source rows without a prediction are removed.
    unpredicted="error": any source row without a prediction is an error.

    Returns (keep_rows int64 ascending, {col: float64 array}, n_dropped).
    """
    rows = as_exact_int64(rows_in_source, "rows_in_source")
    if rows.size and (rows.min() < 0 or rows.max() >= n_table_rows):
        raise MappingError(
            f"reflection_id out of range: table has {n_table_rows} rows, "
            f"max row {int(rows.max())}"
        )
    require_unique(rows, "rows_in_source")
    if np.any(rows[1:] < rows[:-1]):
        raise MappingError("rows_in_source must be ascending")
    n_dropped = int(n_table_rows - len(rows))
    if n_dropped and unpredicted == "error":
        raise MappingError(f"{n_dropped} source rows have no prediction")
    if unpredicted not in ("drop", "error"):
        raise ValueError(f"unknown unpredicted policy {unpredicted!r}")
    cols = {}
    for k, v in values.items():
        v = np.asarray(v, dtype=np.float64)
        if v.shape != rows.shape:
            raise MappingError(f"{k}: {v.shape} values for {rows.shape} rows")
        cols[k] = v.copy()
    return rows.copy(), cols, n_dropped


def _text(v) -> str:
    if hasattr(v, "item"):
        v = v.item()
    if isinstance(v, bytes):
        return v.decode()
    return str(v)
