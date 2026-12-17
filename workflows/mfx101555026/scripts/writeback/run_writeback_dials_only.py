#!/usr/bin/env python
"""
Standalone MFX write-back (dials.python / cctbx env only), exact-ID version.

Reads the NPZ produced by export_preds_for_dials.py and writes qi_mean /
qi_var / qbg_mean into copies of the original MFX .refl files.

Imports NOTHING from the `integrator` package (the cctbx env lacks
reciprocalspaceship); uses numpy, dials.array_family, dxtbx and the
pure-NumPy helper wb_mapping.py next to this script.

Placement (fix for the float32 reflection-ID bug, 2026-12)
----------------------------------------------------------
Each prediction carries an exact int64 ``metadata_row`` (row of
metadata.npy) and ``refl_ids``. Placement is

    metadata_row -> (source_refl, reflection_id) -> row in that .refl

with no searchsorted, no clamping and no float IDs. Before anything is
written (wb_mapping.plan_writeback):
  * metadata_row / refl_ids are int64 and unique;
  * metadata.npy refl_ids[metadata_row] == refl_ids for every prediction;
  * every (source_refl, reflection_id) receives exactly one prediction;
  * NPZ row count == the mapping row count recorded by the exporter, and
    the NPZ mapping_sha256 matches the recomputed one (and
    --expected-mapping-sha256, if given, so Test 8 and Test 9 can be forced
    onto the same mapping).
While writing (wb_mapping.build_output_columns):
  * the output table is source.select(predicted rows); every written column
    is replaced for every kept row, so no CCTBX intensity can survive;
  * source rows without a prediction are dropped (--unpredicted drop,
    default) or abort the run (--unpredicted error); counts are reported;
  * each written column is read back from the in-memory table and compared
    with the prediction.
Outputs: --out-dir must NOT exist (never overwritten). <out-dir>.writeback_report.json
(next to, not inside, out-dir) records counts and hashes.

Usage (dials.python / cctbx env):
    source /sdf/group/lcls/ds/tools/cctbx/psana2_setup.sh
    dials.python run_writeback_dials_only.py \\
        --npz      $RUN_DIR/predictions/preds_epoch_0024_exactid.npz \\
        --metadata $DATA_DIR/metadata.npy \\
        --refl-dir $REFL_DIR \\
        --out-dir  $RUN_DIR/predictions/mfx_refl_writeback_epoch_0024_exactid
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wb_mapping as wbm  # noqa: E402

REQUIRED_NPZ = ["refl_ids", "metadata_row", "qi_mean", "qi_var", "qbg_mean", "mapping_sha256"]

# output column -> prediction array
OUTPUT_COLUMNS = {
    "intensity.prf.value": "qi_mean",
    "intensity.prf.variance": "qi_var",
    "intensity.sum.value": "qi_mean",
    "intensity.sum.variance": "qi_var",
    "background.mean": "qbg_mean",
}


def _fmt(seconds: float) -> str:
    s = int(seconds)
    return f"{s // 3600:02d}:{(s % 3600) // 60:02d}:{s % 60:02d}"


def _str_scalar(z, key):
    return str(z[key].item()) if key in z.files else None


def load_npz(npz_path: Path, variance_floor: float) -> dict:
    print(f"Loading predictions from {npz_path} ...")
    with np.load(npz_path, allow_pickle=False) as z:
        missing = [k for k in REQUIRED_NPZ if k not in z.files]
        if missing:
            raise wbm.MappingError(
                f"{npz_path} lacks {missing}. It was written by the old exporter "
                "(float32-derived refl_ids). Re-export with the exact-ID "
                "export_preds_for_dials.py."
            )
        d = {
            # never accept float IDs here
            "refl_ids": wbm.as_exact_int64(z["refl_ids"], "npz refl_ids"),
            "metadata_row": wbm.as_exact_int64(z["metadata_row"], "npz metadata_row"),
            "qi_mean": z["qi_mean"].astype(np.float64),
            "qi_var": z["qi_var"].astype(np.float64),
            "qbg_mean": z["qbg_mean"].astype(np.float64),
            "mapping_sha256": _str_scalar(z, "mapping_sha256"),
            "manifest_sha256": _str_scalar(z, "manifest_sha256"),
            "chunk_dir": _str_scalar(z, "chunk_dir"),
            "metadata_path": _str_scalar(z, "metadata_path"),
            "id_mode": _str_scalar(z, "id_mode"),
        }
    n = len(d["refl_ids"])
    for k in ("metadata_row", "qi_mean", "qi_var", "qbg_mean"):
        if len(d[k]) != n:
            raise wbm.MappingError(f"npz {k} has {len(d[k])} rows, refl_ids has {n}")
    recomputed = wbm.sha256_int_arrays(metadata_row=d["metadata_row"], refl_ids=d["refl_ids"])
    if recomputed != d["mapping_sha256"]:
        raise wbm.MappingError("npz mapping_sha256 does not match its own arrays")
    d["qi_var"] = np.clip(d["qi_var"], variance_floor, None)
    print(f"  {n:,} prediction rows, mapping_sha256={recomputed}")
    return d


def write_one_file(rt, rows_sorted, pred_values, unpredicted):
    """Return (output table, n_dropped). rt is a dials reflection_table."""
    from dials.array_family import flex
    from dxtbx import flumpy

    keep, cols, n_dropped = wbm.build_output_columns(
        len(rt), rows_sorted, pred_values, unpredicted=unpredicted
    )
    out = rt.select(flex.size_t([int(r) for r in keep]))
    if len(out) != len(keep):
        raise wbm.MappingError("select() returned the wrong number of rows")
    for col, key in OUTPUT_COLUMNS.items():
        out[col] = flumpy.from_numpy(np.ascontiguousarray(cols[key]))
    # read back: every kept row holds the model value (no stale CCTBX value)
    for col, key in OUTPUT_COLUMNS.items():
        back = flumpy.to_numpy(out[col]).astype(np.float64)
        if not np.array_equal(back, cols[key]):
            raise wbm.MappingError(f"read-back mismatch in column {col}")
    return out, n_dropped


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--npz", required=True, type=Path)
    p.add_argument("--metadata", required=True, type=Path)
    p.add_argument("--refl-dir", required=True, type=Path)
    p.add_argument("--out-dir", required=True, type=Path)
    p.add_argument("--variance-floor", type=float, default=1e-6)
    p.add_argument("--copy-expt", action="store_true")
    p.add_argument("--unpredicted", choices=["drop", "error"], default="drop",
                   help="source .refl rows with no prediction: drop them (default) or abort")
    p.add_argument("--expected-mapping-sha256", default=None,
                   help="abort unless the NPZ mapping hash equals this (use the same value for Test 8 and Test 9)")
    p.add_argument("--plan-only", action="store_true",
                   help="validate everything, write nothing")
    a = p.parse_args(argv)

    # report sits NEXT TO out_dir so the scaler only sees .refl/.expt inside it
    report_path = a.out_dir.with_name(a.out_dir.name + ".writeback_report.json")
    for path in (a.out_dir, report_path):
        if path.exists() or path.is_symlink():
            print(f"ERROR: {path} exists (refusing to overwrite)")
            return 2

    t0 = time.time()
    pred = load_npz(a.npz, a.variance_floor)
    if a.expected_mapping_sha256 and pred["mapping_sha256"] != a.expected_mapping_sha256:
        raise wbm.MappingError(
            f"mapping_sha256 {pred['mapping_sha256']} != expected {a.expected_mapping_sha256}"
        )
    if pred["metadata_path"] and Path(pred["metadata_path"]) != a.metadata.resolve():
        raise wbm.MappingError(
            f"NPZ was exported against {pred['metadata_path']}, not {a.metadata.resolve()}"
        )

    print(f"Loading {a.metadata} ...")
    md = np.load(a.metadata, allow_pickle=True).item()
    plan = wbm.plan_writeback(
        pred["metadata_row"], pred["refl_ids"], md["refl_ids"],
        md["reflection_id"], md["source_refl"], md["source_expt"],
    )
    del md
    print(f"  plan OK: {plan['n_predictions']:,} predictions -> {plan['n_files']:,} .refl files")
    if a.plan_only:
        print("--plan-only: nothing written")
        return 0

    from dials.array_family import flex

    a.out_dir.mkdir(parents=True, exist_ok=False)
    written_rows = np.zeros(len(pred["refl_ids"]), dtype=np.int8)
    n_dropped_total = 0
    n_source_rows_total = 0
    files_with_drops = 0
    t_wb = time.time()
    n_files = plan["n_files"]
    for i, (refl_name, expt_name, pidx, rows) in enumerate(plan["files"]):
        src_refl = a.refl_dir / refl_name
        src_expt = a.refl_dir / expt_name
        if not src_refl.exists():
            raise FileNotFoundError(f"source .refl not found: {src_refl}")
        if not src_expt.exists():
            raise FileNotFoundError(f"source .expt not found: {src_expt}")
        rt = flex.reflection_table.from_file(str(src_refl))
        vals = {k: pred[k][pidx] for k in ("qi_mean", "qi_var", "qbg_mean")}
        out, n_drop = write_one_file(rt, rows, vals, a.unpredicted)
        n_source_rows_total += len(rt)
        n_dropped_total += n_drop
        files_with_drops += int(n_drop > 0)
        out_refl = a.out_dir / refl_name
        if out_refl.exists():
            raise FileExistsError(out_refl)
        out.as_file(str(out_refl))
        written_rows[pidx] += 1
        dst = a.out_dir / expt_name
        if dst.exists() or dst.is_symlink():
            raise FileExistsError(dst)
        shutil.copy2(src_expt, dst) if a.copy_expt else os.symlink(src_expt, dst)
        if i < 5 or (i + 1) % 1000 == 0 or i + 1 == n_files:
            el = time.time() - t_wb
            eta = el / (i + 1) * (n_files - i - 1)
            print(f"  [{i + 1:,}/{n_files:,}] {refl_name} rows={len(pidx)} dropped={n_drop} "
                  f"elapsed={_fmt(el)} eta={_fmt(eta)}")

    if not np.all(written_rows == 1):
        raise wbm.MappingError(
            f"{int((written_rows != 1).sum()):,} predictions not written exactly once"
        )
    report = {
        "npz": str(a.npz.resolve()),
        "metadata": str(a.metadata.resolve()),
        "refl_dir": str(a.refl_dir.resolve()),
        "out_dir": str(a.out_dir.resolve()),
        "mapping_sha256": pred["mapping_sha256"],
        "manifest_sha256": pred["manifest_sha256"],
        "chunk_dir": pred["chunk_dir"],
        "id_mode": pred["id_mode"],
        "n_predictions": plan["n_predictions"],
        "n_predictions_written_once": int((written_rows == 1).sum()),
        "n_refl_files": n_files,
        "n_source_rows_in_written_files": n_source_rows_total,
        "n_source_rows_dropped_no_prediction": n_dropped_total,
        "n_files_with_dropped_rows": files_with_drops,
        "unpredicted_policy": a.unpredicted,
        "variance_floor": a.variance_floor,
        "columns_written": list(OUTPUT_COLUMNS),
        "elapsed_s": round(time.time() - t0, 1),
    }
    report_path.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
