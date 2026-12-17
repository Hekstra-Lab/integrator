#!/usr/bin/env python
"""Read-only checks for the write-back reflection-ID mapping.

audit-old  Quantify the float32 reflection-ID damage in an OLD NPZ
           (export before the fix). Compares its refl_ids, position by
           position, with the exact IDs rebuilt from the chunk directory.
           Integrator env (numpy + pyyaml).

    python check_writeback_mapping.py audit-old \\
        --npz $RUN_DIR/predictions/preds_epoch_0024.npz \\
        --chunk-dir $DATA_DIR/chunks_sqrt_squareplus [--json out.json]

compare    Require that several NEW exact-ID NPZs (e.g. Test 8 and Test 9)
           use the same validated mapping: identical mapping_sha256,
           manifest_sha256, chunk_dir, metadata_path, metadata_row and
           refl_ids arrays. numpy only (either env).

    python check_writeback_mapping.py compare A.npz B.npz

Exit code 0 = pass, 1 = fail. Writes nothing except the optional --json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wb_mapping as wbm  # noqa: E402


def audit_old(npz: Path, chunk_dir: Path) -> dict:
    with np.load(npz, allow_pickle=False) as z:
        old = np.asarray(z["refl_ids"])
    exp = wbm.load_chunk_mapping(chunk_dir, extra_columns=())
    expected = exp["refl_ids"]
    if len(old) != len(expected):
        return {"ok": False, "reason": f"rows {len(old)} vs chunk rows {len(expected)}"}
    old_i = old.astype(np.int64)
    # was the old NPZ exactly the float32 rounding of the true IDs, in order?
    f32_consistent = bool(np.array_equal(old_i, expected.astype(np.float32).astype(np.int64)))
    misplaced = old_i != expected
    tgt, cnt = np.unique(old_i, return_counts=True)
    valid = np.isin(tgt, expected)
    hit = np.isin(expected, tgt)
    return {
        "ok": True,
        "n_rows": int(len(expected)),
        "old_dtype_in_npz": str(old.dtype),
        "n_ids_above_2p24": int((expected > 2**24).sum()),
        "old_ids_equal_float32_of_true_ids": f32_consistent,
        "n_predictions_misplaced": int(misplaced.sum()),
        "frac_predictions_misplaced": float(misplaced.mean()),
        "n_distinct_old_ids": int(len(tgt)),
        "n_old_ids_outside_source_set": int((~valid).sum()),
        "max_predictions_on_one_row": int(cnt.max()),
        "n_source_rows_never_written_kept_cctbx": int((~hit).sum()),
        "frac_source_rows_never_written": float((~hit).mean()),
    }


def compare(npzs: list[Path]) -> dict:
    keys_str = ["mapping_sha256", "manifest_sha256", "chunk_dir", "metadata_path"]
    ref = None
    out = {"files": [str(p) for p in npzs], "ok": True, "problems": []}
    for p in npzs:
        with np.load(p, allow_pickle=False) as z:
            if "metadata_row" not in z.files or "mapping_sha256" not in z.files:
                out["ok"] = False
                out["problems"].append(f"{p}: not an exact-ID NPZ")
                continue
            cur = {k: str(z[k].item()) for k in keys_str if k in z.files}
            cur["metadata_row"] = wbm.as_exact_int64(z["metadata_row"], "metadata_row")
            cur["refl_ids"] = wbm.as_exact_int64(z["refl_ids"], "refl_ids")
        if wbm.sha256_int_arrays(metadata_row=cur["metadata_row"], refl_ids=cur["refl_ids"]) != cur.get("mapping_sha256"):
            out["ok"] = False
            out["problems"].append(f"{p}: mapping_sha256 does not match arrays")
        if ref is None:
            ref = cur
            out.update({k: cur.get(k) for k in keys_str})
            out["n_rows"] = int(len(cur["refl_ids"]))
            continue
        for k in keys_str:
            if cur.get(k) != ref.get(k):
                out["ok"] = False
                out["problems"].append(f"{p}: {k} differs ({cur.get(k)} vs {ref.get(k)})")
        for k in ("metadata_row", "refl_ids"):
            if not np.array_equal(cur[k], ref[k]):
                out["ok"] = False
                out["problems"].append(f"{p}: {k} array differs")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a1 = sub.add_parser("audit-old")
    a1.add_argument("--npz", required=True, type=Path)
    a1.add_argument("--chunk-dir", required=True, type=Path)
    a1.add_argument("--json", type=Path)
    a2 = sub.add_parser("compare")
    a2.add_argument("npz", nargs="+", type=Path)
    a2.add_argument("--json", type=Path)
    a = ap.parse_args(argv)

    res = audit_old(a.npz, a.chunk_dir) if a.cmd == "audit-old" else compare(a.npz)
    txt = json.dumps(res, indent=2)
    print(txt)
    if a.json:
        if a.json.exists():
            print(f"ERROR: {a.json} exists (refusing to overwrite)")
            return 1
        a.json.write_text(txt)
    if a.cmd == "compare" and len(a.npz) < 2:
        print("NOTE: compare needs >= 2 files to be meaningful")
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
