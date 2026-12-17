#!/usr/bin/env python
"""Read-only end-to-end spot check of MFX write-back placement.

Independent key: the Miller index stored in the written .refl row (comes from
the original CCTBX file) must equal the H,K,L that travelled with the model
prediction (chunk metadata == parquet H,K,L, checked at export), and the
row's intensity.sum.value must equal that prediction's qi_mean.

Step 1, integrator env (numpy, polars, yaml): sample predictions
  python spotcheck_writeback_hkl.py sample --chunk-dir $CHUNKS \
      --npz $RUN/predictions/preds_epoch_0024_exactid.npz \
      --n-chunks 20 --seed 0 --out /tmp/$USER/spot_test9.npz

Step 2, dials env: compare with written .refl files (new and/or old dir)
  dials.python spotcheck_writeback_hkl.py check --sample /tmp/$USER/spot_test9.npz \
      --wb-dir $RUN/predictions/mfx_refl_writeback_epoch_0024_exactid

Writes only --out in step 1. Exit 0 = all sampled rows match (step 2).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np


def sample(a) -> int:
    import polars as pl
    import yaml

    m = yaml.safe_load((a.chunk_dir / "manifest.yaml").read_text())
    dirs = sorted(e["dir"] for e in m["chunks"])  # predict order
    n_rows = {e["dir"]: int(e["n_rows"]) for e in m["chunks"]}
    starts, s = {}, 0
    for d in dirs:
        starts[d] = s
        s += n_rows[d]
    rng = np.random.default_rng(a.seed)
    pick = sorted(rng.choice(len(dirs), size=min(a.n_chunks, len(dirs)), replace=False))
    z = np.load(a.npz, allow_pickle=False)
    qi_mean, qi_var, rid_npz, mrow_npz = z["qi_mean"], z["qi_var"], z["refl_ids"], z["metadata_row"]
    out = {k: [] for k in ("source_refl", "reflection_id", "H", "K", "L", "qi_mean", "qi_var", "pred_row")}
    for i in pick:
        d = dirs[i]
        cd = a.chunk_dir / d
        with np.load(cd / "metadata.npz") as md:
            row_id, refl_ids = md["row_id"].astype(np.int64), md["refl_ids"].astype(np.int64)
            rr, H, K, L = (md[c] for c in ("reflection_id", "H", "K", "L"))
        src = pl.read_parquet(cd / "strings.parquet", columns=["source_refl"])["source_refl"].to_numpy()
        p = starts[d] + np.arange(len(row_id))
        assert np.array_equal(mrow_npz[p], row_id) and np.array_equal(rid_npz[p], refl_ids), f"npz/chunk mismatch {d}"
        out["source_refl"].append(src.astype(str))
        out["reflection_id"].append(np.asarray(rr).astype(np.int64))
        for c, v in (("H", H), ("K", K), ("L", L)):
            out[c].append(np.asarray(v).astype(np.int64))
        out["qi_mean"].append(qi_mean[p]); out["qi_var"].append(qi_var[p]); out["pred_row"].append(p)
    res = {k: np.concatenate(v) for k, v in out.items()}
    if a.out.exists():
        print(f"ERROR: {a.out} exists"); return 2
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, **res)
    print(f"sampled {len(res['pred_row']):,} predictions from {len(pick)} chunks, "
          f"{len(np.unique(res['source_refl'])):,} files -> {a.out}")
    return 0


def check(a) -> int:
    from dials.array_family import flex

    s = np.load(a.sample, allow_pickle=False)
    files = s["source_refl"]
    n = n_hkl_bad = n_i_bad = n_v_bad = n_missing = 0
    for f in np.unique(files):
        sel = np.flatnonzero(files == f)
        p = a.wb_dir / f
        if not p.exists():
            n_missing += len(sel); continue
        rt = flex.reflection_table.from_file(str(p))
        mi = np.rint(rt["miller_index"].as_vec3_double().as_numpy_array()).astype(np.int64)
        I = rt["intensity.sum.value"].as_numpy_array()
        V = rt["intensity.sum.variance"].as_numpy_array()
        rows = s["reflection_id"][sel]
        if rows.max() >= len(rt):
            n_missing += len(sel); continue
        hkl = np.stack([s["H"][sel], s["K"][sel], s["L"][sel]], axis=1)
        n += len(sel)
        n_hkl_bad += int((mi[rows] != hkl).any(axis=1).sum())
        n_i_bad += int((I[rows] != s["qi_mean"][sel]).sum())
        n_v_bad += int((V[rows] != np.clip(s["qi_var"][sel], a.variance_floor, None)).sum())
    print(f"wb-dir: {a.wb_dir}")
    print(f"rows checked {n:,}; missing/out-of-range {n_missing:,}")
    print(f"  miller_index != prediction H,K,L : {n_hkl_bad:,}")
    print(f"  intensity.sum.value != qi_mean    : {n_i_bad:,}  ({n_i_bad / max(n, 1):.1%})")
    print(f"  intensity.sum.variance != qi_var  : {n_v_bad:,}  ({n_v_bad / max(n, 1):.1%})")
    ok = n > 0 and n_missing == 0 and n_hkl_bad == 0 and n_i_bad == 0 and n_v_bad == 0
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s1 = sub.add_parser("sample")
    s1.add_argument("--chunk-dir", required=True, type=Path)
    s1.add_argument("--npz", required=True, type=Path)
    s1.add_argument("--n-chunks", type=int, default=20)
    s1.add_argument("--seed", type=int, default=0)
    s1.add_argument("--out", required=True, type=Path)
    s2 = sub.add_parser("check")
    s2.add_argument("--sample", required=True, type=Path)
    s2.add_argument("--wb-dir", required=True, type=Path)
    s2.add_argument("--variance-floor", type=float, default=1e-6)
    a = ap.parse_args(argv)
    return sample(a) if a.cmd == "sample" else check(a)


if __name__ == "__main__":
    sys.exit(main())
