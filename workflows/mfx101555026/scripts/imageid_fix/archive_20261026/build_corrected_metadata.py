"""Build corrected metadata.npy (global image_id from source_refl) in NEW dir.

Reads OLD/metadata.npy read-only. Changes ONLY two columns:
    image_id  := rank of source_refl in sorted(unique(source_refl))   (global, all rows)
    n_images  := number of unique source_refl
This is exactly the mapping produced by the corrected
integrator.cli.make_shoeboxes._add_image_id_metadata (sorted(set(source_refl)) ->
enumerate), re-implemented vectorised here because make_shoeboxes imports dials,
which is not installed in the integrator env.  Equivalence is asserted below
(uniques strictly sorted and uniques[image_id] == source_refl for every row).

All other columns (incl. image_num, refl_ids, row order) are copied unchanged and
verified equal after reloading the written file.

NEW dir also receives:
    dataset.yaml            byte-identical copy of OLD/dataset.yaml
    counts.npy, masks.npy   SYMLINKS to OLD (read via np.load mmap_mode='r' only)
    group_labels_1.npy, concentration.npy  SYMLINKS (preprocess reads group_labels_1)
    image_id_map.parquet    one row per physical frame
    metadata_fix_report.json
"""

import json
import os
import shutil
import sys
import time

import numpy as np
import pandas as pd

from common import EXPECTED_FRAMES, EXPECTED_ROWS, NEW, OLD, OLD_N_IMAGES, sha256

T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)


def main():
    if NEW.exists():
        sys.exit(f"REFUSING: {NEW} already exists")
    old_meta_path = OLD / "metadata.npy"
    old_sha_before = sha256(old_meta_path)
    log("old metadata.npy sha256", old_sha_before)

    md = np.load(old_meta_path, allow_pickle=True).item()
    keys = list(md.keys())
    n = len(md["source_refl"])
    log("loaded", n, "rows,", len(keys), "columns")
    assert n == EXPECTED_ROWS, n
    for k in keys:
        assert len(md[k]) == n, (k, len(md[k]))

    src = md["source_refl"]
    old_id = np.asarray(md["image_id"], dtype=np.int64)
    image_num = np.asarray(md["image_num"], dtype=np.int64)
    assert all(isinstance(s, str) for s in src[:1000]), "source_refl not str"

    # ---- global mapping (hash factorize, then sort uniques -> sorted(set()) ranks)
    codes, uniq = pd.factorize(src, sort=False)
    assert (codes >= 0).all(), "NaN/None in source_refl"
    uniq = np.asarray(uniq, dtype=object)
    order = np.argsort(uniq, kind="stable")
    uniq_sorted = uniq[order]
    rank = np.empty(len(uniq), dtype=np.int64)
    rank[order] = np.arange(len(uniq), dtype=np.int64)
    new_id = rank[codes]
    n_frames = len(uniq_sorted)
    log("unique source_refl:", n_frames)

    # equivalence with _add_image_id_metadata: sorted, unique, inverse exact
    assert all(uniq_sorted[i] < uniq_sorted[i + 1] for i in range(n_frames - 1)), (
        "uniques not strictly sorted"
    )
    assert np.array_equal(uniq_sorted[new_id], src), "uniques[image_id] != source_refl"
    assert new_id.min() == 0 and new_id.max() == n_frames - 1
    assert len(np.unique(new_id)) == n_frames
    log("mapping == sorted(set(source_refl)) enumeration: OK")

    # ---- per-frame table + consistency checks
    df = pd.DataFrame(
        {
            "image_id": new_id,
            "old_image_id": old_id,
            "image_num": image_num,
            "source_expt": pd.Categorical(md["source_expt"]),
            "wavelength": md["wavelength"],
            "row": np.arange(n),
        }
    )
    g = df.groupby("image_id", sort=True)
    fr = pd.DataFrame(
        {
            "source_refl": uniq_sorted,
            "n_rows": g.size().values,
            "first_row": g["row"].min().values,
            "last_row": g["row"].max().values,
            "image_num_nuniq": g["image_num"].nunique().values,
            "image_num": g["image_num"].first().values,
            "old_image_id_nuniq": g["old_image_id"].nunique().values,
            "old_image_id": g["old_image_id"].first().values,
            "source_expt_nuniq": g["source_expt"].nunique().values,
            "source_expt": g["source_expt"].first().astype(str).values,
            "wavelength_nuniq": g["wavelength"].nunique().values,
        }
    )
    fr.insert(0, "image_id", np.arange(n_frames))
    fr["run"] = fr["source_refl"].str.slice(0, 5)
    fr["contiguous"] = (fr["last_row"] - fr["first_row"] + 1) == fr["n_rows"]
    # parse frame number from filename and compare with image_num
    fnum = fr["source_refl"].str.extract(r"_(\d+)_integrated\.refl$")[0].astype("Int64")
    expt_ok = fr["source_expt"].str.replace(".expt", "", regex=False) == fr[
        "source_refl"
    ].str.replace(".refl", "", regex=False)

    chk = {
        "n_rows": int(n),
        "n_columns": len(keys),
        "columns": keys,
        "old_unique_image_id": int(len(np.unique(old_id))),
        "old_n_images_stored": int(np.asarray(md["n_images"])[0]),
        "old_n_images_stored_constant": bool(
            (np.asarray(md["n_images"]) == np.asarray(md["n_images"])[0]).all()
        ),
        "new_unique_image_id": int(n_frames),
        "unique_source_refl": int(n_frames),
        "unique_source_expt": int(pd.Series(md["source_expt"]).nunique()),
        "source_refl_to_image_id_one_to_one": bool(len(np.unique(new_id)) == n_frames),
        "frames_with_single_image_num": int((fr.image_num_nuniq == 1).sum()),
        "frames_with_single_source_expt": int((fr.source_expt_nuniq == 1).sum()),
        "frames_source_expt_matches_refl_stem": int(expt_ok.sum()),
        "frames_single_wavelength": int((fr.wavelength_nuniq == 1).sum()),
        "frames_single_old_image_id": int((fr.old_image_id_nuniq == 1).sum()),
        "frames_rows_contiguous": int(fr.contiguous.sum()),
        "frames_filename_number_minus_image_num_unique": sorted(
            set((fnum - fr.image_num).dropna().astype(int).tolist())
        )[:20],
        "unique_(run,image_num)_pairs": int(
            fr[["run", "image_num"]].drop_duplicates().shape[0]
        ),
        "n_runs": int(fr.run.nunique()),
        "runs": sorted(fr.run.unique().tolist()),
        "old_image_id_is_rank_of_image_num": bool(
            np.array_equal(np.unique(image_num, return_inverse=True)[1].ravel(), old_id)
        ),
        "old_ids_with_collisions(>1 frame)": int(
            (fr.groupby("old_image_id").size() > 1).sum()
        ),
        "rows_per_frame_min_median_max": [
            int(fr.n_rows.min()),
            float(fr.n_rows.median()),
            int(fr.n_rows.max()),
        ],
    }
    for k, v in chk.items():
        if k != "columns":
            log(f"  {k}: {v}")
    assert chk["new_unique_image_id"] == EXPECTED_FRAMES
    assert chk["old_unique_image_id"] == OLD_N_IMAGES
    assert chk["frames_with_single_image_num"] == n_frames
    assert chk["frames_with_single_source_expt"] == n_frames
    assert chk["unique_(run,image_num)_pairs"] == n_frames

    # ---- write NEW dir
    NEW.mkdir(parents=True)
    out_md = {
        k: (
            new_id
            if k == "image_id"
            else np.full(n, n_frames, dtype=np.int64)
            if k == "n_images"
            else md[k]
        )
        for k in keys
    }
    assert (
        out_md["image_id"].dtype == old_id.dtype
        and out_md["n_images"].dtype == np.asarray(md["n_images"]).dtype
    )
    new_meta_path = NEW / "metadata.npy"
    log("writing", new_meta_path)
    np.save(new_meta_path, out_md)
    del out_md

    shutil.copy2(OLD / "dataset.yaml", NEW / "dataset.yaml")
    for f in ("counts.npy", "masks.npy", "group_labels_1.npy", "concentration.npy"):
        os.symlink(OLD / f, NEW / f)
    fr.to_parquet(NEW / "image_id_map.parquet", index=False)

    # ---- reload + verify alignment / unchanged columns
    log("reloading written metadata for verification")
    nm = np.load(new_meta_path, allow_pickle=True).item()
    assert list(nm.keys()) == keys, "column order changed"
    changed = []
    for k in keys:
        a, b = nm[k], md[k]
        assert len(a) == n
        if k in ("image_id", "n_images"):
            continue
        if a.dtype != b.dtype:
            changed.append(f"{k}: dtype {b.dtype}->{a.dtype}")
        elif a.dtype == object:
            if not np.array_equal(a, b):
                changed.append(k)
        elif not np.array_equal(a, b, equal_nan=a.dtype.kind == "f"):
            changed.append(k)
    assert not changed, f"columns changed: {changed}"
    assert np.array_equal(nm["image_id"], new_id)
    assert (nm["n_images"] == n_frames).all()
    assert np.array_equal(nm["image_num"], image_num)
    assert np.array_equal(nm["refl_ids"], md["refl_ids"])
    cnt = np.load(NEW / "counts.npy", mmap_mode="r")
    msk = np.load(NEW / "masks.npy", mmap_mode="r")
    assert cnt.shape[0] == msk.shape[0] == n, (cnt.shape, msk.shape)
    log("reload verification OK; counts", cnt.shape, "masks", msk.shape)

    old_sha_after = sha256(old_meta_path)
    new_sha = sha256(new_meta_path)
    rep = dict(
        chk,
        old_metadata=str(old_meta_path),
        old_metadata_sha256_before=old_sha_before,
        old_metadata_sha256_after=old_sha_after,
        old_metadata_size=os.path.getsize(old_meta_path),
        new_metadata=str(new_meta_path),
        new_metadata_sha256=new_sha,
        new_metadata_size=os.path.getsize(new_meta_path),
        unchanged_columns_verified=[
            k for k in keys if k not in ("image_id", "n_images")
        ],
        changed_columns=["image_id", "n_images"],
        counts_rows=int(cnt.shape[0]),
        masks_rows=int(msk.shape[0]),
        symlinks={
            f: os.readlink(NEW / f)
            for f in (
                "counts.npy",
                "masks.npy",
                "group_labels_1.npy",
                "concentration.npy",
            )
        },
        dataset_yaml_sha256_old=sha256(OLD / "dataset.yaml"),
        dataset_yaml_sha256_new=sha256(NEW / "dataset.yaml"),
        mapping_rule="image_id = index of source_refl in sorted(unique(source_refl)) over ALL rows "
        "(identical to make_shoeboxes._add_image_id_metadata at commit 50e2813)",
    )
    assert old_sha_before == old_sha_after
    (NEW / "metadata_fix_report.json").write_text(
        json.dumps(rep, indent=2, default=str)
    )
    log("DONE. new metadata sha256", new_sha)


if __name__ == "__main__":
    main()
