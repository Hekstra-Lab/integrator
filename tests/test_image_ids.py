"""Regression tests for global image_id assignment (MFX image-ID collision fix).

Synthetic metadata from several runs whose per-run-local image_num values
collide. Read-only: writes only to pytest's tmp_path.

  - old merge rule (rank of image_num) collides            -> documented bug
  - new rule (sorted rank of source_refl) is unique/dense  -> fixed
  - assign_image_ids_from_source_refl == enumerate(sorted(set(...)))
  - validate_image_ids rejects every broken mapping
  - merge script: merge_metadata + full main() on tiny task dirs
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from integrator.cli.utils.image_ids import (
    ImageIdError,
    assign_image_ids_from_source_refl,
    validate_image_ids,
)

REPO = Path(__file__).resolve().parents[1]
MERGE_SCRIPT = (
    REPO / "workflows/mfx101555026/scripts/extraction/merge_allruns_024_rg101_shoebox_chunks.py"
)


def _load_merge_module():
    spec = importlib.util.spec_from_file_location("mfx_merge", MERGE_SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _task_metadata(frames, rows_per_frame=3):
    """One extraction task's metadata. frames = [(run, image_num), ...]."""
    src, expt, num = [], [], []
    for run, n in frames:
        for _ in range(rows_per_frame):
            src.append(f"r{run:04d}_idx-data_{n:05d}_integrated.refl")
            expt.append(f"r{run:04d}_idx-data_{n:05d}_integrated.expt")
            num.append(n)
    k = len(src)
    return {
        "source_refl": np.array(src, dtype=object),
        "source_expt": np.array(expt, dtype=object),
        "image_num": np.array(num, dtype=np.float32),  # as make_shoeboxes writes it
        "d": np.linspace(1.5, 3.0, k).astype(np.float32),
        # task-local image_id, restarts at 0 in every task (as written by each task)
        "image_id": np.unique(np.array(src, dtype=object), return_inverse=True)[1].astype(np.int64),
        "n_images": np.full(k, len(frames), dtype=np.int64),
        "refl_ids": np.arange(k, dtype=np.float32),
    }


# frames in three "tasks"; image_num 1418 / 6539 / 7 occur in several runs
TASKS = [
    [(271, 1418), (271, 1419), (269, 6539)],
    [(284, 1418), (280, 6539), (284, 7)],
    [(289, 7), (289, 1418), (269, 6540)],
]


def _old_merge_rule(image_num):
    """Pre-fix merge_allruns_024_rg101_shoebox_chunks.py lines 227-260."""
    image_num = np.asarray(image_num, dtype=np.int64)
    uniq = np.unique(image_num)
    m = {v: i for i, v in enumerate(uniq)}
    return np.array([m[v] for v in image_num], dtype=np.int64), len(uniq)


def test_old_rule_collides_new_rule_unique():
    metas = [_task_metadata(t) for t in TASKS]
    src = np.concatenate([m["source_refl"] for m in metas])
    num = np.concatenate([m["image_num"] for m in metas])
    n_frames = sum(len(t) for t in TASKS)  # 9 physical frames

    old_id, old_n = _old_merge_rule(num)
    assert old_n == 5 < n_frames  # 1418, 1419, 6539, 6540, 7
    with pytest.raises(ImageIdError, match="shared by several source_refl"):
        validate_image_ids(old_id, src, old_n, require_canonical=False)

    new_id, new_n, uniq = assign_image_ids_from_source_refl(src)
    assert new_n == n_frames
    assert np.array_equal(uniq[new_id], src)
    summary = validate_image_ids(new_id, src, new_n, frame_index=num)
    assert summary["n_images"] == n_frames and summary["image_id_max"] == n_frames - 1

    # e.g. r0271 and r0284 frame 1418: same old id, different new ids
    a = np.flatnonzero(src == "r0271_idx-data_01418_integrated.refl")[0]
    b = np.flatnonzero(src == "r0284_idx-data_01418_integrated.refl")[0]
    assert old_id[a] == old_id[b]
    assert new_id[a] != new_id[b]


def test_matches_reference_sorted_set_enumeration():
    rng = np.random.default_rng(0)
    names = [f"r{r:04d}_idx-data_{n:05d}_integrated.refl" for r in (269, 270, 289) for n in range(40)]
    src = np.array(rng.choice(names, size=2000), dtype=object)
    ref = {k: i for i, k in enumerate(sorted(set(src.tolist())))}
    expected = np.array([ref[s] for s in src], dtype=np.int64)
    got, n, _ = assign_image_ids_from_source_refl(src)
    assert n == len(ref)
    assert np.array_equal(got, expected)


def test_row_order_does_not_change_ids():
    metas = [_task_metadata(t) for t in TASKS]
    src = np.concatenate([m["source_refl"] for m in metas])
    perm = np.random.default_rng(1).permutation(len(src))
    ids, _, _ = assign_image_ids_from_source_refl(src)
    ids_p, _, _ = assign_image_ids_from_source_refl(src[perm])
    assert np.array_equal(ids[perm], ids_p)


@pytest.mark.parametrize(
    "case, match",
    [
        ("not_dense", "not dense"),
        ("split_source", "more than one image_id"),
        ("merged_ids", "shared by several source_refl"),
        ("bad_n_images", "n_images"),
        ("not_canonical", "canonical"),
        ("multi_frame_file", "more than one frame"),
        ("length", "length mismatch"),
        ("expected", "expected"),
    ],
)
def test_validation_rejects(case, match):
    src = np.array(["a.refl"] * 3 + ["b.refl"] * 2 + ["c.refl"] * 2, dtype=object)
    ids, n, _ = assign_image_ids_from_source_refl(src)  # [0,0,0,1,1,2,2]
    kw = {}
    nimg = n
    if case == "not_dense":
        ids = np.where(ids == 2, 5, ids)
    elif case == "split_source":
        ids = ids.copy()
        ids[0] = 1  # a.refl now has ids 1 and 0
    elif case == "merged_ids":
        ids = np.where(ids == 2, 1, ids)  # b and c share id 1
    elif case == "bad_n_images":
        nimg = n + 1
    elif case == "not_canonical":
        ids = np.array([2, 2, 2, 1, 1, 0, 0])
    elif case == "multi_frame_file":
        kw["frame_index"] = np.array([0, 0, 1, 5, 5, 6, 6])  # a.refl holds 2 frames
    elif case == "length":
        ids = ids[:-1]
    elif case == "expected":
        kw["expected_n_images"] = 4
    with pytest.raises(ImageIdError, match=match):
        validate_image_ids(ids, src, nimg, **kw)


def test_merge_metadata_preserves_columns_and_order():
    merge = _load_merge_module()
    metas = [_task_metadata(t) for t in TASKS]
    total = sum(len(m["source_refl"]) for m in metas)
    merged = merge.merge_metadata(metas, total)

    assert set(merged) == set(metas[0])  # no column added or dropped
    src = np.concatenate([m["source_refl"] for m in metas])
    assert np.array_equal(merged["source_refl"], src)  # row order kept
    assert np.array_equal(merged["source_expt"], np.concatenate([m["source_expt"] for m in metas]))
    assert np.array_equal(merged["d"], np.concatenate([m["d"] for m in metas]))
    assert merged["image_num"].dtype == np.int64
    assert np.array_equal(merged["refl_ids"], np.arange(total))
    validate_image_ids(merged["image_id"], merged["source_refl"], merged["n_images"],
                       frame_index=merged["image_num"], expected_n_images=9)
    # task-local input ids collided (each task restarts at 0); merged ids do not
    assert np.concatenate([m["image_id"] for m in metas]).max() == 2


def test_merge_main_end_to_end(tmp_path):
    merge = _load_merge_module()
    chunks = tmp_path / "chunks"
    rng = np.random.default_rng(2)
    # 11 tasks so lexicographic (chunk_0, chunk_10, chunk_1, chunk_2, ...) and
    # numeric orders differ ("chunk_10_..." sorts before "chunk_1_..." because "0" < "_")
    tasks = [[(269 + i, 1418)] for i in range(11)]
    for i, frames in enumerate(tasks):
        d = chunks / f"chunk_{i}_start_{i}_n_1"
        d.mkdir(parents=True)
        md = _task_metadata(frames, rows_per_frame=2)
        np.save(d / "counts.npy", rng.random((2, 625)).astype(np.float32))
        np.save(d / "masks.npy", np.ones((2, 625), bool))
        np.save(d / "metadata.npy", md)

    out = tmp_path / "merged"
    merge.main(["--chunks-dir", str(chunks), "--out-dir", str(out), "--chunk-order",
                "lexicographic", "--expected-tasks", "11", "--expected-n-images", "11"])
    md = np.load(out / "metadata.npy", allow_pickle=True).item()
    assert md["n_images"][0] == 11 and len(np.unique(md["image_id"])) == 11
    assert md["source_refl"][2].startswith("r0279")  # chunk_10 right after chunk_0
    assert md["source_refl"][4].startswith("r0270")  # then chunk_1
    validate_image_ids(md["image_id"], md["source_refl"], md["n_images"], frame_index=md["image_num"])

    # refuses to overwrite
    with pytest.raises(SystemExit, match="REFUSING"):
        merge.main(["--chunks-dir", str(chunks), "--out-dir", str(out), "--chunk-order", "numeric",
                    "--expected-tasks", "11"])

    out2 = tmp_path / "merged_numeric"
    merge.main(["--chunks-dir", str(chunks), "--out-dir", str(out2), "--chunk-order", "numeric",
                "--expected-tasks", "11"])
    md2 = np.load(out2 / "metadata.npy", allow_pickle=True).item()
    assert md2["source_refl"][4].startswith("r0271")  # chunk_2
    # same frames -> same ids regardless of row order
    m1 = dict(zip(md["source_refl"], md["image_id"]))
    m2 = dict(zip(md2["source_refl"], md2["image_id"]))
    assert m1 == m2


def _load_add_image_id_metadata():
    """make_shoeboxes imports dials; extract just _add_image_id_metadata via ast."""
    import ast

    path = REPO / "src/integrator/cli/make_shoeboxes.py"
    fn = next(
        n for n in ast.parse(path.read_text()).body
        if isinstance(n, ast.FunctionDef) and n.name == "_add_image_id_metadata"
    )
    ns = {"np": np, "Path": Path}
    exec(compile(ast.Module([fn], []), str(path), "exec"), ns)
    return ns["_add_image_id_metadata"]


def test_make_shoeboxes_add_image_id_metadata(tmp_path):
    add = _load_add_image_id_metadata()
    metas = [_task_metadata(t) for t in TASKS]
    md = {k: np.concatenate([m[k] for m in metas]) for k in metas[0]}
    np.save(tmp_path / "m.npy", md)
    add(tmp_path / "m.npy")
    out = np.load(tmp_path / "m.npy", allow_pickle=True).item()
    ref = {k: i for i, k in enumerate(sorted(set(md["source_refl"].tolist())))}
    assert out["image_id"].tolist() == [ref[s] for s in md["source_refl"]]  # pre-fix rule
    assert (out["n_images"] == 9).all() and out["image_id"].dtype == np.int64
    assert set(out) == set(md)

    # --mfx-combined style: one source_refl holding several frames -> raise
    np.save(tmp_path / "c.npy", {"source_refl": np.array(["combined.refl"] * 3, dtype=object),
                                 "image_num": np.array([1, 2, 2], np.float32)})
    with pytest.raises(ImageIdError, match="more than one frame"):
        add(tmp_path / "c.npy")

    # non-MFX fallback (no source_refl) unchanged
    np.save(tmp_path / "f.npy", {"image_num": np.array([5, 3, 5, 9])})
    add(tmp_path / "f.npy")
    assert np.load(tmp_path / "f.npy", allow_pickle=True).item()["image_id"].tolist() == [1, 0, 1, 2]


def _load_script(name):
    p = REPO / "workflows/mfx101555026/scripts/imageid_fix" / name
    spec = importlib.util.spec_from_file_location(p.stem, p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_repair_and_validator_scripts(tmp_path):
    pytest.importorskip("pandas")
    pytest.importorskip("pyarrow")
    import pandas as pd

    recompute = _load_script("recompute_image_ids.py")
    validator = _load_script("validate_image_ids_dataset.py")

    # old-style merged dir with the colliding image_num-rank image_id
    metas = [_task_metadata(t) for t in TASKS]
    md = {k: np.concatenate([m[k] for m in metas]) for k in metas[0]}
    md["wavelength"] = np.full(len(md["d"]), 1.27, np.float32)
    md["image_id"], n_old = _old_merge_rule(md["image_num"])
    md["n_images"] = np.full(len(md["d"]), n_old, np.int64)
    old = tmp_path / "old"
    old.mkdir()
    np.save(old / "metadata.npy", md)
    (old / "dataset.yaml").write_text("n_reflections: 27\n")
    np.save(old / "counts.npy", np.zeros((27, 4), np.float32))
    np.save(old / "masks.npy", np.ones((27, 4), bool))

    with pytest.raises(SystemExit) as e:
        validator.main(["--data-dir", str(old)])
    assert e.value.code == 1  # collision detected

    new = tmp_path / "new"
    recompute.main(["--src-dir", str(old), "--out-dir", str(new), "--expected-n-images", "9"])
    assert (new / "counts.npy").is_symlink()
    nm = np.load(new / "metadata.npy", allow_pickle=True).item()
    assert list(nm) == list(md)
    assert np.array_equal(nm["source_refl"], md["source_refl"])
    with pytest.raises(SystemExit) as e:
        validator.main(["--data-dir", str(new), "--expected-n-images", "9"])
    assert e.value.code == 0
    with pytest.raises(SystemExit, match="REFUSING"):
        recompute.main(["--src-dir", str(old), "--out-dir", str(new)])

    # preprocess-style chunk dir built from the corrected metadata
    cdir = tmp_path / "chunks"
    for i, sl in enumerate([slice(0, 13), slice(13, 27)]):
        c = cdir / f"chunk_{i:05d}"
        c.mkdir(parents=True)
        np.savez(c / "metadata.npz", image_id=nm["image_id"][sl])
        pd.DataFrame({"source_refl": nm["source_refl"][sl].astype(str)}).to_parquet(c / "strings.parquet")
    (cdir / "manifest.yaml").write_text("n_images: 9\n")
    with pytest.raises(SystemExit) as e:
        validator.main(["--chunk-dir", str(cdir), "--image-id-map", str(new / "image_id_map.parquet"),
                        "--expected-n-images", "9", "--workers", "1"])
    assert e.value.code == 0
