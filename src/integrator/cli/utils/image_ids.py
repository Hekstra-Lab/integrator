"""Global image_id assignment and validation for shoebox metadata.

Pure numpy (pandas optional, only for speed). No dials / torch imports, so this
module can be used both from make_shoeboxes.py (cctbx env) and from workflow
merge / repair scripts and tests (integrator env).

Rule
----
    image_id = index of source_refl in sorted(set(source_refl))
    n_images = len(set(source_refl))

source_refl is the .refl filename of one physical detector frame
(e.g. ``r0269_idx-data_06539_integrated.refl``). It carries the run prefix, so
it is unique across runs. image_num / image_index (the .expt
``single_file_indices`` value) is PER-RUN-LOCAL: r0271 frame 1418 and r0284
frame 1418 are different images. Never use image_num to build a global ID.

The rule depends only on the SET of source_refl values, not on row order, so
the same frames always get the same IDs regardless of how extraction tasks
were ordered or merged.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "ImageIdError",
    "assign_image_ids_from_source_refl",
    "validate_image_ids",
]


class ImageIdError(ValueError):
    """Raised when image_id / source_refl / n_images are inconsistent."""


def _factorize(values) -> tuple[np.ndarray, np.ndarray]:
    """Return (codes, uniques) with codes[i] = index of values[i] in uniques.

    uniques are in order of first appearance. Uses pandas.factorize when
    available (fast on ~1e8 strings), otherwise a plain dict.
    """
    arr = np.asarray(values, dtype=object).ravel()
    try:
        import pandas as pd

        codes, uniques = pd.factorize(arr, sort=False)
        codes = np.asarray(codes, dtype=np.int64)
        uniques = np.asarray(uniques, dtype=object)
    except ImportError:  # pragma: no cover - pandas is a dependency
        lookup: dict = {}
        codes = np.empty(arr.shape[0], dtype=np.int64)
        for i, v in enumerate(arr):
            codes[i] = lookup.setdefault(v, len(lookup))
        uniques = np.empty(len(lookup), dtype=object)
        for v, j in lookup.items():
            uniques[j] = v
    if (codes < 0).any():
        raise ImageIdError("source_refl contains missing values (None/NaN)")
    return codes, uniques


def _check_source_refl_values(uniques: np.ndarray) -> None:
    bad = [u for u in uniques if not isinstance(u, str) or u == ""]
    if bad:
        raise ImageIdError(f"source_refl must be non-empty strings; got e.g. {bad[:3]!r}")


def assign_image_ids_from_source_refl(source_refl) -> tuple[np.ndarray, int, np.ndarray]:
    """Compute global image_id from source_refl.

    Returns
    -------
    image_id : int64 array, same length/order as source_refl
    n_images : number of unique source_refl values
    sorted_unique : object array; sorted_unique[image_id[i]] == source_refl[i]

    Identical to ``{k: i for i, k in enumerate(sorted(set(source_refl)))}``
    applied row-wise (Python string ordering).
    """
    codes, uniques = _factorize(source_refl)
    _check_source_refl_values(uniques)
    order = sorted(range(len(uniques)), key=lambda j: uniques[j])
    rank = np.empty(len(uniques), dtype=np.int64)
    rank[np.asarray(order, dtype=np.int64)] = np.arange(len(uniques), dtype=np.int64)
    sorted_unique = uniques[np.asarray(order, dtype=np.int64)] if len(order) else uniques
    image_id = rank[codes]
    return image_id, int(len(uniques)), sorted_unique


def validate_image_ids(
    image_id,
    source_refl,
    n_images=None,
    *,
    frame_index=None,
    require_canonical: bool = True,
    expected_n_images: int | None = None,
) -> dict:
    """Fail loudly unless image_id is a dense one-to-one map of source_refl.

    Checks (each raises ImageIdError):
      1. same length; image_id is integer-valued
      2. dense: set(image_id) == {0, ..., n - 1}
      3. rows with the same source_refl share one image_id
      4. each image_id has exactly one source_refl
      5. n_images (scalar or per-row array) == number of unique source_refl
      6. require_canonical: image_id == sorted-rank of source_refl (the rule
         in assign_image_ids_from_source_refl); guarantees reproducibility
      7. frame_index (e.g. image_num) given: each source_refl has exactly one
         frame_index value, i.e. one source_refl == one physical frame.
         Fails for --mfx-combined style files that hold many frames.
      8. expected_n_images given: n == expected_n_images

    Returns a summary dict.
    """
    ids = np.asarray(image_id)
    n_rows = ids.shape[0]
    codes, uniques = _factorize(source_refl)
    if codes.shape[0] != n_rows:
        raise ImageIdError(
            f"length mismatch: image_id {n_rows} rows, source_refl {codes.shape[0]} rows"
        )
    if n_rows == 0:
        raise ImageIdError("empty metadata")
    if ids.dtype.kind == "f":
        if not np.all(np.isfinite(ids)) or not np.all(ids == np.round(ids)):
            raise ImageIdError("image_id has non-integer values")
    elif ids.dtype.kind not in "iu":
        raise ImageIdError(f"image_id must be integer, got dtype {ids.dtype}")
    ids = ids.astype(np.int64)

    n_src = int(len(uniques))
    uniq_ids = np.unique(ids)
    n_ids = int(uniq_ids.size)

    # 2. dense
    if uniq_ids[0] != 0 or uniq_ids[-1] != n_ids - 1:
        raise ImageIdError(
            f"image_id not dense: {n_ids} distinct values in [{uniq_ids[0]}, {uniq_ids[-1]}]"
        )

    # 3. same source_refl -> one image_id
    # codes are 0..n_src-1 in order of first appearance -> first row of each
    _, first_row = np.unique(codes, return_index=True)
    id_of_code = ids[first_row]
    mismatch = ids != id_of_code[codes]
    if mismatch.any():
        r = int(np.flatnonzero(mismatch)[0])
        raise ImageIdError(
            f"source_refl {uniques[codes[r]]!r} maps to more than one image_id "
            f"(e.g. {id_of_code[codes[r]]} and {ids[r]}); {int(mismatch.sum())} rows affected"
        )

    # 4. each image_id -> one source_refl
    if n_ids != n_src:
        vals, cnt = np.unique(id_of_code, return_counts=True)
        dup = vals[cnt > 1]
        ex = dup[0] if dup.size else None
        ex_src = list(uniques[id_of_code == ex][:3]) if ex is not None else []
        raise ImageIdError(
            f"{n_src} unique source_refl but {n_ids} unique image_id; "
            f"{int(dup.size)} image_id(s) shared by several source_refl, "
            f"e.g. image_id {ex}: {ex_src}"
        )

    # 5. n_images
    if n_images is not None:
        nimg = np.asarray(n_images)
        if nimg.ndim == 0:
            nimg_vals = np.array([nimg])
        else:
            if nimg.shape[0] != n_rows:
                raise ImageIdError("n_images column length != number of rows")
            nimg_vals = np.unique(nimg)
        if nimg_vals.size != 1 or int(nimg_vals[0]) != n_src:
            raise ImageIdError(
                f"n_images {nimg_vals[:5].tolist()} != number of unique source_refl {n_src}"
            )

    # 6. canonical sorted rank
    if require_canonical:
        order = sorted(range(n_src), key=lambda j: uniques[j])
        rank = np.empty(n_src, dtype=np.int64)
        rank[np.asarray(order, dtype=np.int64)] = np.arange(n_src, dtype=np.int64)
        if not np.array_equal(id_of_code, rank):
            k = int(np.flatnonzero(id_of_code != rank)[0])
            raise ImageIdError(
                "image_id is one-to-one but not the canonical sorted(source_refl) rank: "
                f"{uniques[k]!r} has image_id {id_of_code[k]}, expected {rank[k]}"
            )

    # 7. one source_refl == one physical frame
    if frame_index is not None:
        fi = np.asarray(frame_index)
        if fi.shape[0] != n_rows:
            raise ImageIdError("frame_index length != number of rows")
        fi = fi.astype(np.float64)
        f0 = fi[first_row][codes]
        diff = ~((fi == f0) | (np.isnan(fi) & np.isnan(f0)))
        if diff.any():
            r = int(np.flatnonzero(diff)[0])
            n_bad = int(np.unique(codes[diff]).size)
            raise ImageIdError(
                f"source_refl {uniques[codes[r]]!r} contains more than one frame "
                f"(frame_index {f0[r]:g} and {fi[r]:g}); {n_bad} source_refl affected. "
                "source_refl does not identify a single physical frame here "
                "(e.g. --mfx-combined output); a per-frame key is required."
            )

    # 8. expected count
    if expected_n_images is not None and n_src != int(expected_n_images):
        raise ImageIdError(f"n_images {n_src} != expected {expected_n_images}")

    return {
        "n_rows": int(n_rows),
        "n_images": n_src,
        "image_id_min": int(uniq_ids[0]),
        "image_id_max": int(uniq_ids[-1]),
        "one_to_one": True,
        "dense": True,
        "canonical_sorted_rank": bool(require_canonical),
        "one_frame_per_source_refl": None if frame_index is None else True,
    }
