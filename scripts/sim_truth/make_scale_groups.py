"""A shoebox set with serial-like scale errors: low multiplicity, and an unknown scale per group of ~30 spots.

From a merge-ready shoebox directory (asu_id, nonanom_id in the metadata) this writes a
new directory in which

1. observations are dropped at random so that each Friedel-separate reflection keeps at
   least one and the mean multiplicity is `--multiplicity`;
2. each image's kept observations are split at random into groups of `--group-size`
   (`scale_group` in the metadata, numbered across the dataset);
3. each group draws a keep-probability p_g with log p_g ~ U(log `--min-scale`, 0)
   (`true_group_scale`), and every pixel count of its shoeboxes is thinned to
   Binomial(c, p_g).

Thinning is exact only for counts that are integer photons with no read noise or
offset (the paper_full datsimx rows: gain 1, readout 0, adc 0): Binomial thinning of a
Poisson(mu) count is Poisson(p mu), so the result is the data a p_g-times weaker
exposure would have given, signal and background alike. The script refuses non-integer
counts. A group of ~30 spots then has one unknown scale, as a still with ~30 spots has
in serial crystallography, while the reflections keep the coverage of the full rotation;
partiality of stills is not reproduced. Neighbouring shoeboxes in different groups thin
their shared pixels independently.

asu_id, the reflection table (`asu_id_to_hkl.pt`, `hkl_meta.pt`) and n_hkl are those of
the source, so a config differs from the source's only in data_dir.

    python scripts/sim_truth/make_scale_groups.py \\
        --src $PF/mos005/shoeboxes/pc_m0_default_25_merge \\
        --out $PF/mos005/shoeboxes/pc_m0_default_25_merge_g30_m2 --multiplicity 2
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np
import yaml

PER_ROW_FILES = ("group_labels_30.npy",)  # concentration.npy is recomputed
COPY_FILES = ("asu_id_to_hkl.pt", "hkl_meta.pt", "crystal.yaml", "crystal_models.npz", "physics.yaml")


def choose_observations(asu_id: np.ndarray, multiplicity: float, rng: np.random.Generator) -> np.ndarray:
    """Sorted row indices: one random observation per reflection, the rest kept with one probability."""
    n, ids = len(asu_id), np.unique(asu_id)
    if multiplicity < 1:
        raise ValueError("multiplicity must be at least 1")
    order = rng.permutation(n)
    first = np.zeros(n, dtype=bool)
    _, idx = np.unique(asu_id[order], return_index=True)
    first[order[idx]] = True
    q = (multiplicity - 1.0) * len(ids) / max(n - len(ids), 1)
    if q > 1:
        raise ValueError(f"multiplicity {multiplicity} exceeds the source's {n / len(ids):.2f}")
    keep = first | (rng.random(n) < q)
    return np.nonzero(keep)[0]


def assign_groups(image_num: np.ndarray, group_size: int, rng: np.random.Generator) -> np.ndarray:
    """Group index per row: each image's rows in random order, cut into runs of `group_size`."""
    group = np.empty(len(image_num), dtype=np.int64)
    nxt = 0
    for img in np.unique(image_num):
        rows = np.nonzero(image_num == img)[0]
        rows = rows[rng.permutation(len(rows))]
        n_g = max(int(round(len(rows) / group_size)), 1)
        group[rows] = nxt + (np.arange(len(rows)) % n_g)
        nxt += n_g
    return group


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--multiplicity", type=float, required=True,
                    help="mean observations per Friedel-separate reflection after dropping")
    ap.add_argument("--group-size", type=int, default=30)
    ap.add_argument("--min-scale", type=float, default=0.25, help="log p_g ~ U(log min_scale, 0)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    from integrator.cli.make_shoeboxes import _save_concentration_from_memmap, _stats_from_memmap

    rng = np.random.default_rng(a.seed)
    meta = np.load(a.src / "metadata.npy", allow_pickle=True).item()
    meta = {k: np.asarray(v.numpy() if hasattr(v, "numpy") else v) for k, v in meta.items()}
    if "asu_id" not in meta:
        raise SystemExit(f"{a.src}: metadata has no asu_id; run prepare_asu_ids.py and add_friedel_metadata.py")
    rows = choose_observations(meta["asu_id"].astype(np.int64), a.multiplicity, rng)
    group = assign_groups(np.rint(meta["image_num"][rows]).astype(np.int64), a.group_size, rng)
    n_groups = int(group.max()) + 1
    p_g = np.exp(rng.uniform(np.log(a.min_scale), 0.0, n_groups))

    counts = np.load(a.src / "counts.npy", mmap_mode="r")
    masks = np.load(a.src / "masks.npy", mmap_mode="r")
    a.out.mkdir(parents=True, exist_ok=True)
    out_c = np.lib.format.open_memmap(a.out / "counts.npy", mode="w+", dtype=counts.dtype,
                                      shape=(len(rows),) + counts.shape[1:])
    chunk = 20000
    for s in range(0, len(rows), chunk):
        c = np.asarray(counts[rows[s:s + chunk]], dtype=np.float64)
        finite = np.isfinite(c)
        if not np.all(c[finite] == np.round(c[finite])) or (c[finite] < 0).any():
            raise SystemExit("counts are not non-negative integers: binomial thinning would not be exact")
        p = p_g[group[s:s + chunk]].reshape((-1,) + (1,) * (c.ndim - 1))
        thinned = rng.binomial(np.where(finite, c, 0).astype(np.int64), np.broadcast_to(p, c.shape))
        out_c[s:s + chunk] = np.where(finite, thinned, c).astype(counts.dtype)
    out_c.flush()
    del out_c
    np.save(a.out / "masks.npy", np.asarray(masks[rows]))

    new_meta = {k: v[rows] for k, v in meta.items()}
    new_meta["scale_group"] = group
    new_meta["true_group_scale"] = p_g[group].astype(np.float32)
    np.save(a.out / "metadata.npy", new_meta, allow_pickle=True)
    for f in PER_ROW_FILES:
        if (a.src / f).exists():
            np.save(a.out / f, np.load(a.src / f)[rows])
    for f in COPY_FILES:
        if (a.src / f).exists():
            shutil.copy2((a.src / f).resolve(), a.out / f)
    _save_concentration_from_memmap(a.out / "counts.npy", a.out)

    spec = yaml.safe_load((a.src / "dataset.yaml").read_text())
    spec["n_reflections"] = int(len(rows))
    spec["stats"] = _stats_from_memmap(a.out / "counts.npy", a.out / "masks.npy")
    spec["scale_groups"] = {"source": str(a.src), "multiplicity": a.multiplicity, "group_size": a.group_size,
                            "min_scale": a.min_scale, "seed": a.seed, "n_groups": n_groups}
    (a.out / "dataset.yaml").write_text(yaml.safe_dump(spec, sort_keys=False))

    n_refl = len(np.unique(new_meta["asu_id"]))
    per_group = np.bincount(group)
    print(f"{len(rows):,} observations of {n_refl:,} reflections (multiplicity {len(rows) / n_refl:.2f}); "
          f"{n_groups:,} groups, {per_group.mean():.1f} spots per group (min {per_group.min()}, "
          f"max {per_group.max()}); sd(log p_g) {np.log(p_g).std():.3f}")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
