"""Add each Laue observation's overlapping harmonic orders to a metadata file, for the harmonic merge and the drop option.

An observation indexed n*h0 (n = gcd of its indices) at wavelength lam lies on the same diffracted ray as every
order m*h0, which diffracts at lam*n/m with d*n/m.  Order m adds photons to the same spot when lam*n/m lies in the
spectrum's band [lambda_min, lambda_max] and d*n/m >= dmin.  The reflection list has one row per spot, so those
photons are already in the row's counts and the other orders are not rows of their own on that image.

Written per row, in the input's row order (so it stays aligned through the loader's filters):

    n_harmonics              1 + the number of other in-band orders (the loader's existing column name)
    harmonic_asu_id_k        k = 1..K: asu_id of the k-th other order, -1 where there is none; an order whose
                             reflection is never observed as a row of its own gets a new id from n_hkl upward
    harmonic_wavelength_k    lam * n / m, 0 where there is none
    harmonic_d_k             d * n / m, 0 where there is none
    harmonic_group_id        connected component of nonanom_id under "shares a spot with": every order of every
                             spot of a group lands in one batch when the loader sets group_by_key to it

The other orders share the observation's Friedel sense and symmetry operator (they are positive multiples of the
same vector) and its centricity (a multiple of a centric index is centric).

    python scripts/poly/add_harmonic_orders.py <data_dir> "P 43 21 2" --ref metadata_merge.pt \
        --out metadata_merge_harmonic.pt [--lambda-min 0.96 --lambda-max 1.26 --dmin 1.81]
    python scripts/poly/add_harmonic_orders.py <sim merge dir> "P 21 21 21" --ref metadata.npy \
        --out metadata_merge_harmonic.pt --asu-key canonical --lambda-min 1.02 --lambda-max 1.18

Also writes --table-out (default asu_id_to_hkl_harmonic.pt): asu_id_to_hkl.pt with a row per new id, its anomalous
canonical index (the convention of the existing table), for integrator.args.asu_id_to_hkl_path.
The band defaults to dataset.yaml's crystal.lambda_min/lambda_max and dmin to the smallest d in the file.
Prints the n_hkl a config must carry when new ids were needed.
"""

import argparse
from pathlib import Path

import gemmi
import numpy as np
import reciprocalspaceship as rs
import torch

from integrator.io import load_data, read_dataset_spec, save_data
from integrator.utils.asu import canonical_hkl


def other_orders(hkl: np.ndarray, lam: np.ndarray, d: np.ndarray, lmin: float, lmax: float, dmin: float):
    """Per row, the in-band orders m != n of its ray: (row, m, n) triples."""
    n = np.gcd(np.gcd(np.abs(hkl[:, 0]), np.abs(hkl[:, 1])), np.abs(hkl[:, 2]))
    n = np.maximum(n, 1)
    # m must satisfy lmin <= lam n / m <= lmax and d n / m >= dmin
    m_lo = np.ceil(lam * n / lmax - 1e-9).astype(np.int64)
    m_hi = np.floor(np.minimum(lam * n / lmin, d * n / dmin) + 1e-9).astype(np.int64)
    rows, ms = [], []
    for m in range(1, int(m_hi.max(initial=1)) + 1):
        sel = np.flatnonzero((m >= m_lo) & (m <= m_hi) & (m != n))
        rows.append(sel)
        ms.append(np.full(sel.size, m))
    rows, ms = np.concatenate(rows), np.concatenate(ms)
    order = np.lexsort((ms, rows))
    return rows[order], ms[order], n


def components(edges_a: np.ndarray, edges_b: np.ndarray, n_nodes: int) -> np.ndarray:
    """Connected-component label per node (union-find with path halving), relabelled 0..C-1."""
    parent = np.arange(n_nodes)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in zip(edges_a.tolist(), edges_b.tolist()):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    roots = np.array([find(i) for i in range(n_nodes)])
    return np.unique(roots, return_inverse=True)[1]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("data_dir", type=Path)
    ap.add_argument("space_group")
    ap.add_argument("--ref", default="metadata_merge.pt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--table-out", default="asu_id_to_hkl_harmonic.pt")
    ap.add_argument("--table-only", action="store_true", help="write only the table, leaving --out as it is")
    ap.add_argument("--lambda-min", type=float, default=None)
    ap.add_argument("--lambda-max", type=float, default=None)
    ap.add_argument("--dmin", type=float, default=None)
    ap.add_argument("--keep-absent", action="store_true",
                    help="keep orders whose index is systematically absent (the behaviour before this option; "
                         "they diffract nothing, so the merge would split signal into them)")
    ap.add_argument("--asu-key", choices=["isym", "canonical"], default="isym",
                    help="how the file's asu_id was made: isym, the pooled ASU index plus the symmetry operator's "
                         "parity (hewl_1118; centric (+) and (-) apart); canonical, canonical_hkl(anomalous=True) "
                         "(prepare_asu_ids.py --anomalous, the DHFR simulations; centric (+) and (-) one id)")
    a = ap.parse_args()

    out_path = a.data_dir / a.out
    if out_path.exists() and not a.table_only:
        raise FileExistsError(f"{out_path} exists; choose another --out")
    spec = read_dataset_spec(str(a.data_dir)) or {}
    crystal = spec.get("crystal") or {}
    lmin = a.lambda_min if a.lambda_min is not None else crystal["lambda_min"]
    lmax = a.lambda_max if a.lambda_max is not None else crystal["lambda_max"]
    ref = load_data(str(a.data_dir / a.ref))

    def arr(k, dtype):
        v = ref[k]
        return (v.numpy() if torch.is_tensor(v) else np.asarray(v)).astype(dtype)

    hkl = np.rint(np.stack([arr("H", float), arr("K", float), arr("L", float)], 1)).astype(np.int64)
    lam, d = arr("wavelength", float), arr("d", float)
    asu, nonanom = arr("asu_id", np.int64), arr("nonanom_id", np.int64)
    dmin = a.dmin if a.dmin is not None else float(d.min())
    sg = gemmi.SpaceGroup(a.space_group)
    print(f"band [{lmin:.4f}, {lmax:.4f}] A, dmin {dmin:.4f} A, {len(hkl)} rows", flush=True)

    # With --asu-key isym, asu_id is the pooled ASU index plus the parity of the symmetry operator that maps an index
    # into the ASU, which keeps (+) and (-) apart for centric reflections too; with --asu-key canonical it is
    # canonical_hkl(anomalous=True), which does not. nonanom_id is the pooled index. Both lookups are read off the rows
    # and checked to be one-to-one.
    def pack(h):
        h = h.astype(np.int64) + 512
        return (h[:, 0] * 1024 + h[:, 1]) * 1024 + h[:, 2]

    def keys(hk, anomalous):
        hk = np.asarray(hk, dtype=np.int32)
        if anomalous and a.asu_key == "canonical":
            return pack(canonical_hkl(hk, sg, anomalous=True))
        asu_hkl, isym = rs.utils.hkl_to_asu(hk, sg)
        k = pack(asu_hkl)
        return (k * 2 + isym % 2) if anomalous else k

    def lookup(ids, anomalous):
        pairs = np.unique(np.stack([keys(hkl, anomalous), ids], 1), axis=0)
        if len(np.unique(pairs[:, 0])) != len(pairs) or len(np.unique(pairs[:, 1])) != len(pairs):
            raise ValueError(f"{'asu_id' if anomalous else 'nonanom_id'} is not a function of the ASU index "
                             f"{'and symmetry parity ' if anomalous else ''}one-to-one")
        return dict(zip(pairs[:, 0].tolist(), pairs[:, 1].tolist()))

    asu_of, nonanom_of = lookup(asu, True), lookup(nonanom, False)

    rows, ms, n = other_orders(hkl, lam, d, lmin, lmax, dmin)
    h0 = hkl[rows] // n[rows, None]
    ohkl = h0 * ms[:, None]
    if not a.keep_absent:  # a systematically absent order diffracts no photons
        ops = sg.operations()
        present = np.array([not ops.is_systematically_absent(h) for h in ohkl.tolist()], dtype=bool)
        print(f"orders systematically absent, dropped: {int((~present).sum())} of {len(rows)}", flush=True)
        rows, ms, ohkl = rows[present], ms[present], ohkl[present]
    print(f"rows with another in-band order: {np.unique(rows).size} ({np.unique(rows).size / len(hkl):.4%})", flush=True)

    def ids_for(hk, table, anomalous, start):
        """Existing id per row of hk, or a new one from start; also the first row of each new id."""
        out, new, first = np.empty(len(hk), np.int64), {}, []
        for i, k in enumerate(keys(hk, anomalous).tolist()):
            if k in table:
                out[i] = table[k]
            else:
                if k not in new:
                    new[k] = start + len(new)
                    first.append(i)
                out[i] = new[k]
        return out, np.asarray(first, np.int64)

    n_hkl_in = int(asu.max()) + 1
    o_asu, first_new = ids_for(ohkl, asu_of, True, n_hkl_in)
    n_new = len(first_new)
    o_nonanom, _ = ids_for(ohkl, nonanom_of, False, int(nonanom.max()) + 1)
    print(f"orders {len(rows)}: {n_new} reflections never observed as a row (new asu ids "
          f"{n_hkl_in}..{n_hkl_in + n_new - 1})", flush=True)

    k_max = int(np.bincount(rows).max(initial=0))
    slot = np.zeros(len(rows), np.int64)
    if len(rows):
        starts = np.r_[0, np.flatnonzero(np.diff(rows)) + 1]
        slot = np.arange(len(rows)) - np.repeat(starts, np.diff(np.r_[starts, len(rows)]))
    n_harm = np.ones(len(hkl), np.int64)
    np.add.at(n_harm, rows, 1)
    ref["n_harmonics"] = torch.from_numpy(n_harm)
    for k in range(k_max):
        s = slot == k
        aid = np.full(len(hkl), -1, np.int64)
        wl = np.zeros(len(hkl), np.float32)
        dd = np.zeros(len(hkl), np.float32)
        aid[rows[s]] = o_asu[s]
        wl[rows[s]] = lam[rows[s]] * n[rows[s]] / ms[s]
        dd[rows[s]] = d[rows[s]] * n[rows[s]] / ms[s]
        ref[f"harmonic_asu_id_{k + 1}"] = torch.from_numpy(aid)
        ref[f"harmonic_wavelength_{k + 1}"] = torch.from_numpy(wl)
        ref[f"harmonic_d_{k + 1}"] = torch.from_numpy(dd)

    n_nodes = int(max(nonanom.max(), o_nonanom.max(initial=0))) + 1
    comp = components(nonanom[rows], o_nonanom, n_nodes)
    group = comp[nonanom]
    ref["harmonic_group_id"] = torch.from_numpy(group.astype(np.int64))
    sizes = np.bincount(np.unique(np.stack([group, nonanom], 1), axis=0)[:, 0])
    print(f"orders per row: up to {k_max}; harmonic groups {sizes.size} from {np.unique(nonanom).size} nonanom ids, "
          f"largest {sizes.max()} ids, {int((sizes > 1).sum())} with more than one", flush=True)
    if not a.table_only:
        save_data(ref, str(out_path))
    print(f"wrote {out_path}; a config using the harmonic orders needs n_hkl >= {n_hkl_in + n_new}")

    # the id -> Miller index table the merged exports read, extended by the new ids
    table_path = a.data_dir / a.table_out
    if table_path.exists():
        raise FileExistsError(f"{table_path} exists; choose another --table-out")
    table = torch.load(a.data_dir / "asu_id_to_hkl.pt", weights_only=False)
    table = torch.as_tensor(table).long()
    if table.shape[0] != n_hkl_in:
        raise ValueError(f"asu_id_to_hkl.pt has {table.shape[0]} rows, the metadata {n_hkl_in} ids")
    if n_new:
        new_hkl = canonical_hkl(ohkl[first_new], sg, anomalous=True)
        table = torch.cat([table, torch.as_tensor(new_hkl, dtype=torch.long)])
    torch.save(table, table_path)
    print(f"wrote {table_path} ({table.shape[0]} rows); set integrator.args.asu_id_to_hkl_path to it")


if __name__ == "__main__":
    main()
