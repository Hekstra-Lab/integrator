"""Bijvoet differences of merged MTZs against an anomalous Fcalc from a reference model, by resolution shell.

`merged` computes F(+h) and F(-h) from the reference model's atoms with f0 (IT92), f' and f'' (Cromer-Liberman
at --wavelength) and each atom's isotropic B, summed directly over the space group's operators,

    F(h) = sum_ops sum_atoms occ (f0(s) + f' + i f'') exp(-B s^2) exp(2 pi i h . (R x + t)),   s = 1/(2d),

so DANO_calc = |F(h)| - |F(-h)| depends on neither merge. Bulk solvent is left out: it has no f'' and enters
DANO_calc only through |F|. For each MTZ (label=path) and each shell of equal acentric-pair count over the
reflections every MTZ shares, it writes:

    cc_dano        CC(DANO_obs, DANO_calc)
    slope_dano     least-squares slope of DANO_obs on DANO_calc
    dano_over_f    mean |DANO_obs| / mean F_obs
    calc_over_f    mean |DANO_calc| / mean |F_calc|
    sd_resid_sig   sd(DANO_obs - slope DANO_calc) / median sigma(DANO)
    cc_f           CC(F_obs, |F_calc|) over all common reflections of the shell
    f_ratio        mean F_obs / mean |F_calc|

Usage (cluster, integrator-cuda-dev):

    python scripts/poly/anomalous_eda.py merged --pdb reference_data/9b7c.pdb --wavelength 1.1 \
        --mtz ours=<run>/merged_0.mtz careless=<config4>/_0.mtz --out anom_eda.csv
"""

import argparse
from pathlib import Path

import gemmi
import numpy as np
import polars as pl
import reciprocalspaceship as rs


def atoms_of(pdb: Path):
    """Non-hydrogen atoms: fractional xyz (n, 3), occupancy, B, element name."""
    st = gemmi.read_structure(str(pdb))
    st.setup_entities()
    st.remove_hydrogens()
    xyz, occ, b, el = [], [], [], []
    for ch in st[0]:
        for res in ch:
            for a in res:
                f = st.cell.fractionalize(a.pos)
                xyz.append((f.x, f.y, f.z))
                occ.append(a.occ)
                b.append(a.b_iso)
                el.append(a.element.name)
    return st, np.array(xyz), np.array(occ), np.array(b), np.array(el)


def fcalc_pm(hkl: np.ndarray, pdb: Path, wavelength: float, chunk: int = 512) -> tuple[np.ndarray, np.ndarray]:
    """Complex F(+h) and F(-h) for the (n, 3) integer `hkl`."""
    st, xyz, occ, b, el = atoms_of(pdb)
    ops = gemmi.SpaceGroup(st.spacegroup_hm).operations()
    energy = 12398.42 / wavelength
    cell = st.cell
    d = np.array([cell.calculate_d([int(h), int(k), int(l)]) for h, k, l in hkl])
    s2 = 1.0 / (4.0 * d**2)  # (sin theta / lambda)^2
    # per-element f0(s) + f' + i f'' on the reflection grid
    f_el = {}
    for e in np.unique(el):
        elem = gemmi.Element(e)
        fp, fpp = gemmi.cromer_liberman(z=elem.atomic_number, energy=energy)
        f0 = np.array([elem.it92.calculate_sf(float(x)) for x in s2])
        f_el[e] = (f0 + fp, fpp)
    out = {}
    for sign in (1, -1):
        H = sign * hkl.astype(float)
        F = np.zeros(len(hkl), dtype=np.complex128)
        for op in ops:
            R = np.array(op.rot, dtype=float) / op.DEN
            t = np.array(op.tran, dtype=float) / op.DEN
            X = xyz @ R.T + t  # (n_atoms, 3), symmetry-generated fractional positions
            for e, (fr, fi) in f_el.items():
                m = el == e
                Xe, oe, be = X[m], occ[m], b[m]
                for i0 in range(0, len(hkl), chunk):
                    sl = slice(i0, i0 + chunk)
                    ph = np.exp(2j * np.pi * (H[sl] @ Xe.T))  # (chunk, n_e)
                    dw = np.exp(-np.outer(s2[sl], be)) * oe  # (chunk, n_e)
                    F[sl] += (fr[sl] + 1j * fi) * (ph * dw).sum(1)
        out[sign] = F
    return out[1], out[-1]


def read_merged(path: Path, label: str) -> pl.DataFrame:
    # both writers put F(+) at the ASU index and F(-) at its Friedel mate; not re-mapped here, because
    # re-mapping an anomalous table can swap the mates
    df = rs.read_mtz(str(path)).reset_index()
    cols = {"F(+)": "Fp", "SigF(+)": "sFp", "F(-)": "Fm", "SigF(-)": "sFm"}
    return pl.DataFrame({"H": df["H"].to_numpy().astype(int), "K": df["K"].to_numpy().astype(int),
                         "L": df["L"].to_numpy().astype(int),
                         **{f"{v}_{label}": df[k].to_numpy().astype(float) for k, v in cols.items()}})


def merged(args) -> None:
    tabs = {}
    for spec in args.mtz:
        label, path = spec.split("=", 1)
        tabs[label] = read_merged(Path(path), label)
    j = None
    for t in tabs.values():
        j = t if j is None else j.join(t, on=["H", "K", "L"], how="inner")
    hkl = j.select("H", "K", "L").to_numpy()
    st = gemmi.read_structure(str(args.pdb))
    sg = gemmi.SpaceGroup(st.spacegroup_hm)
    centric = rs.utils.is_centric(hkl, sg)
    print(f"{j.height} reflections common to {list(tabs)}, {int((~centric).sum())} acentric")
    Fp, Fm = fcalc_pm(hkl, args.pdb, args.wavelength)
    cell = st.cell
    d = np.array([cell.calculate_d([int(h), int(k), int(l)]) for h, k, l in hkl])
    j = j.with_columns(d=pl.Series(d), centric=pl.Series(centric), Fc=pl.Series(np.abs(Fp)),
                       dano_c=pl.Series(np.abs(Fp) - np.abs(Fm)))
    acen = j.filter(~pl.col("centric")).sort("d", descending=True)
    edges = np.quantile(acen["d"].to_numpy(), np.linspace(1, 0, args.n_shells + 1))
    edges[0], edges[-1] = np.inf, 0.0
    rows = []
    for k in range(args.n_shells):
        hi, lo = edges[k], edges[k + 1]
        a = acen.filter((pl.col("d") <= hi) & (pl.col("d") > lo))
        allr = j.filter((pl.col("d") <= hi) & (pl.col("d") > lo))
        dc = a["dano_c"].to_numpy()
        for label in tabs:
            fp, fm = a[f"Fp_{label}"].to_numpy(), a[f"Fm_{label}"].to_numpy()
            sp, sm = a[f"sFp_{label}"].to_numpy(), a[f"sFm_{label}"].to_numpy()
            ok = np.isfinite(fp) & np.isfinite(fm) & np.isfinite(sp) & np.isfinite(sm)
            do, dcc, sig = (fp - fm)[ok], dc[ok], np.hypot(sp, sm)[ok]
            slope = float((do * dcc).sum() / (dcc * dcc).sum())
            fo_all = allr[f"Fp_{label}"].to_numpy()
            fc_all = allr["Fc"].to_numpy()
            m = np.isfinite(fo_all)
            rows.append({"method": label, "shell": k, "d_hi": float(a["d"].max()), "d_lo": float(a["d"].min()),
                         "n_pairs": int(ok.sum()),
                         "cc_dano": float(np.corrcoef(do, dcc)[0, 1]), "slope_dano": slope,
                         "dano_over_f": float(np.abs(do).mean() / np.nanmean(np.r_[fp[ok], fm[ok]])),
                         "calc_over_f": float(np.abs(dcc).mean() / a["Fc"].to_numpy()[ok].mean()),
                         "sd_resid_sig": float(np.std(do - slope * dcc) / np.median(sig)),
                         "cc_f": float(np.corrcoef(fo_all[m], fc_all[m])[0, 1]),
                         "f_ratio": float(fo_all[m].mean() / fc_all[m].mean())})
    # all shells together
    for label in tabs:
        fp, fm = acen[f"Fp_{label}"].to_numpy(), acen[f"Fm_{label}"].to_numpy()
        ok = np.isfinite(fp) & np.isfinite(fm)
        rows.append({"method": label, "shell": -1, "d_hi": float(acen["d"].max()), "d_lo": float(acen["d"].min()),
                     "n_pairs": int(ok.sum()),
                     "cc_dano": float(np.corrcoef((fp - fm)[ok], acen["dano_c"].to_numpy()[ok])[0, 1])})
    out = pl.DataFrame(rows)
    with pl.Config(tbl_rows=200, tbl_cols=20, float_precision=4, tbl_width_chars=200):
        print(out)
    if args.out:
        out.write_csv(args.out)
        print(f"wrote {args.out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("merged", help="merged Bijvoet differences against the reference model's anomalous Fcalc")
    m.add_argument("--pdb", type=Path, required=True)
    m.add_argument("--wavelength", type=float, default=1.1)
    m.add_argument("--mtz", nargs="+", required=True, help="label=path, F(+)/SigF(+)/F(-)/SigF(-) columns")
    m.add_argument("--n-shells", type=int, default=10)
    m.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    {"merged": merged}[args.cmd](args)


if __name__ == "__main__":
    main()
