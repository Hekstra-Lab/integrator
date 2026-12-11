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

`obs` joins the rb export's per-observation table (`pred.py --write-merged-rb-obs`, refl_ids = row of the
loader's reference file) to careless's `<base>_predictions_0.mtz` on (image, ASU index, Friedel sign, laue.integrate's
I = careless's Iobs), as `scripts/sim_truth/score_merged_vs_truth.py` does, and writes:

  - the scale disagreement e = log s_ours - log Scale_careless: its rms, the part left after removing each
    Friedel-separate reflection's mean (the common mode I_h absorbs), the fraction of that part explained by
    wavelength, image, resolution and detector position, and the Friedel-mate difference of its reflection means,
    which is what a merge turns into a spurious Bijvoet difference (half of it in F);
  - the per-observation intensities J_ours against Iobs, and their ratio against wavelength and resolution;
  - a 2 x 2 factorial, {J_ours, Iobs} x {s_ours, Scale_careless}, each merged by the same inverse-variance mean
    on the Friedel-separate index and scored as CC(DANO_I, |F_calc(+)|^2 - |F_calc(-)|^2) by shell;
  - with --write-mtz <dir>, four merged MTZs for the refinement chain, <dir>/{j_ours,iobs}_0.mtz with our scale
    s_i and <dir>/{j_ours,iobs}_careless_scale_0.mtz with careless's Scale_i, y_i = (J_i or Iobs_i) / scale, over
    the same matched observations, each merged as the rb export merges (`integrator.cli.utils.merged_rb`: eta per
    shell, GLS on asu_id, F by French-Wilson), so they differ only in the intensity and the scale. --min-scale-frac f leaves out
    observations with s_i below f times the median, as pred.py --merged-rb-min-scale-frac does.

Usage (cluster, integrator-cuda-dev):

    python scripts/poly/anomalous_eda.py merged --pdb reference_data/9b7c.pdb --wavelength 1.1 \
        --mtz ours=<run>/merged_0.mtz careless=<config4>/_0.mtz --out anom_eda.csv
    python scripts/poly/anomalous_eda.py obs --pdb reference_data/9b7c.pdb --obs <epoch>/merged_rb.obs.csv \
        --reference <data_dir>/metadata_merge.pt --predictions <config4>/_predictions_0.mtz --out-prefix eda_ \
        [--write-mtz <dir> --min-scale-frac 0.01 [--extra-scale fit=scale_fit.csv]]
        [--write-matched matched.csv [--matched-only]]

then score each MTZ with OUT_BASE=<dir>/j_ours (or <dir>/iobs) STEPS=phenix,peaks sbatch scripts/poly/pipeline.slurm.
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
    if args.write_joined:
        j.write_csv(args.write_joined)
        print(f"wrote {args.write_joined}: {j.height} common reflections, F(+)/F(-) per MTZ beside Fc and dano_c")
    out = pl.DataFrame(rows)
    with pl.Config(tbl_rows=200, tbl_cols=20, float_precision=4, tbl_width_chars=200):
        print(out)
    if args.out:
        out.write_csv(args.out)
        print(f"wrote {args.out}")


def shells_by_count(d: np.ndarray, n: int) -> np.ndarray:
    edges = np.quantile(d, np.linspace(1, 0, n + 1))
    edges[0], edges[-1] = np.inf, 0.0
    return edges


def explained(e: np.ndarray, groups: np.ndarray) -> float:
    """Fraction of var(e) explained by the group means of `groups`."""
    _, inv = np.unique(groups, return_inverse=True)
    m = np.bincount(inv, weights=e) / np.bincount(inv)
    return float(1.0 - np.var(e - m[inv]) / np.var(e))


def group_mean(x: np.ndarray, g: np.ndarray, w: np.ndarray | None = None) -> np.ndarray:
    w = np.ones_like(x) if w is None else w
    return np.bincount(g, weights=w * x) / np.maximum(np.bincount(g, weights=w), 1e-300)


def obs(args) -> None:
    import torch

    t = pl.read_csv(args.obs)
    print(f"rb obs table: {t.height} rows, columns {t.columns}")
    ref = torch.load(args.reference, weights_only=False)
    keep = ["H", "K", "L", "image_num", "intensity.sum.value", "intensity.sum.variance", "xyzcal.px.0",
            "xyzcal.px.1", "nonanom_id"]
    md = pl.DataFrame({k.replace(".", "_"): ref[k].numpy() for k in keep}).with_row_index("refl_ids")
    md = md.with_columns(pl.col("refl_ids").cast(pl.Int64))
    t = t.with_columns(pl.col("refl_ids").cast(pl.Int64)).join(
        md.drop("H", "K", "L", "image_num"), on="refl_ids", how="inner")
    st = gemmi.read_structure(str(args.pdb))
    sg = gemmi.SpaceGroup(st.spacegroup_hm)
    hkl = t.select("H", "K", "L").to_numpy().astype(int)
    a_hkl, isym = rs.utils.hkl_to_asu(hkl, sg)
    t = t.with_columns(Ha=pl.Series(a_hkl[:, 0]), Ka=pl.Series(a_hkl[:, 1]), La=pl.Series(a_hkl[:, 2]),
                       sign=pl.Series(isym % 2), centric=pl.Series(rs.utils.is_centric(a_hkl, sg)),
                       img=pl.col("image_num").cast(pl.Int64))

    p = rs.read_mtz(str(args.predictions)).reset_index()
    ap, ip = rs.utils.hkl_to_asu(p[["H", "K", "L"]].to_numpy().astype(int), sg)
    # careless numbers the images it was given 0..n-1 in order; laue-dials' image numbers have gaps (hewl_1118:
    # 992 images over 0-999), so image_id is the RANK of our image number, and an offset matches only the images
    # before the first gap (13.7% of rows on hewl_1118). Map by rank when the counts agree, else try offsets.
    ours_imgs = np.unique(t["img"].to_numpy())
    cid = p["image_id"].to_numpy().astype(np.int64)
    candidates = {"rank": ours_imgs[cid]} if cid.max() + 1 == len(ours_imgs) else {}
    candidates.update({f"+{o}": cid + o for o in (0, 1)})
    best = None
    for off, img in candidates.items():
        P = pl.DataFrame({"img": img, "Ha": ap[:, 0], "Ka": ap[:, 1],
                          "La": ap[:, 2], "sign": ip % 2, "Iobs": p["Iobs"].to_numpy().astype(float),
                          "SigIobs": p["SigIobs"].to_numpy().astype(float), "Scale": p["Scale"].to_numpy().astype(float),
                          "pi": np.arange(len(p))})
        same = (pl.col("Iobs") - pl.col(args.match_column)).abs() <= 1e-4 * pl.col("Iobs").abs() + 1e-3
        ac = t.filter(~pl.col("centric")).join(P, on=["img", "Ha", "Ka", "La", "sign"]).filter(same)
        ce = t.filter(pl.col("centric")).join(P.drop("sign"), on=["img", "Ha", "Ka", "La"]).filter(same)
        j = pl.concat([ac, ce], how="diagonal_relaxed").unique("pi", keep="first").unique("refl_ids", keep="first")
        if best is None or j.height > best[1].height:
            best = (off, j)
    off, j = best
    print(f"careless predictions: {len(p)} rows; {j.height} matched one-to-one to the rb table (image map {off})")
    j = j.filter((pl.col("scale") > 0) & (pl.col("Scale") > 0))
    if args.write_matched is not None:
        extra = [c for c in ("Iobs", "SigIobs", "wavelength", "xyzcal_px_0", "xyzcal_px_1") if c in j.columns] \
            if args.matched_extra else []
        j.select("refl_ids", "asu_id", "nonanom_id", "sign", "centric", "d", "img", "scale", "Scale", "J", "v_stat",
                 "y", *extra).sort("refl_ids").write_csv(args.write_matched)
        print(f"wrote {args.write_matched}: {j.height} matched observations")
        if args.matched_only:
            return

    # ---- scale disagreement
    e = np.log(j["scale"].to_numpy()) - np.log(j["Scale"].to_numpy())
    e = e - e.mean()
    g = j["asu_id"].to_numpy().astype(np.int64)
    ec = e - group_mean(e, g)[g]
    lam = j["wavelength"].to_numpy()
    d = j["d"].to_numpy()
    x, y = j["xyzcal_px_0"].to_numpy(), j["xyzcal_px_1"].to_numpy()
    q = lambda v, n: np.digitize(v, np.quantile(v, np.linspace(0, 1, n + 1)[1:-1]))  # noqa: E731
    rows = [("rms e", float(np.sqrt(np.mean(e**2)))), ("rms e within reflection", float(np.sqrt(np.mean(ec**2)))),
            ("CC(log s_ours, log Scale)", float(np.corrcoef(np.log(j["scale"]), np.log(j["Scale"]))[0, 1]))]
    for name, grp in (("wavelength, 40 bins", q(lam, 40)), ("image", j["img"].to_numpy()),
                      ("d, 20 bins", q(d, 20)), ("x, y, 8 x 8", q(x, 8) * 8 + q(y, 8)),
                      ("image x wavelength 4", j["img"].to_numpy() * 4 + q(lam, 4))):
        rows.append((f"within-reflection e explained by {name}", explained(ec, grp)))
    # Friedel-mate difference of reflection-mean e, per acentric pooled pair
    a = j.filter(~pl.col("centric")).with_columns(e=pl.Series(e[~j["centric"].to_numpy()]))
    pm = (a.group_by("nonanom_id", "sign").agg(pl.col("e").mean(), pl.col("d").first())
          .pivot(on="sign", index=["nonanom_id", "d"], values="e").drop_nulls())
    de = (pm["1"] - pm["0"]).to_numpy()
    rows.append(("rms Friedel-mate difference of mean e (spurious dI/I)", float(np.sqrt(np.mean(de**2)))))
    sh = shells_by_count(pm["d"].to_numpy(), args.n_shells)
    for k in range(args.n_shells):
        m = (pm["d"].to_numpy() <= sh[k]) & (pm["d"].to_numpy() > sh[k + 1])
        rows.append((f"  shell {k} d {pm['d'].to_numpy()[m].max():.2f}-{pm['d'].to_numpy()[m].min():.2f}: rms "
                     f"Friedel-mate mean-e difference / 2 (spurious dF/F)", float(np.sqrt(np.mean(de[m] ** 2)) / 2)))

    # ---- per-observation intensities
    J, I = j["J"].to_numpy(), j["Iobs"].to_numpy()
    rows.append(("CC(J_ours, Iobs)", float(np.corrcoef(J, I)[0, 1])))
    rows.append(("CC(J_ours, Iobs), Iobs > 10 sigma", float(np.corrcoef(J[I > 10 * j["SigIobs"].to_numpy()],
                                                                       I[I > 10 * j["SigIobs"].to_numpy()])[0, 1])))
    bright = I > 10 * j["SigIobs"].to_numpy()
    lr = np.log(np.clip(J[bright], 1e-6, None) / I[bright])
    rows.append(("bright: log(J/Iobs) explained by wavelength 40 bins", explained(lr, q(lam[bright], 40))))
    rows.append(("bright: log(J/Iobs) explained by d 20 bins", explained(lr, q(d[bright], 20))))
    for k, v in rows:
        print(f"{k:90s} {v: .4f}")
    pl.DataFrame({"quantity": [r[0] for r in rows], "value": [r[1] for r in rows]}).write_csv(
        f"{args.out_prefix}scale_summary.csv")
    # profile of the scale disagreement and the intensity ratio over wavelength and d
    prof = []
    for name, v, nb in (("wavelength", lam, 20), ("d", d, 20)):
        b = q(v, nb)
        for k in range(nb):
            m = b == k
            mb = m & bright
            prof.append({"axis": name, "bin": k, "center": float(np.median(v[m])), "mean_e": float(e[m].mean()),
                         "rms_ec": float(np.sqrt(np.mean(ec[m] ** 2))),
                         "median_log_J_over_Iobs_bright": float(np.median(np.log(np.clip(J[mb], 1e-6, None) / I[mb])))
                         if mb.any() else float("nan")})
    with pl.Config(tbl_rows=100, float_precision=4):
        print(pl.DataFrame(prof))
    pl.DataFrame(prof).write_csv(f"{args.out_prefix}scale_profile.csv")

    # ---- 2 x 2 factorial merge, scored against the anomalous Fcalc
    var_J = j["v_stat"].to_numpy() * j["scale"].to_numpy() ** 2
    var_I = j["SigIobs"].to_numpy() ** 2
    keys = j.select("Ha", "Ka", "La", "sign").to_numpy()
    uk, gi = np.unique(keys, axis=0, return_inverse=True)
    gi = gi.reshape(-1)
    cen_k = rs.utils.is_centric(uk[:, :3], sg)
    acen_hkl = np.unique(uk[~cen_k, :3], axis=0)
    Fp, Fm = fcalc_pm(acen_hkl, args.pdb, args.wavelength)
    calc = pl.DataFrame({"Ha": acen_hkl[:, 0], "Ka": acen_hkl[:, 1], "La": acen_hkl[:, 2],
                         "dI_calc": np.abs(Fp) ** 2 - np.abs(Fm) ** 2,
                         "d": [st.cell.calculate_d([int(h), int(k_), int(l)]) for h, k_, l in acen_hkl]})
    out = []
    for jn, Jv, vJ in (("J_ours", J, var_J), ("Iobs", I, var_I)):
        for sn, sv in (("s_ours", j["scale"].to_numpy()), ("Scale_careless", j["Scale"].to_numpy())):
            yv = Jv / sv
            w = sv**2 / np.maximum(vJ, 1e-12)
            Ih = group_mean(yv, gi, w)
            m = pl.DataFrame({"Ha": uk[:, 0], "Ka": uk[:, 1], "La": uk[:, 2], "sign": uk[:, 3], "I": Ih})
            pr = (m.filter(~pl.Series(cen_k)).pivot(on="sign", index=["Ha", "Ka", "La"], values="I").drop_nulls()
                  .join(calc, on=["Ha", "Ka", "La"]))
            dI = (pr["1"] - pr["0"]).to_numpy()
            dc = pr["dI_calc"].to_numpy()
            dd = pr["d"].to_numpy()
            sh = shells_by_count(dd, args.n_shells)
            row = {"intensity": jn, "scale": sn, "n_pairs": len(dI), "cc_all": float(np.corrcoef(dI, dc)[0, 1])}
            for k in range(args.n_shells):
                mk = (dd <= sh[k]) & (dd > sh[k + 1])
                row[f"s{k}_{dd[mk].max():.2f}"] = float(np.corrcoef(dI[mk], dc[mk])[0, 1])
            out.append(row)
    fac = pl.DataFrame(out)
    with pl.Config(tbl_cols=20, float_precision=3, tbl_width_chars=250):
        print(fac)
    fac.write_csv(f"{args.out_prefix}factorial.csv")
    if args.write_mtz is not None:
        write_swap_mtz(j, args)


def write_swap_mtz(j: pl.DataFrame, args) -> None:
    """<dir>/{j_ours,iobs}[_careless_scale]_0.mtz: either intensity with either scale, rb-merged."""
    import yaml

    from integrator.cli.utils.merged_mtz_writer import (
        _finalize_merged_mtz,
        _load_asu_hkl,
    )
    from integrator.cli.utils.merged_rb import (
        _gls,
        estimate_eta,
        french_wilson,
    )

    s = j["scale"].to_numpy().astype(np.float64)
    keep = np.ones(len(s), bool)
    if args.min_scale_frac is not None:
        keep = s >= args.min_scale_frac * np.median(s)
        print(f"swap mtz: scale below {args.min_scale_frac:g} x median, {int((~keep).sum())} of {len(s)} left out")
    s = s[keep]
    g = j["asu_id"].to_numpy().astype(np.int64)[keep]
    d = j["d"].to_numpy().astype(np.float64)[keep]
    data_dir = args.reference.parent
    hkl = _load_asu_hkl(data_dir / "asu_id_to_hkl.pt")
    n_hkl = len(hkl)
    crystal = yaml.safe_load((data_dir / "crystal.yaml").read_text())
    cell = gemmi.UnitCell(*crystal["cell"])
    sgc = gemmi.SpaceGroup(str(crystal.get("space_group", "P1")).split("(")[0].strip())
    inv_d2 = 1.0 / d**2
    n_shells = 10  # merged_rb.merge's default
    edges = np.quantile(inv_d2, np.linspace(0, 1, n_shells + 1))
    shell = np.clip(np.searchsorted(edges, inv_d2, side="right") - 1, 0, n_shells - 1)
    args.write_mtz.mkdir(parents=True, exist_ok=True)
    sc = j["Scale"].to_numpy().astype(np.float64)[keep]
    var_J = j["v_stat"].to_numpy()[keep] * s**2
    J, Iobs, var_I = j["J"].to_numpy()[keep], j["Iobs"].to_numpy()[keep], j["SigIobs"].to_numpy()[keep] ** 2
    variants = [
        ("j_ours", j["y"].to_numpy()[keep], j["v_stat"].to_numpy()[keep]),
        ("iobs", Iobs / s, var_I / s**2),
        ("j_ours_careless_scale", J / sc, var_J / sc**2),
        ("iobs_careless_scale", Iobs / sc, var_I / sc**2),
    ]
    rid = j["refl_ids"].to_numpy()[keep]
    for spec in args.extra_scale or []:
        label, path = spec.split("=", 1)
        ex = pl.read_csv(path).sort("refl_ids")
        er, es = ex["refl_ids"].to_numpy(), ex["scale_fit"].to_numpy().astype(np.float64)
        pos = np.clip(np.searchsorted(er, rid), 0, len(er) - 1)
        if not (er[pos] == rid).all():
            raise ValueError(f"--extra-scale {label}: {int((er[pos] != rid).sum())} observations have no scale in {path}")
        sx = es[pos]
        variants.append((f"j_ours_{label}", J / sx, var_J / sx**2))
    for name, y, v_stat in variants:
        y, v_stat = y.astype(np.float64), v_stat.astype(np.float64)
        x, wsum = _gls(y, v_stat, g, n_hkl)
        for _ in range(3):  # x and eta depend on each other, as merged_rb.merge's passes
            eta = estimate_eta(y, v_stat, g, n_hkl, shell, n_shells)
            v = v_stat + eta[shell] ** 2 * np.maximum(x[g], 0.0) ** 2
            x, wsum = _gls(y, v, g, n_hkl)
        seen = wsum > 0
        sig = np.where(seen, 1.0 / np.sqrt(np.maximum(wsum, 1e-300)), 0.0)
        F, sigF = np.zeros(n_hkl), np.zeros(n_hkl)
        F[seen], sigF[seen] = french_wilson(hkl[seen], x[seen], sig[seen], cell, sgc)
        out = args.write_mtz / f"{name}_0.mtz"
        _finalize_merged_mtz(F, sigF, x, sig, seen=seen, metadata_path=args.reference,
                             crystal_yaml_path=data_dir / "crystal.yaml", out_path=out, asu_id_to_hkl_path=None)
        print(f"swap mtz: wrote {out}; {int(seen.sum())} reflections, eta per shell {np.round(eta, 3).tolist()}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("merged", help="merged Bijvoet differences against the reference model's anomalous Fcalc")
    m.add_argument("--pdb", type=Path, required=True)
    m.add_argument("--wavelength", type=float, default=1.1)
    m.add_argument("--mtz", nargs="+", required=True, help="label=path, F(+)/SigF(+)/F(-)/SigF(-) columns")
    m.add_argument("--n-shells", type=int, default=10)
    m.add_argument("--out", type=Path, default=None)
    m.add_argument("--write-joined", type=Path, default=None,
                   help="csv of the common reflections: H, K, L, d, centric, |F_calc(+)| (Fc), DANO_calc (dano_c) and "
                        "Fp/sFp/Fm/sFm per MTZ label")
    o = sub.add_parser("obs", help="per-observation scales and intensities against careless's, and the factorial merge")
    o.add_argument("--pdb", type=Path, required=True)
    o.add_argument("--wavelength", type=float, default=1.1)
    o.add_argument("--obs", type=Path, required=True, help="merged_rb.obs.csv")
    o.add_argument("--reference", type=Path, required=True, help="the loader's reference file, e.g. metadata_merge.pt")
    o.add_argument("--predictions", type=Path, required=True, help="careless <base>_predictions_0.mtz")
    o.add_argument("--n-shells", type=int, default=10)
    o.add_argument("--match-column", default="intensity_sum_value",
                   help="rb-table column careless's Iobs must equal for a row to match: intensity_sum_value "
                        "(laue-dials input, default) or J (careless run on the rb export's J)")
    o.add_argument("--out-prefix", default="anom_eda_")
    o.add_argument("--extra-scale", nargs="+", default=None, metavar="LABEL=CSV",
                   help="with --write-mtz, also <dir>/j_ours_<label>_0.mtz: J merged with the per-observation "
                        "scale_fit of CSV (refl_ids, scale_fit), e.g. fit_scale_to_careless.py --write-scale")
    o.add_argument("--write-matched", type=Path, default=None,
                   help="csv of the matched observations: refl_ids, asu_id, nonanom_id, sign, centric, d, img, our scale, "
                        "careless's Scale, J, v_stat, y = J / scale "
                        "(the input of scripts/poly/fit_scale_to_careless.py)")
    o.add_argument("--matched-only", action="store_true", help="stop after --write-matched")
    o.add_argument("--matched-extra", action="store_true",
                   help="--write-matched also writes laue-dials' Iobs and SigIobs, the wavelength and xyzcal.px")
    o.add_argument("--write-mtz", type=Path, default=None,
                   help="write <dir>/{j_ours,iobs}[_careless_scale]_0.mtz: J or Iobs with either scale, rb-merged")
    o.add_argument("--min-scale-frac", type=float, default=None,
                   help="with --write-mtz, leave out observations with scale below this fraction of the median")
    args = ap.parse_args()
    {"merged": merged, "obs": obs}[args.cmd](args)


if __name__ == "__main__":
    main()
