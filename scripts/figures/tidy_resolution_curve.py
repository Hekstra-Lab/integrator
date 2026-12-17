"""Resolution dependence of the per-reflection scale level, ours against careless's, on hewl_1118, as plot-ready tables.

Every merge here is the prior-free inverse-variance merge of our J by one per-observation scale, written by
`scripts/poly/anomalous_eda.py obs --write-mtz [--extra-scale]`, so the merges differ only in the scale.

Writes to --out:

    shells.csv   method, dataset, shell, inv_d2, d_lo, d_hi, n, log_mean_I, log_mean_fc2: per resolution shell (equal
                 counts over the reflections common to every --mtz), the log of the mean merged I(+), I(-) and of the
                 mean |F_calc|^2 from --pdb (gemmi, no bulk solvent), one row per --mtz LABEL=PATH.
    pairs.csv    method, dataset, nonanom_id, d, n_obs, level, level_unstructured_ours, level_unstructured_careless:
                 per Friedel pair, the mean over its observations of log(Scale_careless / s_ours), and of each scale
                 over its own structured part (image, wavelength, polarization, detector and image x detector; the
                 `--write-fit` output of scripts/poly/scale_structure.py).
    prior.csv    method, dataset, shell, inv_d2, n, log_mean_posterior, log_mean_iv, log_wilson: per shell, our merge's
                 posterior mean I_h (`x_h`) and the inverse-variance mean of J/s over the same observations, beside
                 the log of the learned Wilson mean G exp(-B / (2 d^2)) read from --ckpt.
    swaps.csv    method, dataset, refine, r_free, mean_peak, iodine_peak: each --swap LABEL=DIR, refined on F
                 (DIR_refine) and on I (DIR_refine_I), parsed with integrator.utils.metrics.

    python scripts/figures/tidy_resolution_curve.py --matched $V/matched_enc_jcs_full.csv \\
        --fit-ours $V/fit_jcs/fit_enc.csv --fit-careless $V/fit_jcs/fit_careless.csv \\
        --obs poly_66452301/predictions/epoch_0059/merged_rb_s0.01.obs.csv --ckpt <epoch 59 ckpt> \\
        --pdb reference_data/9b7c.pdb --mtz ours=... careless_scale=... --swap ours=$W/gapmean/j_ours ... --out DIR
"""

from __future__ import annotations

import argparse
import glob
from pathlib import Path

import numpy as np
import polars as pl


def _kv(items: list[str]) -> dict[str, str]:
    return dict(x.split("=", 1) for x in items)


def _quantile_shells(inv_d2: np.ndarray, n_shells: int) -> tuple[np.ndarray, np.ndarray]:
    edges = np.quantile(inv_d2, np.linspace(0.0, 1.0, n_shells + 1))
    idx = np.clip(np.searchsorted(edges, inv_d2, side="right") - 1, 0, n_shells - 1)
    return edges, idx


def fcalc_squared(pdb: Path, cell, spacegroup, dmin: float):
    """|F_calc|^2 on the ASU from the model, without bulk solvent."""
    import gemmi
    import reciprocalspaceship as rs

    st = gemmi.read_structure(str(pdb))
    st.setup_entities()
    dc = gemmi.DensityCalculatorX()
    dc.d_min = dmin
    dc.grid.setup_from(st)
    dc.put_model_density_on_grid(st[0])
    asu = gemmi.transform_map_to_f_phi(dc.grid).prepare_asu_data(dmin=dmin)
    h = asu.miller_array
    return rs.DataSet(
        {"H": h[:, 0], "K": h[:, 1], "L": h[:, 2], "Fc2": np.abs(asu.value_array) ** 2},
        cell=cell, spacegroup=spacegroup,
    ).set_index(["H", "K", "L"])


def shells_table(mtz: dict[str, str], pdb: Path, dataset: str, n_shells: int) -> pl.DataFrame:
    import reciprocalspaceship as rs

    merged = {}
    for lab, path in mtz.items():
        ds = rs.read_mtz(path).stack_anomalous()[["I"]].hkl_to_asu()
        merged[lab] = ds.groupby(level=["H", "K", "L"])["I"].mean()
    first = rs.read_mtz(next(iter(mtz.values())))
    dmin = float(first.compute_dHKL()["dHKL"].min())
    fc = fcalc_squared(pdb, first.cell, first.spacegroup, dmin)
    common = fc.index
    for v in merged.values():
        common = common.intersection(v.dropna().index)
    d = fc.loc[common].compute_dHKL()["dHKL"].to_numpy()
    inv_d2 = 1.0 / d**2
    edges, idx = _quantile_shells(inv_d2, n_shells)
    fc2 = fc.loc[common, "Fc2"].to_numpy()
    rows = []
    for lab, v in merged.items():
        i = v.loc[common].to_numpy()
        for k in range(n_shells):
            s = idx == k
            rows.append({
                "method": lab, "dataset": dataset, "shell": k, "inv_d2": float(inv_d2[s].mean()),
                "d_lo": float(1.0 / np.sqrt(edges[k + 1])), "d_hi": float(1.0 / np.sqrt(edges[k])),
                "n": int(s.sum()), "log_mean_I": float(np.log(i[s].mean())),
                "log_mean_fc2": float(np.log(fc2[s].mean())),
            })
    return pl.DataFrame(rows)


def pairs_table(matched: Path, fit_ours: Path, fit_careless: Path, dataset: str) -> pl.DataFrame:
    m = pl.read_csv(matched, columns=["refl_ids", "nonanom_id", "d", "scale", "Scale"]).with_columns(
        pl.col("refl_ids").cast(pl.Int64))
    for path, name in ((fit_ours, "fit_ours"), (fit_careless, "fit_careless")):
        f = pl.read_csv(path, columns=["refl_ids", "scale_fit"]).rename({"scale_fit": name})
        m = m.join(f.with_columns(pl.col("refl_ids").cast(pl.Int64)), on="refl_ids", how="left")
    return (
        m.group_by("nonanom_id")
        .agg(
            pl.col("d").first(),
            pl.len().alias("n_obs"),
            (pl.col("Scale").log() - pl.col("scale").log()).mean().alias("level"),
            (pl.col("scale").log() - pl.col("fit_ours").log()).mean().alias("level_unstructured_ours"),
            (pl.col("Scale").log() - pl.col("fit_careless").log()).mean().alias("level_unstructured_careless"),
        )
        .with_columns(pl.lit("careless_over_ours").alias("method"), pl.lit(dataset).alias("dataset"))
        .sort("nonanom_id")
    )


def prior_table(obs: Path, ckpt: Path, dataset: str, n_shells: int) -> pl.DataFrame:
    import torch

    sd = torch.load(ckpt, map_location="cpu", weights_only=False)["state_dict"]
    g, b = float(sd["loss.raw_G"].flatten()[0]), float(sd["loss.raw_B"].flatten()[0])
    o = pl.read_csv(obs, columns=["asu_id", "d", "scale", "J", "v_stat", "x_h"]).with_columns(
        w=pl.col("scale") ** 2 / pl.col("v_stat"), z=pl.col("J") / pl.col("scale"))
    r = o.group_by("asu_id").agg(
        pl.col("d").first(),
        ((pl.col("w") * pl.col("z")).sum() / pl.col("w").sum()).alias("iv"),
        pl.col("x_h").first().alias("post"),
    )
    inv_d2 = 1.0 / r["d"].to_numpy() ** 2
    _, idx = _quantile_shells(inv_d2, n_shells)
    rows = []
    for k in range(n_shells):
        s = idx == k
        x = float(inv_d2[s].mean())
        rows.append({
            "method": "ours", "dataset": dataset, "shell": k, "inv_d2": x, "n": int(s.sum()),
            "log_mean_posterior": float(np.log(r["post"].to_numpy()[s].mean())),
            "log_mean_iv": float(np.log(r["iv"].to_numpy()[s].mean())),
            "log_wilson": float(np.log(g) - b * x / 2.0),
        })
    return pl.DataFrame(rows)


def swaps_table(swap: dict[str, str], dataset: str) -> pl.DataFrame:
    from integrator.utils.metrics import (
        peak_heights_from_csv,
        refinement_from_phenix_log,
    )

    rows = []
    for lab, base in swap.items():
        for tag, suffix in (("F", "_refine"), ("I", "_refine_I")):
            d = base + suffix
            logs = sorted(glob.glob(f"{d}/refine2/*.log"))
            if not logs:
                continue
            r = refinement_from_phenix_log(logs[0])
            p = peak_heights_from_csv(f"{d}/peak_heights.csv")
            z = np.array([x["peakz"] for x in p])
            io = [x["peakz"] for x in p if "IOD" in str(x["residue"])]
            rows.append({"method": lab, "dataset": dataset, "refine": tag, "r_free": r["r_free"],
                         "mean_peak": float(z.mean()), "iodine_peak": float(np.mean(io))})
    return pl.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--matched", type=Path, required=True)
    ap.add_argument("--fit-ours", type=Path, required=True)
    ap.add_argument("--fit-careless", type=Path, required=True)
    ap.add_argument("--obs", type=Path, required=True)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--pdb", type=Path, required=True)
    ap.add_argument("--mtz", nargs="+", required=True, help="LABEL=PATH, merged MTZs with I(+)/I(-)")
    ap.add_argument("--swap", nargs="*", default=[], help="LABEL=DIR, DIR_refine and DIR_refine_I scored")
    ap.add_argument("--dataset", default="hewl_1118")
    ap.add_argument("--n-shells", type=int, default=20)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    shells_table(_kv(a.mtz), a.pdb, a.dataset, a.n_shells).write_csv(a.out / "shells.csv")
    pairs_table(a.matched, a.fit_ours, a.fit_careless, a.dataset).write_csv(a.out / "pairs.csv")
    prior_table(a.obs, a.ckpt, a.dataset, a.n_shells).write_csv(a.out / "prior.csv")
    swaps_table(_kv(a.swap), a.dataset).write_csv(a.out / "swaps.csv")


if __name__ == "__main__":
    main()
