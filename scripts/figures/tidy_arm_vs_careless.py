"""Trained svae_merging arms beside careless on the same hewl_1118 observations, as plot-ready tables.

Reads, from --src, what `scripts/poly/anomalous_eda.py` wrote:

    matched_<arm>.csv   obs --write-matched --matched-extra: per observation, our J, v_stat and scale s, and
                        careless's (config 4 on laue-dials Iobs) Iobs, SigIobs and Scale, matched one-to-one
    joined.csv          merged --write-joined: per reflection, F(+)/F(-)/SigF per MTZ beside |F_calc(+)| and DANO_calc
    merged_arms.csv     merged --out: CC(DANO, DANO_calc), slope and the rest by resolution shell

and writes to --out:

    obs.csv             method, dataset, refl_ids, asu_id, nonanom_id, sign, centric, d, wavelength, px_x, px_y, J, v_stat,
                        scale; one row per arm and observation, plus method `careless_laue` with J = Iobs,
                        v_stat = SigIobs^2 and scale = careless's Scale. Whole Friedel pairs (nonanom_id) are kept or
                        dropped together, a --frac of them, so per-reflection means and Friedel differences are exact
                        on the pairs that are kept.
    merged.csv          method, dataset, H, K, L, d, centric, Fc, dano_c, Fp, sFp, Fm, sFm; long form of joined.csv
    merged_shells.csv   merged_arms.csv with a dataset column

    python scripts/figures/tidy_arm_vs_careless.py --src $A/viz --out $A/viz/tidy
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import polars as pl

GEOM = ["refl_ids", "asu_id", "nonanom_id", "sign", "centric", "d", "wavelength"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--dataset", default="hewl_1118")
    ap.add_argument("--frac", type=float, default=0.04, help="fraction of Friedel pairs (nonanom_id) kept")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    files = sorted(a.src.glob("matched_*.csv"))
    if not files:
        raise SystemExit(f"no matched_*.csv in {a.src}")
    first = pl.read_csv(files[0], columns=["nonanom_id"])
    pairs = np.unique(first["nonanom_id"].to_numpy())
    keep = np.random.default_rng(0).choice(pairs, int(a.frac * len(pairs)), replace=False)

    frames, ref = [], []
    for f in files:
        arm = f.stem[len("matched_"):]
        t = pl.read_csv(f).filter(pl.col("nonanom_id").is_in(keep)).rename(
            {"xyzcal_px_0": "px_x", "xyzcal_px_1": "px_y"})
        geo = GEOM + ["px_x", "px_y"]
        frames.append(t.select(*geo, "J", "v_stat", "scale").with_columns(method=pl.lit(arm)))
        ref.append(t.select(*geo, pl.col("Iobs").alias("J"), (pl.col("SigIobs") ** 2).alias("v_stat"),
                            pl.col("Scale").alias("scale")))
        print(f"{arm}: {t.height} observations on {t['nonanom_id'].n_unique()} Friedel pairs")
    ref = pl.concat(ref).unique("refl_ids", keep="first").with_columns(method=pl.lit("careless_laue"))
    obs = pl.concat(frames + [ref], how="diagonal_relaxed").with_columns(dataset=pl.lit(a.dataset))
    obs.select("method", "dataset", pl.exclude("method", "dataset")).write_csv(a.out / "obs.csv")
    print(f"wrote {a.out / 'obs.csv'}: {obs.height} rows")

    j = pl.read_csv(a.src / "joined.csv")
    labels = sorted({c[len("Fp_"):] for c in j.columns if c.startswith("Fp_")})
    key = ["H", "K", "L", "d", "centric", "Fc", "dano_c"]
    long = pl.concat([
        j.select(*key, *[pl.col(f"{v}_{lab}").alias(v) for v in ("Fp", "sFp", "Fm", "sFm")]).with_columns(
            method=pl.lit(lab)) for lab in labels])
    long = long.with_columns(dataset=pl.lit(a.dataset))
    long.select("method", "dataset", pl.exclude("method", "dataset")).write_csv(a.out / "merged.csv")
    print(f"wrote {a.out / 'merged.csv'}: {j.height} reflections x {len(labels)} MTZs {labels}")

    s = pl.read_csv(a.src / "merged_arms.csv").with_columns(dataset=pl.lit(a.dataset))
    s.select("method", "dataset", pl.exclude("method", "dataset")).write_csv(a.out / "merged_shells.csv")


if __name__ == "__main__":
    main()
