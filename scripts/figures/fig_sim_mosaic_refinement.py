"""phenix R-work and R-free of the mosaic series against mosaic spread, one line per model.

Reads `docs/figures/data/sim_downstream_<row>/downstream_refine.csv`
(`collect_downstream.py`), the rows `make_tables.py` reads for
`sim_mosaic_refinement_seeds`: one phenix refinement per careless seed. Each
careless seed is a point; the line joins the seed means. A model with one seed
at a spread is drawn as that one point.

Panels: R-work, R-free, and R-free minus the laue.integrate seed mean at the same
spread. --presentation names the arms by `arms.PRESENTATION`. --add CSV adds the rows of
another `downstream_refine.csv` (an arm collected on its own), placed by its `dataset`;
--mosaics draws only the spreads listed.

    uv run --with-editable /Users/luis/master/software/figtex \\
        python scripts/figures/fig_sim_mosaic_refinement.py --presentation
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import polars as pl  # noqa: E402

import arms  # noqa: E402
import figstyle  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "docs" / "figures" / "data"
OUT = ROOT / "docs" / "figures" / "sim" / "mosaic"
ROWS = (("sim_downstream_mos005", "mos005_pc_m0_default", 0.05),
        ("sim_downstream_mos010_default", "mos010_pc_default", 0.10),
        ("sim_downstream_mos025", "mos025_pc_m0_default", 0.25),
        ("sim_downstream_mos050", "mos050_pc_m0_default", 0.50))


def load(methods, add=()) -> pl.DataFrame:
    parts = []
    by_ds = {ds: mos for _, ds, mos in ROWS}
    for f in add:
        t = pl.read_csv(f).filter(pl.col("method").is_in(methods) & pl.col("dataset").is_in(list(by_ds)))
        parts.append(t.with_columns(mosaic=pl.col("dataset").replace_strict(by_ds, return_dtype=pl.Float64)))
    for d, ds, mos in ROWS:
        f = DATA / d / "downstream_refine.csv"
        if f.is_file():
            parts.append(pl.read_csv(f).filter((pl.col("dataset") == ds) & pl.col("method").is_in(methods))
                         .with_columns(mosaic=pl.lit(mos)))
    if not parts:
        raise SystemExit(f"no downstream_refine.csv under {DATA}/sim_downstream_*")
    return pl.concat(parts, how="diagonal_relaxed")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--methods", default=",".join(arms.PRESENTATION_METHODS),
                    help="comma separated, in legend order (default %(default)s)")
    ap.add_argument("--presentation", action="store_true", help="arm names from arms.PRESENTATION")
    ap.add_argument("--out", default="sim_mosaic_refinement")
    ap.add_argument("--out-dir", type=Path, default=OUT)
    ap.add_argument("--add", type=Path, action="append", default=[], help="another downstream_refine.csv")
    ap.add_argument("--mosaics", default=None, help="comma separated spreads to draw, e.g. 0.05,0.10")
    a = ap.parse_args()
    if a.presentation:
        arms.use_presentation_labels()
    methods = [m.strip() for m in a.methods.split(",") if m.strip()]
    t = load(methods, a.add)
    if a.mosaics:
        t = t.filter(pl.col("mosaic").round(2).is_in([round(float(m), 2) for m in a.mosaics.split(",")]))
    lau = t.filter(method="laue_integrate").group_by("mosaic").agg(ref=pl.col("r_free").mean())
    t = t.join(lau, on="mosaic", how="left").with_columns(d_free=pl.col("r_free") - pl.col("ref"))
    figstyle.use()
    pal = arms.colours(methods)
    ref = figstyle.reference_style()
    fig, axes = plt.subplots(1, 3, figsize=figstyle.figsize("full", aspect=0.36), layout="constrained")
    cols = (("r_work", "$R_\\mathrm{work}$"), ("r_free", "$R_\\mathrm{free}$"),
            ("d_free", "$R_\\mathrm{free} - R_\\mathrm{free}$(laue-dials)" if a.presentation
             else "$R_\\mathrm{free} - R_\\mathrm{free}$(laue.integrate)"))
    mos = sorted(t["mosaic"].unique().to_list())
    pos = {m: i for i, m in enumerate(mos)}  # evenly spaced: 0.05 and 0.10 are too close on a linear axis
    t = t.with_columns(x=pl.col("mosaic").replace_strict(pos, return_dtype=pl.Float64))
    for ax, (col, lab) in zip(axes, cols):
        for k, m in enumerate(methods):
            d = t.filter(method=m)
            if not d.height:
                continue
            c = ref["color"] if m == "laue_integrate" else pal[m]
            jitter = (k - (len(methods) - 1) / 2) * 0.08
            ax.scatter(d["x"].to_numpy() + jitter, d[col].to_numpy(), s=6, color=c, alpha=0.5, lw=0)
            g = d.group_by("x").agg(pl.col(col).mean()).sort("x")
            ax.plot(g["x"].to_numpy() + jitter, g[col].to_numpy(), color=c, lw=1.0, marker="o", ms=3,
                    label=arms.label(m))
        ax.set_xticks(range(len(mos)))
        ax.set_xticklabels([f"{x:.2f}°" for x in mos])
        ax.set_xlabel("mosaic spread")
        ax.set_ylabel(lab)
    axes[2].axhline(0, color="0.6", lw=0.5)
    axes[1].legend(fontsize=6, frameon=False)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    for p in figstyle.save(fig, a.out_dir / a.out):
        print(p)
    n = t.group_by("method", "mosaic").agg(n=pl.len()).sort("method", "mosaic")
    print("careless seeds per point:", {(r["method"], r["mosaic"]): r["n"] for r in n.iter_rows(named=True)})
    plt.close(fig)


if __name__ == "__main__":
    main()
