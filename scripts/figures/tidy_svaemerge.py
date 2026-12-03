"""The svae_merging scale arms on mos005, beside careless's merges of the same shoeboxes, as plot-ready tables.

Reads, from --src (the cluster's `figdata_svaemerge`), what the scoring jobs wrote per
arm <arm> (method `svaemerge_<arm>_rb`):

    true_scale_rbobs_<arm>.csv   true_scale_decomposition.py --restrict-to-rb-obs --rb-obs --capture
    scores_merged_<arm>.csv      score_merged_vs_truth.py on merged_rb.mtz, --dmin 1.78
    rb_careless_stats_<arm>.csv  rb_half_dataset_stats.py, --dmin 1.78
    true_scale_flex.csv          optional: true_scale_decomposition.py --flexible on the same
                                 observations, written as method "truth"
    merged_joined_svaemerge_<arm>_rb.parquet

and, from --downstream (collect_downstream.py's directory for the same row), careless's
seed-1 merges of the per-observation exports and of laue.integrate. Writes to --out:

    scale_errors.csv    method, dataset and every row of the per-arm decomposition
                        (the truth-only stages are the same in every arm's file)
    scores_merged.csv   score_merged_vs_truth rows, careless arms and svae_merging arms
    careless_stats.csv  CChalf and CCanom: careless.stats rows and the rb half-dataset rows
    merged_joined_*.parquet, copied

    python scripts/figures/tidy_svaemerge.py --src $PF/figdata_svaemerge \\
        --downstream $PF/figdata_default/downstream --out $PF/figdata_svaemerge/tidy
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import polars as pl

CARELESS_METHODS = ("laue_integrate", "geom_both_rb", "b1_rb", "t0_rb", "p2_rb", "svae_bg_rb")


def arm_of(path: Path, prefix: str) -> str:
    return path.stem[len(prefix):]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--downstream", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--careless-seed", type=int, default=1)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    frames = []
    for f in sorted(a.src.glob("true_scale_rbobs_*.csv")):
        arm = arm_of(f, "true_scale_rbobs_")
        frames.append(pl.read_csv(f, infer_schema_length=None).with_columns(
            method=pl.lit(f"svaemerge_{arm}_rb")))
    flex = a.src / "true_scale_flex.csv"
    if flex.exists():  # truth-only stages, with --flexible, on the same observations
        frames.append(pl.read_csv(flex, infer_schema_length=None).with_columns(method=pl.lit("truth")))
    scale = pl.concat(frames, how="diagonal_relaxed")
    scale.select("method", "dataset", pl.exclude("method", "dataset")).write_csv(a.out / "scale_errors.csv")

    down = pl.read_csv(a.downstream / "downstream_merged.csv", infer_schema_length=None)
    down = down.filter(pl.col("method").is_in(CARELESS_METHODS) & (pl.col("seed") == a.careless_seed))
    ours = [pl.read_csv(f, infer_schema_length=None).with_columns(seed=pl.lit(0), merged=pl.lit(str(f)))
            for f in sorted(a.src.glob("scores_merged_*.csv"))]
    merged = pl.concat([down, *ours], how="diagonal_relaxed").with_columns(pl.col("shell").cast(pl.Utf8))
    merged.write_csv(a.out / "scores_merged.csv")

    cs = pl.read_csv(a.downstream / "downstream_careless_stats.csv", infer_schema_length=None,
                     schema_overrides={"shell": pl.Utf8})
    cs = cs.filter(pl.col("method").is_in(CARELESS_METHODS) & (pl.col("seed") == a.careless_seed)
                   & pl.col("tool").is_in(["cchalf", "ccanom"]))
    ours = [pl.read_csv(f, infer_schema_length=None, schema_overrides={"shell": pl.Utf8})
            for f in sorted(a.src.glob("rb_careless_stats_*.csv"))]
    pl.concat([cs, *ours], how="diagonal_relaxed").write_csv(a.out / "careless_stats.csv")

    for f in a.src.glob("merged_joined_*.parquet"):
        shutil.copy(f, a.out / f.name)
    print(f"{scale['method'].n_unique()} arms in scale_errors, {merged['method'].n_unique()} methods in "
          f"scores_merged; wrote {a.out}")


if __name__ == "__main__":
    main()
