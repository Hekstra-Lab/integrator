"""Drive a trained Laue run through predict -> careless -> phenix -> peaks.

Each step prints the exact shell it runs, and `--dry-run` prints without
executing, so the pipeline doubles as documentation of the commands.

Usage:
    python scripts/poly/run_pipeline.py --run-dir <run-dir> --dry-run
    python scripts/poly/run_pipeline.py --run-dir <run-dir> \
        --cfg scripts/poly/poly_pipeline_cfg.yaml
    python scripts/poly/run_pipeline.py --run-dir <run-dir> \
        --steps careless,phenix,peaks      # predictions already written
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

import yaml

from integrator.utils import checkpoints, phenix

ALL_STEPS = ("predict", "careless", "stats", "phenix", "peaks")
# Run only when named in --steps, so every existing call is unchanged.
# `model`: score the atoms an svae_refinement run refined (step_model).
OPTIONAL_STEPS = ("model",)

# `careless.<tool>` -> which of careless's three outputs it reads, how many
# resolution bins it defaults to, and whether it takes `-m/--method`.
#
# The three outputs are not interchangeable. `<base>_xval_0.mtz` carries
# `repeat` and `half`, `<base>_predictions_0.mtz` carries `test`, `Iobs` and
# `Ipred`, and `<base>_0.mtz` is the merged result with `I(+)/SigI(+)`;
# handing a tool the wrong one raises a KeyError on the column it wanted.
# Verified against careless 0.4's own parsers, not inferred from the names;
# re-read against careless 0.5.4 (the crls env, 2026-11-23): every tool's CSV
# was recomputed from the three MTZs and matched to the printed digit. Each
# tool sets its shell edges by percentile of dHKL over all crossvalidation
# repeats pooled. cchalf and rsplit stack Friedel mates, so a centric
# reflection enters twice; ccanom keeps centrics, whose F(+) - F(-) careless
# writes as exactly 0; rsplit is computed on F, not I.
CARELESS_STATS = {
    "cchalf": {"input": "xval", "bins": 10, "method": True},
    "ccanom": {"input": "xval", "bins": 10, "method": True},
    "rsplit": {"input": "xval", "bins": 10, "method": False},
    "ccpred": {"input": "predictions", "bins": 10, "method": True},
    # isigi reads the merged file through --intensity-key, which defaults to
    # None and then raises `KeyError: None`: an anomalous merge has I(+)/I(-)
    # and no plain `I`, so the key has to be named.
    "isigi": {"input": "merged", "bins": 20, "method": False, "keyed": True},
    "completeness": {"input": "merged", "bins": 10, "method": False},
}

# Columns in a careless.stats CSV that say which row this is rather than
# measuring anything. Everything else that parses as a number is a statistic.
_STATS_ID_COLS = {
    "", "index", "bin", "Bin", "file", "Spacegroup", "spacegroup", "cell",
    "Resolution Range (Å)", "Resolution Range", "dHKL", "repeat", "half",
    "test",
}
# the column naming the resolution shell, in the order careless might use
_STATS_SHELL_COLS = ("Resolution Range (Å)", "Resolution Range", "dHKL")
# a second grouping careless splits on: Train/Test for ccpred, the
# crossvalidation repeat for cchalf and friends
_STATS_GROUP_COLS = ("test", "repeat", "half")
DEFAULT_CFG = Path(__file__).with_name("poly_pipeline_cfg.yaml")
# micromamba hook; override with MAMBA_SH for a different install
MAMBA_SH = os.environ.get(
    "MAMBA_SH",
    "/n/lab_storage/hekstra_lab/people/aldama/micromamba/etc/profile.d/mamba.sh",
)


def parse_args():
    p = argparse.ArgumentParser(description="Laue post-training pipeline")
    p.add_argument("--run-dir", type=Path, default=None)
    p.add_argument(
        "--pred-dir", type=Path, default=None,
        help="scale the MTZs under this directory instead of the run's own "
             "`predictions_dir`. For scoring a SECOND export of the same "
             "run -- the Rao-Blackwellized columns, say -- without "
             "overwriting the first: careless writes next to the MTZ it is "
             "given, so the two scalings do not collide. Defaults to the "
             "run's `predictions_dir`, which is the existing behaviour.")
    p.add_argument("--cfg", type=Path, default=DEFAULT_CFG)
    p.add_argument(
        "--out-base",
        type=Path,
        default=None,
        help=(
            "Run `stats` directly on a careless output base, e.g. "
            "<dir>/merged_e35, instead of resolving it from --run-dir. For "
            "chains that scaled outside this pipeline; PDZ2 is the case it "
            "was added for. Implies --steps stats."
        ),
    )
    p.add_argument(
        "--method",
        default=None,
        help="Override the `method` key column written into the long table",
    )
    p.add_argument(
        "--dataset",
        default=None,
        help="Override the `dataset` key column written into the long table",
    )
    p.add_argument(
        "--steps",
        default=None,
        help=f"Comma-separated subset of {ALL_STEPS}, plus the opt-in {OPTIONAL_STEPS}. "
             f"Defaults to all of {ALL_STEPS} with --run-dir, and to `stats` alone with "
             f"--out-base, which is what --out-base did when it ran nothing else. "
             f"`model` scores an svae_refinement run's own atoms (step_model).",
    )
    p.add_argument(
        "--config",
        type=int,
        default=None,
        help="careless config 1-6; overrides the pipeline config",
    )
    p.add_argument(
        "--predict-env", default=None,
        help="micromamba env for the predict step, overriding predict.env. "
             "svae_refinement needs integrator-sfc, which carries SFC_Torch.",
    )
    p.add_argument(
        "--predict-export", choices=("deconv", "rb", "lc"), default=None,
        help="which intensity the MTZ carries: --deconv-export, --rb-export or "
             "--lc-export of integrator.predict. Default: the posterior "
             "(qi_mean, qi_var), the existing behaviour.",
    )
    p.add_argument(
        "--predict-config", type=Path, default=None,
        help="predict with this config instead of the run's config_log.yaml, "
             "e.g. one from rb_predict_config.py that adds the predict_keys "
             "an export needs.",
    )
    p.add_argument(
        "--merged-model", action="store_true",
        help="the run's integrator merges internally (svae_merging and its kin): predict "
             "writes each selected checkpoint's merged MTZ (integrator.cli.pred "
             "--write-merged-mtz), careless and stats are skipped, and phenix and peaks "
             "run on <epoch>/merged_score/merged_0.mtz. Off by default.",
    )
    p.add_argument(
        "--merged-export", choices=("posterior", "rb"), default="posterior",
        help="with --merged-model: score the model's conjugate posterior (merged.mtz, the "
             "default) or the merged rb export (merged_rb.mtz, pred.py --write-merged-rb-mtz), "
             "each in its own merged_score[_rb] directory.",
    )
    p.add_argument(
        "--merged-rb-student-t-dof", type=float, default=None,
        help="with --merged-export rb: merge the rb export as Student-t with this many degrees "
             "of freedom (pred.py --merged-rb-student-t-dof), written as merged_rb_t<dof>.mtz "
             "and scored in merged_score_rb_t<dof>, beside the Gaussian export. Off by default.",
    )
    p.add_argument(
        "--merged-rb-min-scale-frac", type=float, default=None,
        help="with --merged-export rb: leave out of the rb merge the observations whose scale "
             "is below this fraction of the median (pred.py --merged-rb-min-scale-frac), written "
             "as merged_rb_s<frac>.mtz and scored in merged_score_rb_s<frac>, beside the full "
             "export. Off by default.",
    )
    p.add_argument(
        "--merged-rb-lorentz-d2", action="store_true",
        help="with --merged-export rb: merge J / (s d^2), the scale times the d^2 of the Laue "
             "Lorentz factor (pred.py --merged-rb-lorentz-d2), written as merged_rb[...]_d2.mtz "
             "and scored in merged_score_rb[...]_d2, beside the export without it. Off by default.",
    )
    p.add_argument(
        "--merged-rb-harmonic-split", choices=["backfit", "em"], default=None,
        help="with --merged-export rb and a harmonic model: share each spot's J among its orders "
             "by the model's Multinomial split (em) instead of the back-fit (pred.py "
             "--merged-rb-harmonic-split), written as merged_rb[...]_em.mtz and scored in "
             "merged_score_rb[...]_em, beside the back-fit export. Off by default.",
    )
    p.add_argument(
        "--merged-rb-obs", action="store_true",
        help="with --merged-export rb: also write the rb export's per-observation fit "
             "(pred.py --write-merged-rb-obs) as <rb_name>.obs.csv beside the MTZ. With "
             "--merged-rb-student-t-dof it is always written. Off by default.",
    )
    p.add_argument(
        "--phenix-eff1", type=Path, default=None,
        help="pass-1 eff in place of phenix.eff1, e.g. the I-column variant "
             "(reference_data/*_fixedfree_I.eff) for refining a merged MTZ on its "
             "intensities as well as its amplitudes; pair with --refine-tag.",
    )
    p.add_argument(
        "--phenix-eff2", type=Path, default=None,
        help="pass-2 eff in place of phenix.eff2 (see --phenix-eff1).",
    )
    p.add_argument(
        "--phenix-pdb", type=Path, default=None,
        help="start model in place of phenix.pdb, e.g. one with riding hydrogens added by "
             "phenix.reduce; pair with --refine-tag.",
    )
    p.add_argument(
        "--phenix-dmin", type=float, default=None,
        help="refine only to this resolution, in both passes. For putting "
             "a model and a reference whose merges reach different limits "
             "on the same reflections. Default: whatever the MTZ carries.",
    )
    p.add_argument(
        "--refine-tag", default=None,
        help="write phenix and peaks into `config<N>_refine_<TAG>` instead of "
             "`config<N>_refine`, so a second refinement of one merge -- at a "
             "capped --phenix-dmin, say -- sits beside the first instead of "
             "overwriting it. Default: `config<N>_refine`, the existing "
             "behaviour.",
    )
    p.add_argument(
        "--epoch",
        type=int,
        default=None,
        help="Epoch to process (default: the highest one predicted)",
    )
    p.add_argument(
        "--mtz", type=Path, default=None,
        help="run careless, stats, phenix and peaks on this unmerged MTZ "
             "instead of one resolved from --run-dir: a reference integrator's "
             "output, such as laue.integrate's integrated.mtz, which does not "
             "follow the epoch_*/preds_epoch_*.mtz layout. careless writes "
             "next to it, as for a run's own MTZ.")
    p.add_argument(
        "--careless-seed", type=int, default=None,
        help="merge with this careless seed instead of the config's, into "
             "`<out_dir>_seed<N>` beside the config's own directory, so "
             "several merging seeds of one MTZ sit side by side. On Laue "
             "data the merging seed moves R-free about ninefold more than "
             "the refinement seed, so arm comparisons average over several. "
             "Default: the config's seed and out_dir, the existing behaviour.")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


def load_cfg(path: Path) -> dict:
    """The pipeline config, with `${REPO}` and the environment expanded.

    Reference data -- the eff files, the reference model, the R-free flag
    set -- lives in this repository under `reference_data/`, so a config
    names it relative to the checkout rather than by absolute path. Before
    this, those paths pointed into a holylabs checkout that is two months
    behind and not the one running, which is how the pipeline came to use
    the flag-GENERATING eff files while the fixed-flag pair sat unused in
    the repository.

    `REPO` defaults to this file's own checkout, so it is right without
    anyone setting it, and `INTEGRATOR_ROOT` overrides it.
    """
    import os

    os.environ.setdefault(
        "REPO", os.environ.get("INTEGRATOR_ROOT")
        or str(Path(__file__).resolve().parents[2]))
    raw = Path(path).read_text()
    return yaml.safe_load(os.path.expandvars(raw)) or {}


def run(cmd: str, cwd: Path | None = None, dry: bool = False) -> None:
    """Echo a bash command, then run it unless this is a dry run."""
    where = f"  (cwd {cwd})" if cwd else ""
    print(f"\n$ {cmd}{where}", flush=True)
    if dry:
        return
    proc = subprocess.run(
        ["bash", "-lc", cmd], cwd=str(cwd) if cwd else None, check=False
    )
    if proc.returncode:
        raise SystemExit(f"step failed with exit code {proc.returncode}")


def via_python(cmd: str) -> str:
    """Run a console script through python, ignoring its shebang line.

    The `crls` environment predates the storage migration: its 52 console
    scripts still start with `#!/n/hekstra_lab/...`, an interpreter path that
    no longer exists, so executing them directly fails with "bad interpreter"
    (exit 126). Resolving the script and handing it to the active python
    sidesteps that without modifying the environment.
    """
    prog, _, rest = cmd.partition(" ")
    return f'python "$(command -v {prog})" {rest}'


def in_env(cmd: str, env: str | None) -> str:
    """Wrap a command in its environment.

    Three forms: a phenix install directory, a `phenix_env.sh` to source, or a
    mamba env to activate. A phenix 2.0 install has to be the first form --
    its own env script points at the pre-migration prefix and leaves nothing
    on PATH (see `integrator.utils.phenix`).
    """
    if not env:
        return cmd
    if str(env).endswith(".sh"):
        return f"source {env} && {cmd}"
    if (Path(env) / "bin" / "phenix.refine").exists() or "phenix" in Path(env).name:
        return f"{phenix.shell_prelude(install=env)} && {cmd}"
    return f"source {MAMBA_SH} && micromamba activate {env} && {cmd}"


def predictions_dir(run_dir: Path, override: Path | None = None) -> Path:
    """Where the MTZs to scale are.

    `override` is `--pred-dir` and wins when it is given, so a second
    export of one run can be scored without disturbing the first. The
    default reads the run's own `run_paths.yaml`.
    """
    if override is not None:
        if not override.is_dir():
            raise SystemExit(f"--pred-dir {override} is not a directory")
        return override
    meta = yaml.safe_load((run_dir / "run_paths.yaml").read_text())
    return Path(
        meta.get("predictions_dir")
        or Path(meta["output_root"]) / "predictions"
    )


def find_mtz(
    pred_dir: Path, epoch: int | None, allow_missing: bool = False
) -> Path:
    """The predicted unmerged MTZ for `epoch`, or the highest epoch present.

    With `allow_missing` (a dry run, or a run still training) the expected
    path is returned instead of raising, so the rest of the chain can still
    be printed.
    """
    mtzs = sorted(pred_dir.glob("epoch_*/preds_epoch_*.mtz"))
    if not mtzs:
        if allow_missing:
            e = 0 if epoch is None else int(epoch)
            return pred_dir / f"epoch_{e:04d}" / f"preds_epoch_{e:04d}.mtz"
        raise SystemExit(
            f"no preds_epoch_*.mtz under {pred_dir}; run the predict step "
            "with write_mtz enabled"
        )
    if epoch is None:
        return mtzs[-1]
    match = [m for m in mtzs if re.search(rf"epoch_0*{epoch}\b", m.name)]
    if not match:
        raise SystemExit(f"no MTZ for epoch {epoch} under {pred_dir}")
    return match[0]


epoch_of = checkpoints.epoch_of


def checkpoints_for(run_dir: Path, scope) -> list[Path] | None:
    """The checkpoints `scope` names, or None to let predict walk them all.

    The selection itself lives in `integrator.utils.checkpoints`, because the
    monochromatic chain asks the same question and the two answers must not
    drift apart. `None` is kept here as the "every one" signal, which is what
    `integrator.predict --run-dir` does when given no `--ckpt`.
    """
    if scope == "all":
        return None
    try:
        got = checkpoints.select(run_dir, scope)
    except ValueError as e:
        raise SystemExit(str(e)) from e
    return got or None


def checkpoint_for(run_dir: Path, scope) -> Path | None:
    """The single checkpoint `scope` names, or None for "every one"."""
    got = checkpoints_for(run_dir, scope)
    if got is None:
        return None
    if len(got) > 1:
        raise SystemExit(
            f"scope {scope!r} names {len(got)} checkpoints; this step takes one"
        )
    return got[0]


# The MODULE, not the console script. `integrator.predict` is not on PATH
# in every environment that has the package -- the pipeline died with
# `bash: integrator.predict: command not found` -- and where it is, its
# shebang may be the pre-migration interpreter, which is what `via_python`
# exists to work around. `python -m` needs neither: it resolves through the
# active environment's own interpreter and the installed package.
PREDICT_CMD = "python -m integrator.cli.predict"


def step_predict(cfg, run_dir, dry):
    """integrator.predict over the selected checkpoints, writing MTZs."""
    pcfg = cfg.get("predict", {})
    base = ["--write-mtz"] if pcfg.get("write_mtz", True) else []
    if pcfg.get("export"):
        base.append(f"--{pcfg['export']}-export")
    if pcfg.get("config"):
        base += ["--config", str(pcfg["config"])]
    try:
        ckpts = checkpoints_for(run_dir, pcfg.get("epoch", "last"))
    except (OSError, KeyError):
        ckpts = None  # dry run against a run that has not trained yet
    if ckpts is None:
        # no --ckpt: predict walks every checkpoint itself
        cmd = f"{PREDICT_CMD} -v --run-dir {run_dir} {' '.join(base)}"
        run(in_env(cmd.strip(), pcfg.get("env")), dry=dry)
        return
    print(f"predict  : {len(ckpts)} checkpoint(s): "
          f"{', '.join(str(epoch_of(c)) for c in ckpts)}")
    for ckpt in ckpts:
        flags = base + ["--ckpt", str(ckpt)]
        cmd = f"{PREDICT_CMD} -v --run-dir {run_dir} {' '.join(flags)}"
        run(in_env(cmd.strip(), pcfg.get("env")), dry=dry)


def step_careless(cfg, mtz: Path, dry) -> Path:
    """Scale and merge the unmerged MTZ with careless.

    Writes into `<mtz parent>/<out_dir>/config<N>_*`, matching the layout the
    refltorch scaling scripts produce, so downstream tooling finds it.
    """
    sys.path.insert(0, str(Path(__file__).parent))
    from careless_configs import METADATA_KEYS, flags

    ccfg = cfg.get("careless", {})
    config = int(ccfg.get("config", 4))
    scaling_dir = mtz.parent / ccfg.get("out_dir", "scaling")
    if not dry:
        scaling_dir.mkdir(parents=True, exist_ok=True)
    out_base = scaling_dir / f"config{config}"

    args = flags(config, ccfg.get("dmin", 1.5), ccfg.get("seed"))
    args += [str(a) for a in ccfg.get("extra_args", [])]
    cmd = (
        f"careless poly {' '.join(args)} "
        f'"{METADATA_KEYS}" {mtz} {out_base}'
    )
    run(in_env(via_python(cmd), ccfg.get("env", "crls")), dry=dry)

    # the canonical per-shell statistics, so this run can share a figure with
    # a DIALS-scaled monochromatic one
    if ccfg.get("merging_stats", True):
        emitter = (
            Path(__file__).resolve().parent / "emit_merging_stats.py"
        )
        stats_cmd = (
            f"python {emitter} --scaling-dir {scaling_dir} "
            f"--config {config} --unmerged {mtz}"
        )
        run(in_env(stats_cmd, cfg.get("predict", {}).get("env")), dry=dry)

    return Path(f"{out_base}_0.mtz")


def step_stats(cfg, out_base: Path, epoch, dry) -> None:
    """Every `careless.stats` tool, each to its own CSV, then one long table.

    These are the numbers careless can report and DIALS cannot be asked for,
    so they are the polychromatic counterpart of the per-shell merging table:
    CChalf, CCanom, CCpred, Rsplit, I/sigma and completeness by resolution.
    Each tool writes its own CSV with `-o`; `careless_stats.csv` beside them
    is all of it concatenated with the `method`, `dataset`, `epoch` and
    `correlation` key columns the figures group on.
    """
    scfg = cfg.get("stats", {})
    tools = [t for t in (scfg.get("tools") or list(CARELESS_STATS))]
    unknown = set(tools) - set(CARELESS_STATS)
    if unknown:
        raise SystemExit(f"unknown careless.stats tools: {sorted(unknown)}")

    out_dir = out_base.parent / scfg.get("out_dir", "stats")
    if not dry:
        out_dir.mkdir(parents=True, exist_ok=True)
    sources = {
        "merged": Path(f"{out_base}_0.mtz"),
        "xval": Path(f"{out_base}_xval_0.mtz"),
        "predictions": Path(f"{out_base}_predictions_0.mtz"),
    }
    # Which correlation `careless.stats` computes, for the tools that take
    # `-m`. CChalf, CCanom and CCpred are correlations and Pearson and
    # Spearman do not rank arms the same way -- Pearson follows the bright
    # end, Spearman is insensitive to the scale of the intensities -- so a
    # single one is a choice that has to be declared. `methods` runs the
    # tool once per entry; absent, the behaviour is exactly as before, one
    # run using `method`, so existing configs are unchanged.
    correlations = list(scfg.get("methods") or [scfg.get("method") or ""])
    written = []
    for tool in tools:
        spec = CARELESS_STATS[tool]
        src = sources[spec["input"]]
        if not dry and not src.exists():
            print(f"stats    : {tool} skipped, no {src.name}")
            continue
        # a tool with no `-m` runs once whatever `methods` says
        for corr in (correlations if spec["method"] else [""]):
            _run_one_stat(tool, spec, src, out_dir, scfg, corr,
                          len(correlations) > 1, written, dry)

    tidy = out_dir / "careless_stats.csv"
    if dry:
        print(f"stats    : would tidy {len(written)} tables into {tidy}")
        return
    _tidy_careless_stats(written, tidy, cfg, epoch)


def _run_one_stat(tool, spec, src, out_dir, scfg, corr, suffixed,
                  written, dry) -> None:
    """One `careless.<tool>` invocation, for one correlation method.

    The output file carries the method in its name only when more than one
    is being run, so a single-method run writes the same `<tool>.csv` it
    always has and nothing downstream has to know about this.
    """
    csv_path = out_dir / (f"{tool}_{corr}.csv" if suffixed and corr
                          else f"{tool}.csv")
    flags = [f"-b {scfg.get('bins', spec['bins'])}"]
    if spec["method"] and corr:
        flags.append(f"-m {corr}")
    if spec.get("keyed"):
        flags += [
            f"--intensity-key '{scfg.get('intensity_key', 'I(+)')}'",
            f"--uncertainty-key '{scfg.get('uncertainty_key', 'SigI(+)')}'",
        ]
    flags += [str(a) for a in scfg.get("extra_args", [])]
    cmd = (
        f"careless.{tool} {' '.join(flags)} -o {csv_path} {src}"
    )
    run(in_env(via_python(cmd), scfg.get("env", "crls")), dry=dry)
    written.append((tool, csv_path, corr))


def _tidy_careless_stats(written, tidy: Path, cfg, epoch) -> None:
    """Concatenate the per-tool CSVs into one long-format table.

    Each tool writes its own columns, so the value column is found rather
    than named: everything that is not a bin label, a resolution or an index
    is melted into `statistic`/`value`. That way a tool added to careless
    later needs no change here.
    """
    import csv as _csv

    keys = cfg.get("keys", {})
    method = keys.get("method", "integrator")
    dataset = keys.get("dataset", "hewl_1118")
    rows = []
    for tool, path, corr in written:
        if not path.is_file():
            continue
        with open(path, newline="") as fh:
            for i, rec in enumerate(_csv.DictReader(fh)):
                shell = next(
                    (rec[c] for c in _STATS_SHELL_COLS if rec.get(c)), ""
                )
                group = next(
                    (rec[c] for c in _STATS_GROUP_COLS if rec.get(c) not in
                     (None, "")), ""
                )
                try:
                    shell_bin = int(float(rec.get("bin", i)))
                except (TypeError, ValueError):
                    shell_bin = i
                for col, val in rec.items():
                    if col in _STATS_ID_COLS or val in ("", None):
                        continue
                    try:
                        v = float(val)
                    except (TypeError, ValueError):
                        continue
                    rows.append({
                        "method": method,
                        "dataset": dataset,
                        "epoch": epoch if epoch is not None else "",
                        "tool": tool,
                        # which correlation careless computed, empty for a
                        # tool that does not take `-m`. Not folded into
                        # `statistic`, which already names the column within
                        # a tool's own CSV, and not into `method`, which is
                        # the arm.
                        "correlation": corr,
                        "statistic": col,
                        "bin": shell_bin + 1,
                        "shell": shell,
                        "group": group,
                        "value": v,
                    })
    if not rows:
        print(f"stats    : nothing to tidy into {tidy}")
        return
    with open(tidy, "w", newline="") as fh:
        w = _csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"stats    : {tidy} ({len(rows)} rows from {len(written)} tools)")


def refine_dir_name(base: str, tag: str | None) -> str:
    """`<base>_refine`, or `<base>_refine_<tag>` with --refine-tag."""
    return f"{base}_refine_{tag}" if tag else f"{base}_refine"


def step_phenix(cfg, merged: Path, work_dir: Path, dry) -> Path:
    """Two-pass phenix.refine, matching the Laue refinement recipe.

    Pass 1 refines the reference model against the merged data; pass 2 picks
    up pass 1's data and model and reuses its R-free flags.

    With `phenix.rfree` set, both passes instead read that one flag set, which
    is what makes two runs comparable: the generating form holds out a
    different subset of every MTZ, worth about 0.008 in $R_\\mathrm{free}$ on
    weak Laue data.
    """
    pcfg = cfg.get("phenix", {})
    for key in ("env", "eff1", "eff2", "pdb"):
        if not pcfg.get(key):
            raise SystemExit(f"phenix.{key} is not set in the pipeline config")
    rfree = pcfg.get("rfree")
    prefix = pcfg.get("prefix", "refined")
    refine1 = work_dir / "refine1"
    refine2 = work_dir / "refine2"
    if not dry:
        refine1.mkdir(parents=True, exist_ok=True)
        refine2.mkdir(parents=True, exist_ok=True)

    # phenix 2.0 effs carry their own files, because the labels that select a
    # column live in the same data_manager block as the file they select from
    # and a command-line file= opens a fresh block instead. A 1.20 eff names
    # no files, so those still take the override form.
    # An explicit high-resolution cutoff, applied to BOTH passes. Off by
    # default, so every existing call refines whatever the MTZ carries.
    #
    # It is for comparing a model with a reference whose merge reaches a
    # different limit: the laue.integrate reference for hewl_1118 merges
    # 13,405 reflections to 1.60 A where the gate arms merge 11,540 to
    # 1.70 A, and refining each to its own limit lets the reference bring
    # 16% more data to its own R-free. The domain has to be fixed by a
    # neutral criterion before the comparison, not chosen by whichever
    # number is being read.
    # The two eff forms put the data in different scopes, so the cutoff has
    # a different name in each: phenix 2.0 reads the data through
    # `data_manager.fmodel.xray_data`, and `refinement.input.xray_data` --
    # the 1.x name -- is rejected outright as an unrecognized parameter.
    dmin = pcfg.get("d_min")
    res = res_1x = ""
    if dmin is not None:
        res = f"data_manager.fmodel.xray_data.high_resolution={float(dmin)} "
        res_1x = f"refinement.input.xray_data.high_resolution={float(dmin)} "

    subs1 = {"MTZFILE": merged, "MODELFILE": pcfg["pdb"]}
    if rfree:
        subs1["FREEFILE"] = rfree
    if not dry and phenix.eff_takes_substitution(pcfg["eff1"]):
        eff1 = phenix.render_eff(pcfg["eff1"], refine1 / "refine.eff", **subs1)
        pass1 = f'phenix.refine "{eff1}" {res}'.rstrip()
    else:
        pass1 = (
            f'phenix.refine "{Path(pcfg["eff1"]).resolve()}" '
            f'refinement.input.xray_data.file_name="{merged.resolve()}" '
            f'refinement.input.pdb.file_name="{Path(pcfg["pdb"]).resolve()}" '
            + (f"{phenix.rfree_overrides(rfree)} " if rfree else "")
            + res_1x
            + f"refinement.output.prefix={prefix} --overwrite"
        )
    run(in_env(pass1, pcfg["env"]), cwd=refine1, dry=dry)

    # pass 1's MTZ carries both the data and the R-free set it generated, so
    # pass 2 holds out the same reflections. phenix writes that `_data.mtz`
    # only to export flags it generated itself, so with a fixed set there is
    # none and pass 2 re-reads the merged data -- the same data and the same
    # test set in both passes, as the mono chain does.
    data = merged if rfree else refine1 / f"{prefix}_data.mtz"
    model = refine1 / f"{prefix}_1.pdb"
    subs2 = {"MTZFILE": data, "MODELFILE": model}
    if rfree:
        subs2["FREEFILE"] = rfree
    if not dry and phenix.eff_takes_substitution(pcfg["eff2"]):
        eff2 = phenix.render_eff(pcfg["eff2"], refine2 / "refine.eff", **subs2)
        pass2 = f'phenix.refine "{eff2}" {res}'.rstrip()
    else:
        pass2 = (
            f'phenix.refine "{Path(pcfg["eff2"]).resolve()}" '
            f'refinement.input.xray_data.file_name="{data}" '
            f'refinement.input.pdb.file_name="{model}" '
            + (
                f"{phenix.rfree_overrides(rfree)} "
                if rfree
                else f'refinement.input.xray_data.r_free_flags.file_name="{data}" '
            )
            + res_1x
            + f"refinement.output.prefix={prefix} --overwrite"
        )
    run(in_env(pass2, pcfg["env"]), cwd=refine2, dry=dry)
    return refine2


def refined_output(refine_dir: Path, prefix: str, suffix: str) -> Path:
    """The highest-serial phenix output in `refine_dir`, e.g. refined_2.pdb.

    phenix.refine increments the serial from the input model, so the second
    pass reads `refined_1.pdb` and writes `refined_2.pdb`. Globbing for the
    highest serial keeps this correct however many passes run, instead of
    hard-coding one.
    """
    files = list(refine_dir.glob(f"{prefix}_[0-9]*{suffix}"))
    if not files:
        return refine_dir / f"{prefix}_2{suffix}"  # expected name, dry runs

    def serial(path: Path) -> int:
        stem = path.name[len(prefix) + 1 : -len(suffix)]
        return int(stem) if stem.isdigit() else -1

    return max(files, key=serial)


def step_peaks(cfg, refine2: Path, merged: Path, dry) -> None:
    """Anomalous peaks from the refined model, plus CCanom on the xval data.

    Two peak measures, because they answer different questions and only one
    of them feeds the plotting suite:

    - `rs.find_peaks` writes the one-row-per-site table that `plot_peaks.py`
      reads (`seqid`, `peakz`), so it is the default.
    - `anomalous_peak_heights.py` samples the ANOM map at the model's S and I
      sites and averages over symmetry mates. It writes a two-row transposed
      CSV, which is what the earlier laue-dials runs used, so it is kept for
      comparability under a separate name.
    """
    pcfg = cfg.get("peaks", {})
    method = pcfg.get("method", "find_peaks")
    prefix = cfg.get("phenix", {}).get("prefix", "refined")
    mtz = refined_output(refine2, prefix, ".mtz")
    pdb = refined_output(refine2, prefix, ".pdb")
    out_dir = refine2.parent

    if method in ("find_peaks", "both"):
        # phenix 2.0 writes the anomalous phase as PANOM where 1.20 wrote
        # PHANOM, and naming the wrong one makes rs.find_peaks raise
        # `KeyError: None of [Index(['PHANOM'])]`. Read it off the MTZ.
        phi = pcfg.get("phi")
        if not phi:
            cols = phenix.anomalous_columns(mtz)
            phi = cols[1] if cols else phenix.PHASE_LABELS[0]
        cmd = (
            f"rs.find_peaks {mtz} {pdb} "
            f"-f {pcfg.get('f', 'ANOM')} -p {phi} "
            f"-z {pcfg.get('z', 5.0)} -o {out_dir / 'peaks.csv'}"
        )
        run(in_env(cmd, pcfg.get("env")), cwd=refine2, dry=dry)

    if method in ("peak_heights", "both"):
        script = pcfg.get("script")
        if not script:
            raise SystemExit("peaks.script is needed for the peak_heights method")
        cmd = (
            f"python {script} {mtz} {Path(pcfg['pdb']).resolve()} "
            f"{pcfg.get('elements', '[S,I]')} {out_dir / 'peak_heights.csv'}"
        )
        run(in_env(cmd, pcfg.get("env")), dry=dry)

    if pcfg.get("ccanom", True):
        xval = merged.with_name(merged.name.replace("_0.mtz", "_xval_0.mtz"))
        if not dry and not xval.exists():
            # a merge careless did not make (a model that merges internally) has
            # no half-dataset file, and CCanom needs one
            print(f"ccanom   : skipped, no {xval.name} beside {merged.name}")
            return
        ccanom = (
            f"careless.ccanom {xval} "
            f"-o {out_dir / 'ccanom.csv'} -i {out_dir / 'ccanom.png'}"
        )
        run(
            in_env(via_python(ccanom), pcfg.get("ccanom_env", "crls")),
            dry=dry,
        )


def main():
    args = parse_args()
    cfg = load_cfg(args.cfg)
    if args.config is not None:
        cfg.setdefault("careless", {})["config"] = args.config
    for key in ("method", "dataset"):
        if getattr(args, key) is not None:
            cfg.setdefault("keys", {})[key] = getattr(args, key)

    if args.careless_seed is not None:
        ccfg = cfg.setdefault("careless", {})
        ccfg["seed"] = args.careless_seed
        ccfg["out_dir"] = f"{ccfg.get('out_dir', 'scaling')}_seed{args.careless_seed}"

    if args.phenix_dmin is not None:
        cfg.setdefault("phenix", {})["d_min"] = args.phenix_dmin
    if args.phenix_pdb is not None:
        cfg.setdefault("phenix", {})["pdb"] = str(args.phenix_pdb.resolve())
    if args.phenix_eff1 is not None:
        cfg.setdefault("phenix", {})["eff1"] = str(args.phenix_eff1.resolve())
    if args.phenix_eff2 is not None:
        cfg.setdefault("phenix", {})["eff2"] = str(args.phenix_eff2.resolve())
    pcfg_over = cfg.setdefault("predict", {})
    if args.predict_env is not None:
        pcfg_over["env"] = args.predict_env
    if args.predict_export is not None:
        pcfg_over["export"] = args.predict_export
    if args.predict_config is not None:
        pcfg_over["config"] = str(args.predict_config.resolve())

    # A chain that scaled outside this pipeline has no run directory to
    # resolve, so `--out-base` names the careless output itself.
    # Everything upstream of the merge already happened; `stats`, `phenix`
    # and `peaks` all read the merge and need no run directory, so all
    # three can run here. `stats` alone remains the default, which is what
    # --out-base did when it ran nothing else.
    #
    # This is the path a reference integrator and PDZ2 take: both merge
    # outside the pipeline, and refining them through the pipeline's own
    # phenix step is what puts them on the SAME flag set and the same two
    # passes as every arm they are compared with.
    if args.out_base is not None:
        out_base = args.out_base.resolve()
        steps = [s for s in (args.steps or "stats").split(",") if s]
        unknown = [s for s in steps if s not in ALL_STEPS]
        if unknown:
            raise SystemExit(f"unknown step(s) {unknown}; have {ALL_STEPS}")
        for s in ("predict", "careless"):
            if s in steps:
                raise SystemExit(
                    f"--out-base names an already-merged careless output, "
                    f"so `{s}` cannot run from it; drop it from --steps"
                )
        print(f"out base : {out_base}")
        print(f"steps    : {', '.join(steps)}")
        merged = Path(f"{out_base}_0.mtz")
        work_dir = out_base.parent / refine_dir_name(out_base.name, args.refine_tag)
        refine2 = None
        if "stats" in steps:
            step_stats(cfg, out_base, args.epoch, args.dry_run)
        if "phenix" in steps:
            if not args.dry_run and not merged.is_file():
                raise SystemExit(f"no merged MTZ at {merged}")
            refine2 = step_phenix(cfg, merged, work_dir, args.dry_run)
        if "peaks" in steps:
            step_peaks(cfg, refine2 or work_dir / "refine2", merged,
                       args.dry_run)
        print("\ndone")
        return 0

    if args.mtz is not None:
        steps = [s for s in (args.steps or "careless,stats,phenix,peaks").split(",") if s]
        unknown = set(steps) - set(ALL_STEPS)
        if unknown:
            raise SystemExit(f"unknown steps: {sorted(unknown)}")
        if "predict" in steps:
            raise SystemExit("--mtz names an existing unmerged MTZ; drop predict from --steps")
        mtz = args.mtz.resolve()
        if not args.dry_run and not mtz.is_file():
            raise SystemExit(f"no MTZ at {mtz}")
        print(f"mtz      : {mtz}")
        print(f"steps    : {', '.join(steps)}")
        print(f"careless : config {cfg.get('careless', {}).get('config', 4)}")
        process_one(cfg, mtz, steps, args)
        print("\ndone")
        return 0

    if args.run_dir is None:
        raise SystemExit("--run-dir is required unless --out-base or --mtz is given")
    run_dir = args.run_dir.resolve()
    steps = [s for s in (args.steps or ",".join(ALL_STEPS)).split(",") if s]
    unknown = set(steps) - set(ALL_STEPS) - set(OPTIONAL_STEPS)
    if unknown:
        raise SystemExit(f"unknown steps: {sorted(unknown)}")

    print(f"run dir  : {run_dir}")
    print(f"steps    : {', '.join(steps)}")
    if args.merged_model:
        run_merged_model(cfg, run_dir, steps, args)
        print("\ndone")
        return 0
    print(f"careless : config {cfg.get('careless', {}).get('config', 4)}")

    if "predict" in steps:
        step_predict(cfg, run_dir, args.dry_run)

    if {"careless", "stats", "phenix", "peaks", "model"} & set(steps):
        targets = downstream_mtzs(cfg, run_dir, args)
        if len(targets) > 1:
            print(f"scoring  : {len(targets)} epochs: "
                  f"{', '.join(str(epoch_of(m)) for m in targets)}")
        for mtz in targets:
            process_one(cfg, mtz, steps, args)

    print("\ndone")
    return 0


def run_merged_model(cfg, run_dir: Path, steps, args) -> None:
    """The chain for a model that merges internally: its merged MTZ goes straight to phenix.

    Per selected checkpoint (`predict.epoch`, as for the unmerged chain), predict writes
    `<pred_dir>/epoch_XXXX/merged.mtz` with `integrator.cli.pred --write-merged-mtz`
    (`finalize_merge` over the whole dataset, then the writer); it is copied to
    `merged_score/merged_0.mtz`, the `<base>_0.mtz` name the phenix and peaks steps
    read, and those run beside it. careless and stats do not apply and are skipped.
    """
    import shutil

    pcfg = cfg.get("predict", {})
    pred_dir = predictions_dir(run_dir, getattr(args, "pred_dir", None))
    try:
        ckpts = checkpoints_for(run_dir, pcfg.get("epoch", "last")) or []
    except (OSError, KeyError):
        ckpts = []
    if args.epoch is not None:
        ckpts = [c for c in ckpts if epoch_of(c) == args.epoch]
    if not ckpts:
        raise SystemExit(f"no checkpoint selected under {run_dir}")
    skipped = [s for s in steps if s in ("careless", "stats")]
    if skipped:
        print(f"merged   : skipping {skipped}; the model merged its own data")
    for ckpt in ckpts:
        e = epoch_of(ckpt)
        rb = getattr(args, "merged_export", "posterior") == "rb"
        dof = getattr(args, "merged_rb_student_t_dof", None) if rb else None
        smin = getattr(args, "merged_rb_min_scale_frac", None) if rb else None
        d2 = bool(getattr(args, "merged_rb_lorentz_d2", False)) and rb
        hsplit = getattr(args, "merged_rb_harmonic_split", None) if rb else None
        em = hsplit == "em"
        rb_name = ("merged_rb" + (f"_t{dof:g}" if dof is not None else "")
                   + (f"_s{smin:g}" if smin is not None else "") + ("_d2" if d2 else "") + ("_em" if em else ""))
        mtz = pred_dir / f"epoch_{e:04d}" / (f"{rb_name}.mtz" if rb else "merged.mtz")
        if "predict" in steps:
            cmd = (f"python -m integrator.cli.pred -v --run-dir {run_dir} --ckpt {ckpt} "
                   f"--write-merged-mtz merged.mtz" + (f" --write-merged-rb-mtz {rb_name}.mtz" if rb else "")
                   + (f" --merged-rb-student-t-dof {dof:g} --write-merged-rb-obs" if dof is not None else "")
                   + (" --write-merged-rb-obs" if rb and dof is None and getattr(args, "merged_rb_obs", False) else "")
                   + (f" --merged-rb-min-scale-frac {smin:g}" if smin is not None else "")
                   + (" --merged-rb-lorentz-d2" if d2 else "")
                   + (" --merged-rb-harmonic-split em" if em else ""))
            run(in_env(cmd, pcfg.get("env")), dry=args.dry_run)
        work = mtz.parent / (rb_name.replace("merged_rb", "merged_score_rb") if rb else "merged_score")
        merged = work / "merged_0.mtz"
        if not args.dry_run:
            if not mtz.exists():
                raise SystemExit(f"{mtz} does not exist; run the predict step")
            work.mkdir(parents=True, exist_ok=True)
            shutil.copy2(mtz, merged)
        work_dir = work / refine_dir_name("merged", args.refine_tag)
        print(f"\nmerged   : {mtz}")
        refine2 = None
        if "phenix" in steps:
            refine2 = step_phenix(cfg, merged, work_dir, args.dry_run)
        if "peaks" in steps:
            step_peaks(cfg, refine2 or work_dir / "refine2", merged, args.dry_run)
        if "model" in steps:
            step_model(cfg, run_dir, merged, work_dir, args.dry_run)


def downstream_mtzs(cfg, run_dir: Path, args) -> list[Path]:
    """The unmerged MTZs the chain runs on, in epoch order.

    This follows the same scope `predict` used rather than taking whatever
    MTZ sits highest on disk. Under `every:<n>` predict writes one MTZ per
    selected checkpoint, and scaling only the highest would quietly report a
    single epoch as though the trajectory had been scored.
    """
    pred_dir = predictions_dir(run_dir, getattr(args, "pred_dir", None))
    if args.epoch is not None:
        return [find_mtz(pred_dir, args.epoch, allow_missing=args.dry_run)]
    scope = cfg.get("predict", {}).get("epoch", "last")
    try:
        ckpts = None if scope == "all" else checkpoints.select(run_dir, scope)
    except (OSError, KeyError, ValueError):
        ckpts = None
    if not ckpts:
        # no run yet, or "all": fall back to what predict has written
        return [find_mtz(pred_dir, None, allow_missing=args.dry_run)]
    out = []
    for c in ckpts:
        e = epoch_of(c)
        expected = pred_dir / f"epoch_{e:04d}" / f"preds_epoch_{e:04d}.mtz"
        out.append(expected if (expected.exists() or args.dry_run)
                   else find_mtz(pred_dir, e, allow_missing=False))
    return out


def process_one(cfg, mtz: Path, steps, args) -> None:
    """Scale, score, refine and peak-pick one epoch's unmerged MTZ."""
    print(f"\nunmerged : {mtz}")
    if args.dry_run and not mtz.exists():
        print("           (does not exist yet; predict writes it)")
    ccfg = cfg.get("careless", {})
    config = int(ccfg.get("config", 4))
    scaling_dir = mtz.parent / ccfg.get("out_dir", "scaling")
    out_base = scaling_dir / f"config{config}"
    merged = scaling_dir / f"config{config}_0.mtz"
    work_dir = scaling_dir / refine_dir_name(f"config{config}", args.refine_tag)
    refine2 = None

    if "careless" in steps:
        merged = step_careless(cfg, mtz, args.dry_run)
    if "stats" in steps:
        step_stats(cfg, out_base, epoch_of(mtz), args.dry_run)
    if "phenix" in steps:
        refine2 = step_phenix(cfg, merged, work_dir, args.dry_run)
    if "peaks" in steps:
        step_peaks(cfg, refine2 or work_dir / "refine2", merged, args.dry_run)
    if "model" in steps:
        step_model(cfg, args.run_dir.resolve(), merged, work_dir, args.dry_run)


def step_model(cfg, run_dir: Path, merged: Path, work_dir: Path, dry) -> None:
    """Score the atomic model an svae_refinement run refined, beside phenix's.

    1. `dump_refinement_trajectory.py` writes the run's last checkpoint as
       `<work_dir>/model/final_<name>.pdb` (and the trajectory beside it);
    2. phenix scores that model against the same merge and R-free flags as
       pass 2, through pass 2's eff with zero macro-cycles: bulk solvent and
       scale are fitted, the model is not moved, so R-work and R-free are the
       model's own, and a RESULT line (`metrics.emit_result`) records them as
       `<run>_own_atoms`, variant F;
    3. with `model.truth` (a simulation's true model), the starting model, the
       run's atoms and phenix's pass-2 model are each compared with it by
       `score_models_vs_truth.py` into `<work_dir>/model/models_vs_truth.csv`.

    Config block `model:`: `env` (default predict.env; needs SFC-free torch
    only, so integrator-cuda-dev works), `truth` (optional), `dataset`
    (default the run directory's name).
    """
    import re

    from integrator.utils import metrics

    mcfg = cfg.get("model", {}) or {}
    pcfg = cfg.get("phenix", {})
    env = mcfg.get("env") or cfg.get("predict", {}).get("env")
    name = run_dir.name
    dataset = mcfg.get("dataset", name)
    out = work_dir / "model"
    score_dir = out / "score"
    if not dry:
        score_dir.mkdir(parents=True, exist_ok=True)
    repo = Path(__file__).resolve().parents[2]
    truth = mcfg.get("truth")

    dump = (f"python {repo}/scripts/figures/dump_refinement_trajectory.py {name}={run_dir} "
            f"--start {Path(pcfg['pdb']).resolve()} --dataset {dataset} --out {out}"
            + (f" --truth {Path(truth).resolve()}" if truth else ""))
    run(in_env(dump, env), dry=dry)
    final = out / f"final_{name}.pdb"

    subs = {"MTZFILE": merged, "MODELFILE": final}
    if pcfg.get("rfree"):
        subs["FREEFILE"] = pcfg["rfree"]
    if dry:
        print(f"\n$ phenix.refine <eff2 with MODELFILE={final}, number_of_macro_cycles = 0>  (cwd {score_dir})")
    else:
        if not phenix.eff_takes_substitution(pcfg["eff2"]):
            raise SystemExit("step model needs a phenix 2.0 eff2 with $MODELFILE substitution")
        eff = phenix.render_eff(pcfg["eff2"], score_dir / "refine.eff", **subs)
        text = Path(eff).read_text()
        text, n = re.subn(r"number_of_macro_cycles\s*=\s*\d+", "number_of_macro_cycles = 0", text, count=1)
        if not n:
            raise SystemExit(f"{pcfg['eff2']} sets no number_of_macro_cycles to zero")
        Path(eff).write_text(text)
        run(in_env(f'phenix.refine "{eff}"', pcfg["env"]), cwd=score_dir, dry=dry)
        logs = sorted(score_dir.glob("*_[0-9]*.log"))
        res = metrics.refinement_from_phenix_log(logs[-1]) if logs else None
        if res:
            # the variant is the refined column (careless's merge is refined on F);
            # that these are the run's own atoms is in the label
            print(metrics.emit_result(f"{name}_own_atoms", "F", res["r_work"], res["r_free"]))
        else:
            print(f"step model: no phenix result under {score_dir}")

    if truth:
        refine2 = work_dir / "refine2"
        phen = refined_output(refine2, pcfg.get("prefix", "refined"), ".pdb")
        models = [f"start={Path(pcfg['pdb']).resolve()}", f"own={final}"]
        if dry or phen.exists():
            models.append(f"phenix={phen}")
        cmd = (f"python {repo}/scripts/sim_truth/score_models_vs_truth.py --truth {Path(truth).resolve()} "
               f"--method {name} --dataset {dataset} --out {out / 'models_vs_truth.csv'} " + " ".join(models))
        run(in_env(cmd, env), dry=dry)


if __name__ == "__main__":
    sys.exit(main())
