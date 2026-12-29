import argparse
import logging
import re

from integrator.io.pred_io import write_refl_from_preds
from integrator.cli.utils.run_layout import resolve_run
from integrator.cli.utils.logger import setup_logging
from integrator.io.mtz_io import write_mtz_from_preds

logger = logging.getLogger(__name__)


def _match_profile_basis_dim(config: dict, state_dict: dict) -> None:
    """Pin the learned_basis_profile latent_dim to match the checkpoint.

    The surrogate's basis dim is set by the warmstart basis file at train time.
    At predict time `skip_warmstart` drops that file, so without an explicit
    `latent_dim` the dim defaults (e.g. 8) and `load_state_dict` fails with a
    size mismatch. The checkpoint's `surrogates.qp.decoder.weight` is
    (output_dim, latent_dim), so we read latent_dim from it and inject it.

    Only `latent_dim` is touched: `input_dim` (= encoder output width) and
    `output_dim` come from the config and must stay honest, so a genuine
    config/encoder mismatch still surfaces as a clear load error.
    """
    qp = config.get("surrogates", {}).get("qp")
    if not isinstance(qp, dict) or qp.get("name") != "learned_basis_profile":
        return
    w = state_dict.get("surrogates.qp.decoder.weight")
    if w is None:
        return
    latent_dim = int(w.shape[1])
    qp.setdefault("args", {})["latent_dim"] = latent_dim
    logger.info("Set qp latent_dim=%d to match checkpoint", latent_dim)


def _load_checkpoint_tolerant(integrator, state_dict: dict, may_be_missing: tuple[str, ...] = ()) -> None:
    """Load a checkpoint, dropping weights for modules the model no longer has.

    `may_be_missing` lists key prefixes the model may hold that the checkpoint lacks
    (the atoms of svae_merging_refinement, built from its pdb, when the checkpoint is
    its parent's); any other missing key raises.
    """
    model_keys = set(integrator.state_dict().keys())
    extra = [k for k in state_dict if k not in model_keys]
    if extra:
        preview = ", ".join(extra[:6]) + (" ..." if len(extra) > 6 else "")
        logger.warning(
            "Dropping %d checkpoint key(s) absent from the model: %s",
            len(extra),
            preview,
        )
    filtered = {k: v for k, v in state_dict.items() if k in model_keys}
    result = integrator.load_state_dict(filtered, strict=False)
    missing = [k for k in result.missing_keys if not k.startswith(may_be_missing)]
    if missing:
        raise RuntimeError(
            "Checkpoint is missing weights the model requires: "
            f"{missing}"
        )


def parse_args():
    parser = argparse.ArgumentParser(
        description="Predict from a set of pytorch.ckpt files"
    )
    parser.add_argument(
        "--run-dir",
        type=str,
        required=False,
        help="Path to dir containing config.yaml file",
    )
    parser.add_argument(
        "--write-refl",
        action="store_true",
        help="Write predictions as a .refl file",
    )
    parser.add_argument(
        "--write-mtz",
        type=str,
        help="Write predictions as an .mtz file; for polychromatic data only",
    )
    parser.add_argument(
        "--write-merged-mtz",
        type=str,
        default=None,
        help="Write merged MTZ from scaling model checkpoint (e.g. merged.mtz)",
    )
    parser.add_argument(
        "--write-merged-rb-mtz",
        type=str,
        default=None,
        help="With --write-merged-mtz, also write the merged rb export under this name "
        "(integrator.cli.utils.merged_rb): the model's profile, background and scale, "
        "a joint (J, b) profile fit per observation at weights from the merged value, "
        "and a GLS merge charging the scale's own error, estimated per shell. Linear in "
        "the counts and free of the Wilson prior; F by French-Wilson. Off by default.",
    )
    parser.add_argument(
        "--write-merged-rb-obs",
        action="store_true",
        help="With --write-merged-rb-mtz, also write the rb export's per-observation fit "
        "(refl_ids, image_num, H, K, L, wavelength, asu_id, d, scale, J, y = J / s, "
        "v_stat, v, x_h) beside it as <name>.obs.csv. Written even when the MTZ exists, "
        "which is then left as it is. Off by default.",
    )
    parser.add_argument(
        "--merged-rb-student-t-dof",
        type=float,
        default=None,
        help="With --write-merged-rb-mtz, merge each reflection's observations as "
        "Student-t with this many degrees of freedom (iteratively reweighted, as careless's "
        "--studentt-likelihood-dof) instead of the Gaussian GLS, so observations far from "
        "their mates lose weight. Give the export its own name. Off by default.",
    )
    parser.add_argument(
        "--merged-rb-min-scale-frac",
        type=float,
        default=None,
        help="With --write-merged-rb-mtz, leave out of the merge the observations whose "
        "scale is below this fraction of the median scale (merged_rb.merge min_scale_frac), "
        "e.g. 0.01 for a scale model that switches a shadowed region off. Give the export "
        "its own name. Off by default.",
    )
    parser.add_argument(
        "--merged-rb-lorentz-d2",
        action="store_true",
        help="With --write-merged-rb-mtz, merge J / (s d^2): the scale times the d^2 of the "
        "Laue Lorentz factor, which the likelihood cannot separate from I_h "
        "(merged_rb.merge lorentz_d2). Give the export its own name. Off by default.",
    )
    parser.add_argument(
        "--merged-rb-harmonic-split",
        choices=["backfit", "em"],
        default="backfit",
        help="With --write-merged-rb-mtz and a model that supplies harmonic orders, how a spot's "
        "J is shared among them (merged_rb.merge harmonic_split): backfit, J minus the other "
        "orders at their merged values; em, the model's Multinomial split. Give the export its "
        "own name. Default backfit.",
    )
    parser.add_argument(
        "--refine-atoms",
        type=str,
        default=None,
        help="Refine an atomic model against the merged rb estimate of each checkpoint "
        "and write it under this directory name in the epoch's prediction dir "
        "(refined.pdb, atom_refinement.csv). Needs an integrator with refine_atoms_now "
        "(svae_merging_refinement); --refine-config supplies its config when the run "
        "trained the parent class, whose checkpoint it loads (training is identical).",
    )
    parser.add_argument(
        "--refine-config",
        type=str,
        default=None,
        help="With --refine-atoms: the svae_merging_refinement config to build the model from.",
    )
    parser.add_argument(
        "--no-finalize-merge",
        action="store_true",
        help="For merging models, skip the post-training full-dataset merge "
        "pass and use the (stale) EMA buffers from the checkpoint instead.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        help="Integer value specifying the size of each training batch",
    )
    parser.add_argument(
        "--epoch",
        type=int,
        default=None,
        help="Process only the checkpoint for this epoch (single-checkpoint mode)",
    )
    parser.add_argument(
        "--last",
        action="store_true",
        help="Process only the highest-epoch checkpoint (single-checkpoint mode)",
    )
    parser.add_argument(
        "--ckpt",
        type=str,
        default=None,
        help="Process only this explicit .ckpt path (overrides --epoch/--last and "
        "the run_metadata checkpoint search)",
    )
    parser.add_argument(
        "--save-preds-as",
        type=str,
        default="parquet",
        help="Filetype to save predictions as. Support for .h5, .pt, and .parquet",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="count",
        default=0,
        help="Increase verbosity (-v = INFO, -vv = DEBUG)",
    )

    return parser.parse_args()


def _write_merged_rb(integrator, data_loader, metadata_path, crystal_yaml, out_path,
                     obs_path=None, write_mtz=True, student_t_dof=None, min_scale_frac=None,
                     lorentz_d2=False, harmonic_split="backfit"):
    """The merged rb export of a merging model (`integrator.cli.utils.merged_rb`).

    With `obs_path`, also the last pass's per-observation fit as a CSV (identifiers,
    J, y = J / s, variances, the scale and the merged value), for scoring the scale
    and the observation fits against a simulation's truth. `write_mtz=False` writes
    only that table, leaving an existing MTZ and its eta table untouched.
    `student_t_dof` merges by Student-t instead of the Gaussian GLS (`merged_rb.merge`);
    `min_scale_frac` leaves out observations whose scale is below that fraction of the median;
    `lorentz_d2` merges J / (s d^2); `harmonic_split` shares a spot's J among its harmonic orders.
    """
    import csv
    from pathlib import Path

    import torch

    import gemmi
    import numpy as np
    import yaml as _yaml

    from integrator.cli.utils.merged_mtz_writer import _finalize_merged_mtz, _load_asu_hkl
    from integrator.cli.utils.merged_rb import collect_observations, french_wilson, merge

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    integrator.to(device)
    try:
        loader = data_loader.predict_dataloader(grouped=True)
    except TypeError:
        loader = data_loader.predict_dataloader()
    logger.info("merged rb: collecting observations")
    obs, x_model = collect_observations(integrator, loader, device)
    res = merge(obs, len(x_model), x_model, device=str(device), return_obs=obs_path is not None,
                student_t_dof=student_t_dof, min_scale_frac=min_scale_frac, lorentz_d2=lorentz_d2,
                harmonic_split=harmonic_split)
    if obs_path is not None:
        tab = res.obs_table
        with open(obs_path, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(list(tab))
            w.writerows(zip(*(np.asarray(v).tolist() for v in tab.values()), strict=True))
        logger.info("merged rb: wrote %s", obs_path)
    if not write_mtz:
        return
    # a model whose ids extend the dataset's table (svae_merging_lorentz_d2_harmonic) names its own
    table = getattr(integrator, "asu_id_to_hkl_path", None)
    table = Path(table) if table else None
    hkl = _load_asu_hkl(table or metadata_path.parent / "asu_id_to_hkl.pt")
    crystal = _yaml.safe_load(Path(crystal_yaml).read_text())
    cell = gemmi.UnitCell(*crystal["cell"])
    sg = gemmi.SpaceGroup(str(crystal.get("space_group", "P1")).split("(")[0].strip())
    seen = res.n_obs > 0
    F = np.zeros_like(res.I)
    sigF = np.zeros_like(res.I)
    F[seen], sigF[seen] = french_wilson(hkl[seen], res.I[seen], res.sigI[seen], cell, sg)
    _finalize_merged_mtz(F, sigF, res.I, res.sigI, seen=seen, metadata_path=metadata_path,
                         crystal_yaml_path=Path(crystal_yaml), out_path=out_path,
                         asu_id_to_hkl_path=table)
    with open(Path(out_path).with_suffix(".eta.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["shell", "inv_d2_lo", "inv_d2_hi", "eta"])
        for k, e in enumerate(res.eta):
            w.writerow([k, res.shell_edges[k], res.shell_edges[k + 1], e])
    logger.info("merged rb: wrote %s; eta per shell %s", out_path, np.round(res.eta, 3).tolist())


def _refine_atoms(args, config, ckpt, data_loader, out_dir):
    """`--refine-atoms`: the epoch-end atom step of svae_merging_refinement on one checkpoint."""
    import csv
    from pathlib import Path

    import torch

    from integrator.model.scaling.atom_refinement import write_pdb
    from integrator.utils import construct_integrator, load_config

    out_dir = Path(out_dir)
    if (out_dir / "refined.pdb").exists():
        logger.info("refine atoms: %s exists, skipping", out_dir / "refined.pdb")
        return
    rcfg = load_config(args.refine_config) if args.refine_config else config
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_ = torch.load(ckpt.as_posix(), map_location=device)
    _match_profile_basis_dim(rcfg, ckpt_["state_dict"])
    model = construct_integrator(rcfg, skip_warmstart=True)
    if not hasattr(model, "refine_atoms_now"):
        raise ValueError(f"--refine-atoms needs svae_merging_refinement, got {rcfg['integrator']['name']}")
    # a parent (svae_merging) checkpoint has no atoms: they start from pdb_path
    _load_checkpoint_tolerant(model, ckpt_["state_dict"], may_be_missing=("atoms.", "restraints."))
    model.to(device)
    loader = data_loader.predict_dataloader(grouped=True)
    hist = model.refine_atoms_now(loader, Path(config["data_loader"]["args"]["data_dir"]))
    out_dir.mkdir(parents=True, exist_ok=True)
    a = model.atoms
    write_pdb(rcfg["integrator"]["args"]["pdb_path"], a.atom_pos_mu.detach().cpu().numpy(),
              a.atom_b_iso.detach().cpu().numpy(), out_dir / "refined.pdb")
    with open(out_dir / "atom_refinement.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(hist[-1]))
        w.writeheader()
        w.writerows(hist)
    logger.info("refine atoms: wrote %s; last cycle %s", out_dir, hist[-1])


def main():
    from pathlib import Path

    import torch

    torch.set_float32_matmul_precision("high")

    import yaml

    from integrator.callbacks import BatchPredWriter
    from integrator.utils import (
        construct_data_loader,
        construct_integrator,
        construct_trainer,
        inject_binning_labels,
        load_config,
    )

    # Get args
    args = parse_args()

    # setup logger
    setup_logging(args.verbose)

    logger.info("Run directory: %s", args.run_dir)
    logger.info("CUDA available: %s", torch.cuda.is_available())
    logger.info("Starting Predictions")

    # run dir
    run_dir = Path(args.run_dir)

    # Either run layout: run_metadata.yaml, or the config_log.yaml + files/
    # that `integrator.cli.train --run-dir` writes.
    config_path, log_dir = resolve_run(run_dir)
    config = load_config(config_path)

    # writing prediction directories
    wandb_dir = log_dir.parent
    pred_dir = wandb_dir / "predictions"
    pred_dir.mkdir(exist_ok=True)

    epoch_re = re.compile(r"epoch=(\d+)")

    # list of .ckpt files (optionally narrowed to a single checkpoint)
    if args.ckpt:
        checkpoints = [Path(args.ckpt)]
        if not checkpoints[0].exists():
            raise FileNotFoundError(f"--ckpt not found: {args.ckpt}")
    else:
        checkpoints = sorted(log_dir.glob("**/epoch*.ckpt"))
        if args.epoch is not None:
            checkpoints = [
                c
                for c in checkpoints
                if (m := epoch_re.search(c.name))
                and int(m.group(1)) == args.epoch
            ]
            if not checkpoints:
                raise ValueError(
                    f"No checkpoint with epoch={args.epoch} found under {log_dir}"
                )
        elif args.last:
            parsed = [
                (int(m.group(1)), c)
                for c in checkpoints
                if (m := epoch_re.search(c.name))
            ]
            if not parsed:
                raise ValueError(f"No epoch*.ckpt found under {log_dir}")
            checkpoints = [max(parsed, key=lambda t: t[0])[1]]
    logger.info("Found %d checkpoint(s) to process", len(checkpoints))

    # load data
    data_loader = construct_data_loader(config)
    data_loader.setup()
    inject_binning_labels(data_loader, config)

    # path to input refl file (only needed for --write-refl)
    refl_file = config.get("output", {}).get("refl_file")
    if args.write_refl and not refl_file:
        raise ValueError(
            "--write-refl requires 'output.refl_file' in the YAML config"
        )

    for ckpt in checkpoints:
        # Finding checkpoint epoch
        m = epoch_re.search(ckpt.name)
        if not m:
            raise ValueError(f"Could not parse epoch from {ckpt.name}")
        epoch = int(m.group(1))

        # logger
        logger.info("Processing checkpoint: %s", ckpt.name)
        logger.debug("Checkpoint path: %s", ckpt)
        logger.info("Epoch: %d", epoch)

        # Writing epoch prediction dir
        ckpt_dir = pred_dir / f"epoch_{epoch:04d}"

        ckpt_dir.mkdir(parents=True, exist_ok=True)

        # Skip inference if only --write-merged-mtz is requested
        # (it reads from the checkpoint directly, not from predictions)
        needs_inference = args.write_refl or args.write_mtz
        only_merged = args.write_merged_mtz and not needs_inference

        has_preds = any(ckpt_dir.glob("preds_epoch_*"))
        if only_merged or has_preds:
            logger.info(
                "Predictions for epoch %d already exist — skipping inference",
                epoch,
            )
        else:
            callbacks = []
            pred_writer = BatchPredWriter(
                output_dir=ckpt_dir,
                write_interval="batch",
                epoch=epoch,
            )
            callbacks.append(pred_writer)

            trainer = construct_trainer(
                config,
                callbacks=callbacks,
                logger=None,
            )

            ckpt_ = torch.load(
                ckpt.as_posix(),
                map_location="cuda" if torch.cuda.is_available() else "cpu",
            )
            # The learned_basis_profile surrogate is sized by the warmstart
            # basis at train time, but skip_warmstart drops that file here, so
            # its dim would silently fall back to the default. Pin it from the
            # checkpoint (its own source of truth) to avoid a size mismatch.
            _match_profile_basis_dim(config, ckpt_["state_dict"])
            integrator = construct_integrator(config, skip_warmstart=True)
            _load_checkpoint_tolerant(integrator, ckpt_["state_dict"])

            if torch.cuda.is_available():
                integrator.to(torch.device("cuda"))

            integrator.eval()
            trainer.predict(
                integrator,
                return_predictions=False,
                dataloaders=data_loader.predict_dataloader(),
            )

        if args.write_refl:
            logger.info("Writing .refl output for epoch %d", epoch)
            write_refl_from_preds(
                ckpt_dir=ckpt_dir,
                refl_file=refl_file,
                epoch=epoch,
                filetype=args.save_preds_as,
            )

        if args.write_mtz:
            from integrator.cli.utils.io import get_pred_files

            logger.info("Writing .mtz output for epoch %d", epoch)
            pred_data = get_pred_files(
                ckpt_dir=ckpt_dir, filetype=args.save_preds_as
            )
            data_dir = Path(config["data_loader"]["args"]["data_dir"])
            # `data_dir`, not `crystal_yaml_path`: the dataset.yaml refactor
            # replaced that argument and this call was never updated, so
            # `--write-mtz` had been raising TypeError. `--write-merged-mtz`
            # below was unaffected, which is why it went unnoticed.
            write_mtz_from_preds(
                pred_data=pred_data,
                metadata_path=data_dir / "metadata.pt",
                data_dir=data_dir,
                out_path=ckpt_dir / args.write_mtz,
            )

        if args.write_merged_mtz:
            data_dir = Path(config["data_loader"]["args"]["data_dir"])
            ref_name = (
                config["data_loader"]["args"]
                .get("shoebox_file_names", {})
                .get("reference", "metadata.pt")
            )
            crystal_yaml = data_dir / "crystal.yaml"
            out_path = ckpt_dir / args.write_merged_mtz
            rb_path = (
                ckpt_dir / args.write_merged_rb_mtz if args.write_merged_rb_mtz else None
            )
            need_merged = not out_path.exists()
            need_rb = rb_path is not None and not rb_path.exists()
            obs_path = (
                rb_path.with_suffix(".obs.csv")
                if rb_path is not None and args.write_merged_rb_obs
                else None
            )
            need_obs = obs_path is not None and not obs_path.exists()
            if need_merged or need_rb or need_obs:
                logger.info("Writing merged .mtz for epoch %d", epoch)
                # The merging models (conjugate/deepsets/amortized) have no
                # hkl_table; their merged intensities come from get_merged_qi()
                # (decoded from EMA buffers). The scaling model reads its
                # lookup table straight from the checkpoint state_dict.
                # Any integrator that merges internally belongs here; the
                # check is by name rather than by capability, so a new merging
                # model that is not listed fails late, at export, with
                # "Cannot detect HKL table type from checkpoint keys."
                merging_models = {
                    "conjugate_merging",
                    "deepsets_merging",
                    "amortized_merging",
                    "svae_merging",
                    "svae_merging_stochastic_scale",
                    "svae_merging_scale_prior",
                    "svae_merging_careless_scale",
                    "svae_merging_careless_scale_log",
                    "svae_merging_bg_gate",
                    "svae_merging_gig",
                    "svae_merging_lorentz_d2",
                    "svae_merging_lorentz_d2_harmonic",
                    "svae_difference_merging",
                    "svae_merging_refinement",
                    "svae_pixel_refinement",
                    "svae_pixel_collapsed_refinement",
                    "svae_pixel_scale_feedback",
                    "hierarchical_svae",
                }
                if config["integrator"]["name"] in merging_models:
                    from integrator.cli.utils.merged_mtz_writer import (
                        write_merged_mtz_from_integrator,
                    )

                    ckpt_ = torch.load(
                        ckpt.as_posix(),
                        map_location=(
                            "cuda" if torch.cuda.is_available() else "cpu"
                        ),
                    )
                    _match_profile_basis_dim(config, ckpt_["state_dict"])
                    integrator = construct_integrator(
                        config, skip_warmstart=True
                    )
                    _load_checkpoint_tolerant(integrator, ckpt_["state_dict"])
                    # Replace the training-time EMA features with a clean merge
                    # over the full dataset using the converged encoder, so the
                    # MTZ reflects the final model (not a stale running average).
                    if hasattr(integrator, "finalize_merge") and (
                        not args.no_finalize_merge
                    ):
                        if torch.cuda.is_available():
                            integrator.to(torch.device("cuda"))
                        logger.info(
                            "Finalizing merge over the dataset with the "
                            "converged encoder"
                        )
                        # Merging integrators need complete HKL groups per
                        # batch; use the grouped predict loader when available.
                        try:
                            finalize_loader = data_loader.predict_dataloader(
                                grouped=True
                            )
                        except TypeError:
                            finalize_loader = data_loader.predict_dataloader()
                        integrator.finalize_merge(finalize_loader)
                    if need_merged:
                        table = getattr(integrator, "asu_id_to_hkl_path", None)
                        write_merged_mtz_from_integrator(
                            integrator=integrator,
                            metadata_path=data_dir / ref_name,
                            crystal_yaml_path=crystal_yaml,
                            out_path=out_path,
                            asu_id_to_hkl_path=Path(table) if table else None,
                        )
                    if need_rb or need_obs:
                        _write_merged_rb(
                            integrator,
                            data_loader,
                            data_dir / ref_name,
                            crystal_yaml,
                            rb_path,
                            obs_path=obs_path if need_obs else None,
                            write_mtz=need_rb,
                            student_t_dof=args.merged_rb_student_t_dof,
                            min_scale_frac=args.merged_rb_min_scale_frac,
                            lorentz_d2=args.merged_rb_lorentz_d2,
                            harmonic_split=args.merged_rb_harmonic_split,
                        )
                elif need_merged:
                    from integrator.cli.utils.merged_mtz_writer import (
                        write_merged_mtz_from_checkpoint,
                    )

                    write_merged_mtz_from_checkpoint(
                        checkpoint_path=ckpt,
                        metadata_path=data_dir / ref_name,
                        crystal_yaml_path=crystal_yaml,
                        out_path=out_path,
                    )
            else:
                logger.info(
                    "Merged .mtz for epoch %d already exists — skipping",
                    epoch,
                )

        if args.refine_atoms:
            _refine_atoms(args, config, ckpt, data_loader, ckpt_dir / args.refine_atoms)

    logger.info("Prediction complete!")

    try:
        import polars as pl
    except ImportError:
        logger.warning(
            "polars not installed — skipping test_preds_all.parquet"
            " aggregation."
        )
    else:
        parquet_glob = str(pred_dir / "*" / "*.parquet")
        from glob import glob as _glob

        if not _glob(parquet_glob):
            logger.info(
                "No parquet files under %s — skipping test-set aggregation"
                " (use --save-preds-as parquet if you want it).",
                pred_dir,
            )
        else:
            lf = pl.scan_parquet(parquet_glob, include_file_paths="src")
            schema = lf.collect_schema()
            if "is_test" not in schema:
                logger.info(
                    "is_test not in predictions — skipping test-set aggregation"
                )
            else:
                out_path = pred_dir / "test_preds_all.parquet"
                logger.info("Aggregating test predictions → %s", out_path)
                (
                    lf.filter(pl.col("is_test") == 1.0)
                    .with_columns(
                        pl.col("src")
                        .str.extract(r"epoch_(\d+)", 1)
                        .cast(pl.Int32)
                        .alias("epoch")
                    )
                    .drop("src")
                    .sink_parquet(out_path)
                )
                logger.info("Wrote %s", out_path)


if __name__ == "__main__":
    main()
