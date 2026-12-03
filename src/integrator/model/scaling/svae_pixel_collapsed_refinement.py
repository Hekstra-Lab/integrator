"""svae_pixel_refinement with the atom step collapsed onto per-reflection likelihoods (Fable design, rank 2).

The per-batch atom update of `svae_pixel_refinement` fails in co-training for three
optimisation reasons measured in December 2026: (D_s, Sigma_s) learn on the network's
cosine schedule and cannot move the 2.4-3.0 in log Sigma the atoms need once they start
late; (D_s, Sigma_s) are fitted to the gated-count posterior rather than to the marginal
the atoms use; and Adam on accumulated atom gradients, with a decaying rate and a
post-step mean-B projection, leaves B unrefined. This class removes all three by solving
the fast variables exactly at epoch ends, in the order two-time-scale theory asks for:

1. the network trains on its pixel ELBO with the Wilson prior (no feedback from the atoms:
   `atom_prior_to_network` must be false; feedback through a low-dimensional scale
   correction is a later class);
2. every `atom_refine_every` epochs from `atom_start_epoch`, and after the last epoch, the
   per-reflection likelihoods are collapsed over ALL observations (train and validation)
   by the merged rb statistics of `integrator.cli.utils.merged_rb` -- a joint (J, b) fit
   per observation, so the background is fitted rather than taken from the gate -- and
   Friedel mates are combined by inverse variance;
3. (D_s, Sigma_s) are fitted on the free reflections by the intensity marginal
   `atom_refinement.intensity_marginal_nll` with the atoms fixed;
4. the atoms (positions, B, occupancy groups, riding hydrogens, solvent) are refined by
   alternating-block L-BFGS on the same marginal over the working reflections plus the
   restraints (`atom_refinement.refine_atoms`).

With the network fixed (`atoms_only_from`) this is merge-then-refine on the intensity
target and must reproduce the offline control; that is its purpose.
"""

from __future__ import annotations

import csv
import logging
from pathlib import Path

import numpy as np
import torch

from integrator.model.scaling.atom_refinement import MergedAmplitudes, RefineConfig, refine_atoms
from integrator.model.scaling.svae_merging import SVAEMergingIntegrator
from integrator.model.scaling.svae_pixel_refinement import SVAEPixelRefinementIntegrator

logger = logging.getLogger(__name__)


class SVAEPixelCollapsedRefinementIntegrator(SVAEPixelRefinementIntegrator):
    """Network on its own ELBO; atoms by full-batch L-BFGS on collapsed per-reflection likelihoods."""

    def __init__(self, cfg, loss, encoders, surrogates):
        super().__init__(cfg, loss, encoders, surrogates)
        if self.atom_prior_to_network:
            raise ValueError("svae_pixel_collapsed_refinement: set atom_prior_to_network: false "
                             "(the network trains without the atoms' prior).")
        self.atom_refine_every = max(int(cfg.atom_refine_every), 1)
        self.refine_cfg = RefineConfig(macro_cycles=int(cfg.atom_refine_macro_cycles),
                                       w_geometry=float(cfg.atom_restraint_weight),
                                       w_adp=float(cfg.atom_restraint_weight), alternate=True)
        with torch.no_grad():
            self._fsq_epoch = self.model_atoms.f_sq().detach()

    # -- no per-batch atom work -------------------------------------------

    def _forward_impl(self, counts, shoebox, mask, metadata):
        self._batch_metadata = metadata
        self._fsq_cache = self._fsq_epoch.to(counts.device)
        try:
            return SVAEMergingIntegrator._forward_impl(self, counts, shoebox, mask, metadata)
        finally:
            self._batch_metadata = None

    def _pixel_marginal_nll(self, *args, **kwargs):
        return None

    def on_after_backward(self) -> None:
        for g in self._atom_groups.values():
            for p in g:
                p.grad = None
                p._acc = None
        self._acc_batches = 0

    # -- the collapsed atom step ------------------------------------------

    def collapsed_data(self, loader, data_dir) -> MergedAmplitudes:
        """Merged rb (I, SigI) over `loader` on the atoms' list, Friedel mates combined."""
        from integrator.cli.utils.merged_mtz_writer import _load_asu_hkl
        from integrator.cli.utils.merged_rb import collect_observations, merge

        device = self.alpha_buffer.device
        self.finalize_merge(loader)
        obs, x_model = collect_observations(self, loader, device)
        res = merge(obs, len(x_model), x_model, device=str(device))
        hkl = _load_asu_hkl(Path(data_dir) / "asu_id_to_hkl.pt")
        seen = (res.n_obs > 0) & np.isfinite(res.I) & np.isfinite(res.sigI) & (res.sigI > 0)
        hkl, y, sig = hkl[seen], res.I[seen].astype(np.float64), res.sigI[seen].astype(np.float64)
        asf = self.model_atoms.asf
        h = torch.as_tensor(hkl, dtype=torch.long, device=asf.hkl_table.device)
        rows = asf.lookup(h[:, 0], h[:, 1], h[:, 2]).cpu().numpy()
        keep = rows >= 0
        rows, y, sig, hkl = rows[keep], y[keep], sig[keep], hkl[keep]
        # combine Friedel mates (and any duplicates) on the atoms' row by inverse variance
        w = 1.0 / sig**2
        n = int(rows.max()) + 1
        wsum = np.bincount(rows, weights=w, minlength=n)
        ysum = np.bincount(rows, weights=w * y, minlength=n)
        uniq = np.nonzero(wsum > 0)[0]
        y_c, sig_c = ysum[uniq] / wsum[uniq], 1.0 / np.sqrt(wsum[uniq])
        hkl_c = np.asarray(asf.sfcalc.Hasu_array, dtype=np.int64)[uniq]
        free = self.row_free.cpu().numpy()[uniq]
        return MergedAmplitudes.from_arrays(asf.cpu(), hkl_c, y_c, sig_c, free, asf.sfcalc.space_group,
                                            target="intensity")

    def refine_atoms_now(self, loader, data_dir) -> list[dict]:
        was_training = self.training
        data = self.collapsed_data(loader, data_dir)
        device = self.alpha_buffer.device
        self.model_atoms.to(device)
        data.to(device)
        try:
            with torch.enable_grad():
                hist = refine_atoms(self.model_atoms, data, self.restraints.to(device), self.refine_cfg,
                                    log=lambda r: logger.info("atoms: %s", r))
        finally:
            self.train(was_training)
        with torch.no_grad():
            self._fsq_epoch = self.model_atoms.f_sq().detach()
        return hist

    def attach_data_module(self, dm) -> None:
        """The data module, for the epoch-end full-dataset pass (train.py calls this before fit)."""
        object.__setattr__(self, "_data_module", dm)

    def _dm(self):
        dm = getattr(self.trainer, "datamodule", None) or getattr(self, "_data_module", None)
        if dm is None:
            raise RuntimeError("the epoch-end atom step needs the data module: train.py attaches it "
                               "with attach_data_module(); no datamodule is registered on the trainer")
        return dm

    def on_train_epoch_end(self) -> None:
        SVAEMergingIntegrator.on_train_epoch_end(self)
        trainer = getattr(self, "_trainer", None)
        if trainer is None:
            return
        epoch = int(self.current_epoch)
        last = trainer.max_epochs is not None and epoch + 1 >= trainer.max_epochs
        due = epoch >= self.atom_start_epoch and (epoch - self.atom_start_epoch) % self.atom_refine_every == 0
        if not (due or last):
            return
        dm = self._dm()
        hist = self.refine_atoms_now(dm.predict_dataloader(grouped=True), dm.data_dir)
        m = self.model_atoms
        row = {"epoch": epoch, **{k: v for k, v in hist[-1].items() if k != "cycle"},
               "rmsd_from_start": float((m.x.detach() - self.x_start).pow(2).sum(1).mean().sqrt())}
        self.atom_history.append(row)
        for k, v in row.items():
            if k != "epoch" and isinstance(v, (int, float)):
                self.log(f"atoms/{k}", float(v), on_epoch=True)
        out = self._atoms_dir()
        if out is not None:
            out.mkdir(parents=True, exist_ok=True)
            self.write_model(out / f"epoch_{epoch:04d}.pdb")
            with open(out / "atom_trajectory.csv", "w", newline="") as fh:
                keys = sorted({k for r in self.atom_history for k in r}, key=lambda k: (k != "epoch", k))
                w = csv.DictWriter(fh, fieldnames=keys)
                w.writeheader()
                w.writerows(self.atom_history)
