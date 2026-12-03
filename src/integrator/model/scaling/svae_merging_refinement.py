"""svae_merging with an atomic model refined against its merged rb estimate (design D3).

The Fable audit of `svae_refinement` ranked this design first: the merging model
supplies the scale (G(lambda) x P, with the known Lorentz d^2 and no free function of
d, which would be degenerate with the atoms' B) and one latent per reflection; the
atoms are fitted to the merged rb estimate (y_h, sigma_h) through the sigma_A
likelihood, with (D, Sigma) on the free set and a monomer-library geometry prior,
by full-batch L-BFGS (`integrator.model.scaling.atom_refinement`).

Training of the merging model is unchanged: the latent keeps the Wilson prior, so
the atoms never enter the per-batch loss and this class trains bit-identically to
its parent. Every `atom_refine_every` epochs, and after the last epoch, it runs the
merge over the full dataset (`finalize_merge`, then the merged rb export of
`integrator.cli.utils.merged_rb`), French-Wilson amplitudes, and a refinement of the
atoms. The atoms are a submodule, so the checkpoint carries them; they are not in the
Adam optimiser.

Equivalent at convergence to "merge, then refine", which is its purpose: it is the
control any variant that feeds p(I_h | atoms) back into q(I_h) (D3' in the audit)
has to beat, and it isolates the atom block, whose offline result on the same MTZ is
`scripts/sim_truth/refine_offline_vs_truth.py --engines own`.
"""

from __future__ import annotations

import logging
import tempfile
from pathlib import Path

import numpy as np
import torch

from integrator.model.scaling.atom_refinement import (
    GeometryRestraints,
    MergedAmplitudes,
    RefineConfig,
    build_monomer_library,
    refine_atoms,
)
from integrator.model.scaling.atomic_structure_factors import AtomicStructureFactors
from integrator.model.scaling.svae_merging import SVAEMergingIntegrator

logger = logging.getLogger(__name__)


class SVAEMergingRefinementIntegrator(SVAEMergingIntegrator):
    """svae_merging plus atoms refined at epoch ends against the merged rb estimate."""

    def __init__(self, cfg, loss, encoders, surrogates):
        super().__init__(cfg, loss, encoders, surrogates)
        if cfg.pdb_path is None:
            raise ValueError("svae_merging_refinement requires pdb_path.")
        if cfg.chem_data is None:
            raise ValueError("svae_merging_refinement requires chem_data (a phenix chem_data directory).")
        self.atoms = AtomicStructureFactors(
            pdb_path=cfg.pdb_path, dmin=cfg.atom_dmin if cfg.atom_dmin is not None else cfg.dmin, wavelength=cfg.wavelength, anomalous=False,
            bulk_solvent=cfg.bulk_solvent, k_sol_init=cfg.k_sol_init, B_sol_init=cfg.B_sol_init,
            anisou=cfg.atom_anisou, solvent_units=cfg.solvent_units, solvent_falloff=cfg.solvent_falloff,
        )
        # the atoms are refined by L-BFGS at epoch ends, never by Adam
        for p in self.atoms.parameters():
            p.requires_grad_(False)
        import gemmi

        st = gemmi.read_structure(cfg.pdb_path)
        names = sorted({r.name for ch in st[0] for r in ch})
        self._monlib_dir = Path(tempfile.mkdtemp(prefix="monlib_"))
        build_monomer_library(cfg.chem_data, names, self._monlib_dir)
        self.restraints = GeometryRestraints(cfg.pdb_path, self._monlib_dir)
        self.rfree_mtz_path = cfg.rfree_mtz_path
        self.rfree_flag_value = cfg.rfree_flag_value
        self.atom_refine_every = int(cfg.atom_refine_every)
        self.refine_cfg = RefineConfig(macro_cycles=cfg.atom_refine_macro_cycles,
                                       w_geometry=cfg.atom_restraint_weight, w_adp=cfg.atom_restraint_weight)
        self.atom_history: list[dict] = []

    def _build_optimizer(self) -> torch.optim.Optimizer:
        opt = super()._build_optimizer()
        atom = {id(p) for p in self.atoms.parameters()}
        for g in opt.param_groups:
            g["params"] = [p for p in g["params"] if id(p) not in atom]
        return opt

    # ------------------------------------------------------------------

    def _free_hkl(self, hkl: np.ndarray) -> np.ndarray:
        import reciprocalspaceship as rs

        if self.rfree_mtz_path is None:
            raise ValueError("svae_merging_refinement requires rfree_mtz_path: (D, Sigma) are fitted on the free set.")
        f = rs.read_mtz(str(self.rfree_mtz_path))
        flags = {tuple(map(int, k)): int(v) for k, v in f["R-free-flags"].items()}
        return np.array([flags.get(tuple(map(int, h)), -1) == self.rfree_flag_value for h in hkl])

    def merged_amplitudes(self, loader, data_dir: str | Path) -> MergedAmplitudes:
        """The merged rb estimate over `loader` (grouped), as French-Wilson amplitudes on the atoms' list."""
        from integrator.cli.utils.merged_mtz_writer import _load_asu_hkl
        from integrator.cli.utils.merged_rb import collect_observations, french_wilson, merge

        device = self.alpha_buffer.device
        self.finalize_merge(loader)
        obs, x_model = collect_observations(self, loader, device)
        res = merge(obs, len(x_model), x_model, device=str(device))
        hkl = _load_asu_hkl(Path(data_dir) / "asu_id_to_hkl.pt")
        seen = res.n_obs > 0
        cell = self.atoms.sfcalc.unit_cell
        sg = self.atoms.sfcalc.space_group
        F, sigF = french_wilson(hkl[seen], res.I[seen], res.sigI[seen], cell, sg)
        hkl = hkl[seen]
        return MergedAmplitudes.from_arrays(self.atoms.cpu(), hkl, np.asarray(F, float), np.asarray(sigF, float),
                                            self._free_hkl(hkl), sg)

    def refine_atoms_now(self, loader, data_dir) -> list[dict]:
        was_training = self.training
        data = self.merged_amplitudes(loader, data_dir)
        device = self.alpha_buffer.device
        self.atoms.to(device)
        data.to(device)
        for p in self.atoms.parameters():
            p.requires_grad_(True)
        try:
            with torch.enable_grad():
                hist = refine_atoms(self.atoms, data, self.restraints.to(device), self.refine_cfg,
                                    log=lambda r: logger.info("atoms: %s", r))
        finally:
            for p in self.atoms.parameters():
                p.requires_grad_(False)
            self.train(was_training)
        epoch = int(getattr(self, "current_epoch", -1))
        for r in hist:
            r["epoch"] = epoch
        self.atom_history += hist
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
        super().on_train_epoch_end()
        trainer = getattr(self, "_trainer", None)
        if trainer is None:
            return
        epoch = self.current_epoch + 1
        last = trainer.max_epochs is not None and epoch >= trainer.max_epochs
        due = self.atom_refine_every > 0 and epoch % self.atom_refine_every == 0
        if not (due or last):
            return
        dm = self._dm()
        loader = dm.predict_dataloader(grouped=True)
        hist = self.refine_atoms_now(loader, dm.data_dir)
        for k in ("r_work", "r_free", "nll_free_per_refl", "mean_b"):
            self.log(f"atoms/{k}", float(hist[-1][k]), on_epoch=True)
