"""`sfc_refinement`: `variational_refinement` with both Friedel mates in F_calc.

The rate is the one `VariationalRefinementIntegrator` defines,

    rate = s(frame, r)/lp * |F_calc(atoms)|^2 * profile + background,

with F_calc from SFcalculator over atoms with Gaussian position posteriors.
Three things differ, none of them in the model:

1. SFcalculator 0.3.2 builds its reflection list without passing
   `anomalous` (`Fmodel.init_withoutmtz`), so `Hasu_array` holds one member
   of each Friedel pair even with `anomalous=True`. The May runs relied on a
   hand edit of the installed package. Here the list is generated with
   `anomalous=self.anomalous` by a subclass, so the installed package is used
   unmodified.
2. Every `asu_id` must map to an SFcalculator index. The parent maps a miss
   to index 0 and logs a warning, which gives every minus mate the F of
   reflection 0 when the package is unpatched; here a miss raises, and so
   does an `asu_id` beyond `dmin`.
3. The config's `optimizer:` block reaches the model (lr, weight decay).
4. Nothing is built that training does not reach: the default `qi`
   surrogate is dropped and the loss's unused Wilson G and B are frozen.
"""

from __future__ import annotations

import contextlib
import logging

import numpy as np
import torch
import torch.nn as nn

from integrator import configs
from integrator.model.scaling.variational_refinement_integrator import (
    VariationalRefinementIntegrator,
)

logger = logging.getLogger(__name__)


def _anomalous_sfcalculator_cls():
    """SFcalculator whose reflection list honours `anomalous`."""
    from SFC_Torch import SFcalculator
    from SFC_Torch.symmetry import generate_reciprocal_asu

    class AnomalousSFcalculator(SFcalculator):
        def init_withoutmtz(self, dmin, n_bins):
            if not dmin:
                raise ValueError("dmin must be given when no mtz is.")
            self.dmin = dmin
            self.Hasu_array = generate_reciprocal_asu(
                self.unit_cell,
                self.space_group,
                self.dmin,
                anomalous=self.anomalous,
            )
            self.dHasu = self.unit_cell.calculate_d_array(
                self.Hasu_array
            ).astype("float32")
            self.dr2asu_array = self.unit_cell.calculate_1_d2_array(
                self.Hasu_array
            )
            self.HKL_array = None
            self.assign_resolution_bins(n_bins)

    return AnomalousSFcalculator


@contextlib.contextmanager
def _sfcalculator_as(cls):
    """Make `from SFC_Torch import SFcalculator` return `cls` in this block.

    The parent imports the name inside its `__init__`; swapping the module
    attribute for the duration of that call is the one way to change which
    class it builds without editing the parent.
    """
    import SFC_Torch

    original = SFC_Torch.SFcalculator
    SFC_Torch.SFcalculator = cls
    try:
        yield
    finally:
        SFC_Torch.SFcalculator = original


class SFCRefinementIntegrator(VariationalRefinementIntegrator):
    """`variational_refinement` with an anomalous reflection list and strict mapping."""

    def __init__(
        self,
        cfg: configs.IntegratorCfg,
        loss: nn.Module,
        encoders: dict[str, nn.Module],
        surrogates: dict[str, nn.Module],
        optimizer: configs.OptimizerConfig | None = None,
    ):
        with _sfcalculator_as(_anomalous_sfcalculator_cls()):
            super().__init__(cfg, loss, encoders, surrogates)
        if optimizer is not None:
            self._apply_optimizer_cfg(optimizer)
            if cfg.atom_lr is None:
                self.atom_lr = self.lr
        self._check_hkl_map(cfg)
        # the intensity is |F_calc|^2: the resolver's default qi surrogate is
        # never called, and RefinementLoss has no intensity KL, so the Wilson
        # G and B it inherits receive no gradient either
        if "qi" in self.surrogates:
            del self.surrogates["qi"]
        for name in ("raw_G", "raw_B"):
            param = getattr(self.loss, name, None)
            if isinstance(param, nn.Parameter):
                param.requires_grad_(False)

    def _apply_optimizer_cfg(self, opt) -> None:
        """The optimizer fields BaseIntegrator.__init__ sets from its config."""
        self.optimizer_cfg = opt
        self.lr = opt.lr
        self.weight_decay = opt.weight_decay
        self.decoder_weight_decay = opt.decoder_weight_decay
        self.lr_schedule = opt.lr_schedule
        self.warmup_epochs = opt.warmup_epochs
        self.warmup_steps = opt.warmup_steps
        self.lr_min = opt.lr_min
        self.loss_lr = getattr(opt, "loss_lr", None)

    def _check_hkl_map(self, cfg: configs.IntegratorCfg) -> None:
        """Raise unless every `asu_id` has an SFcalculator reflection.

        The parent's map sends a miss to index 0, which gives the miss the F
        of an unrelated reflection. Rebuild the hit mask by the same
        rotation-only lookup; a miss inside `dmin` is a sign-convention
        defect, one outside it means `dmin` is above the data's limit.
        """
        id_to_hkl = torch.load(
            cfg.asu_id_to_hkl_path, weights_only=False, map_location="cpu"
        )
        hkl = np.asarray(id_to_hkl, dtype=int)
        ops = list(self.sfcalc.space_group.operations())
        known: set[tuple[int, int, int]] = set()
        for row in np.asarray(self.sfcalc.Hasu_array, dtype=int).tolist():
            for op in ops:
                known.add(tuple(op.apply_to_hkl(row)))
        hit = np.array([tuple(r) in known for r in hkl.tolist()])

        cell = self.sfcalc.unit_cell
        d = np.array([cell.calculate_d(r) for r in hkl.tolist()])
        inside = d >= cfg.dmin
        if (inside & ~hit).any():
            first = hkl[inside & ~hit][:5].tolist()
            raise ValueError(
                f"{int((inside & ~hit).sum())} of {int(inside.sum())} asu_ids "
                f"within dmin={cfg.dmin} have no SFcalculator reflection "
                f"(first: {first}); with anomalous={cfg.anomalous} the list "
                "should hold both Friedel mates."
            )
        if (~inside).any():
            raise ValueError(
                f"{int((~inside).sum())} asu_ids lie beyond dmin={cfg.dmin} "
                f"(smallest d {d.min():.4f}); set dmin <= {np.floor(d.min() * 1000) / 1000}."
            )
        logger.info(
            "sfc_refinement: all %d asu_ids mapped, %d SFcalculator reflections",
            len(hit), len(self.sfcalc.Hasu_array),
        )
