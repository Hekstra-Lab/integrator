"""`svae_refinement`: `svae_bg` with the Wilson intensity prior replaced by sigma_A.

The svae keeps one intensity latent per observation, I, with a conjugate
Gamma posterior fed by the gate. Its prior is Wilson's,

    I ~ Gamma(1, 1/m_W),        m_W = G(lambda) exp(-2 B s^2),

which knows only the resolution. Here the prior is the distribution of the
observed intensity given an atomic model, in normalized units
J = I / m_W = |E_obs|^2:

    E[J]   = sigma_A^2 |E_c|^2 + (1 - sigma_A^2)
    Var[J] = (1 - sigma_A^2)^2 + 2 sigma_A^2 |E_c|^2 (1 - sigma_A^2)

the moments of the Rice (acentric) distribution that maximum-likelihood
refinement uses, moment-matched to a Gamma. |E_c|^2 is |F_calc(atoms)|^2 over
its resolution-shell mean, from `AtomicStructureFactors`. sigma_A(s^2) is a
Chebyshev series under a sigmoid.

At sigma_A = 0 the prior is exactly Wilson's acentric Gamma(1, 1/m_W), so
model error has a parameter instead of having to be absorbed by the profile or
the background. Reflections in the R-free set are held at sigma_A = 0: their
pixels still produce an intensity posterior, but it never depends on the atoms,
so R-free between those posteriors and F_calc is a held-out statistic.

The atoms receive gradient only through KL(q(I) || p(I | atoms)), which this
class adds in `_step`; the loss's own Wilson KL must be off
(`loss.args.intensity_kl_weight: 0`). The KL of the atom posteriors is added
with `kl_atom_weight`, which is 1/N_train for the ELBO of the per-observation
mean the loss returns.

Anomalous scattering is ignored: Friedel mates share one F_calc.
"""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
import torch
import torch.nn as nn
from torch import Tensor
from torch.distributions import Gamma, kl_divergence

from integrator.model.integrators.svae_gate_integrators import (
    SVAEBackgroundIntegrator,
)
from integrator.model.scaling.atomic_structure_factors import (
    AtomicStructureFactors,
)


def _chebyshev(x: Tensor, degree: int) -> Tensor:
    """T_0..T_degree at x in [-1, 1], stacked on the last axis."""
    t = [torch.ones_like(x), x]
    for _ in range(2, degree + 1):
        t.append(2.0 * x * t[-1] - t[-2])
    return torch.stack(t[: degree + 1], dim=-1)


class SVAERefinementIntegrator(SVAEBackgroundIntegrator):
    """svae_bg whose intensity prior is sigma_A given an atomic model."""

    def __init__(self, cfg, loss, encoders, surrogates, optimizer=None):
        super().__init__(cfg, loss, encoders, surrogates, optimizer)
        if cfg.pdb_path is None:
            raise ValueError("svae_refinement requires pdb_path.")
        if cfg.anomalous:
            raise ValueError(
                "svae_refinement ignores anomalous scattering; set "
                "integrator.args.anomalous: false."
            )
        ikl = torch.as_tensor(getattr(loss, "intensity_kl_weight", 1.0))
        if bool((ikl != 0).any()):
            raise ValueError(
                "svae_refinement adds its own intensity KL against the sigma_A "
                "prior; set loss.args.intensity_kl_weight: 0 so the Wilson KL "
                "is not counted as well."
            )

        # the background posterior is conjugate, and so is q(I) unless
        # `intensity_posterior: amortized`: the resolver's default surrogates
        # for them are never called (as in svae_bg, where they hold 260 dead
        # parameters), so they are not built into this class
        for name in ("qbg",) + (("qi",) if cfg.intensity_posterior == "conjugate" else ()):
            if name in self.surrogates:
                del self.surrogates[name]

        self.atoms = AtomicStructureFactors(
            pdb_path=cfg.pdb_path,
            dmin=cfg.dmin,
            wavelength=cfg.wavelength,
            anomalous=False,
            bulk_solvent=cfg.bulk_solvent,
            k_sol_init=cfg.k_sol_init,
            B_sol_init=cfg.B_sol_init,
            atom_sigma_prior=cfg.atom_sigma_prior,
            anisou=cfg.atom_anisou,
        )
        if self.atoms.n_anisou and cfg.atom_anisou == "keep":
            import logging

            logging.getLogger(__name__).warning(
                "%d of %d atoms in %s carry ANISOU records, so SFcalculator "
                "uses their fixed anisotropic B and the refined B posterior has "
                "no effect on them; set atom_anisou: drop to refine B.",
                self.atoms.n_anisou, self.atoms.atom_pos_mu.shape[0], cfg.pdb_path,
            )
        self.kl_atom_weight = cfg.kl_atom_weight
        self.atom_lr = cfg.atom_lr if cfg.atom_lr is not None else self.lr

        self.sigma_a_degree = cfg.sigma_a_degree
        coef = torch.zeros(cfg.sigma_a_degree + 1)
        p = float(cfg.sigma_a_init)
        coef[0] = math.log(p / (1.0 - p))
        self.sigma_a_coef = nn.Parameter(coef)
        self.s_sq_max = 1.0 / (4.0 * cfg.dmin**2)

        free = torch.zeros(len(self.atoms.d_hasu), dtype=torch.bool)
        if cfg.rfree_mtz_path is not None:
            free = self._free_rows(cfg.rfree_mtz_path, cfg.rfree_flag_value)
        self.register_buffer("free_row", free)

    # ------------------------------------------------------------------

    def _free_rows(self, path: str, value: int) -> Tensor:
        import reciprocalspaceship as rs

        ds = rs.read_mtz(str(path)).reset_index()
        if "R-free-flags" not in ds.columns:
            raise KeyError(f"{path} has no R-free-flags column")
        hkl = torch.as_tensor(ds[["H", "K", "L"]].to_numpy(dtype=np.int64))
        rows = self.atoms.lookup(hkl[:, 0], hkl[:, 1], hkl[:, 2])
        flag = torch.as_tensor(ds["R-free-flags"].to_numpy(dtype=np.int64)) == value
        free = torch.zeros(len(self.atoms.d_hasu), dtype=torch.bool)
        ok = rows >= 0
        free[rows[ok & flag]] = True
        return free

    def sigma_a(self, s_sq: Tensor) -> Tensor:
        x = (2.0 * s_sq / self.s_sq_max - 1.0).clamp(-1.0, 1.0)
        return torch.sigmoid(_chebyshev(x, self.sigma_a_degree) @ self.sigma_a_coef)

    def _rows(self, metadata: dict, device) -> Tensor:
        rows = self.atoms.lookup(
            metadata["H"].to(device), metadata["K"].to(device), metadata["L"].to(device)
        )
        if bool((rows < 0).any()):
            bad = int((rows < 0).sum())
            d = metadata["d"].to(device)[rows < 0].min()
            raise ValueError(
                f"{bad} observations have no reflection in the atomic model's "
                f"list (smallest d {float(d):.4f}); set dmin below it."
            )
        return rows

    def _intensity_prior(self, metadata, device):
        """(concentration, rate) of p(I | atoms): sigma_A on top of Wilson's scale."""
        conc_w, rate_w = self.loss.intensity_prior_params(metadata, device)
        m_w = conc_w / rate_w

        rows = self._rows(metadata, device)
        e_sq = self.__dict__.get("_e_sq")
        if e_sq is None:
            e_sq = self.atoms.e_sq()
        e2 = e_sq[rows]
        s_sq = self.atoms.s_sq[rows]
        sa2 = self.sigma_a(s_sq).pow(2)
        sa2 = torch.where(self.free_row[rows], torch.zeros_like(sa2), sa2)

        mean_j = sa2 * e2 + (1.0 - sa2)
        var_j = (1.0 - sa2).pow(2) + 2.0 * sa2 * e2 * (1.0 - sa2)
        k = (mean_j.pow(2) / var_j.clamp_min(1e-8)).clamp(1e-3, 1e4)
        rate = k / (m_w * mean_j).clamp_min(1e-12)
        self.__dict__["_prior"] = (k, rate)
        return k, rate

    def _forward_impl(self, counts, shoebox, mask, metadata):
        self.__dict__["_e_sq"] = self.atoms.e_sq()
        self.__dict__["_prior"] = None
        try:
            out = super()._forward_impl(counts, shoebox, mask, metadata)
            # the conjugate q(I) builds the prior on the way; an amortized
            # q(I) does not, and the KL and the export still need it
            if self.__dict__["_prior"] is None:
                self._intensity_prior(metadata, counts.device)
        finally:
            self.__dict__["_e_sq"] = None
        self.__dict__["_qi"] = out["qi"]
        out["forward_out"]["is_free"] = self.free_row[
            self._rows(metadata, counts.device)
        ].float()
        return out

    def _add_deconvolved(self, forward_out: dict, metadata: dict) -> None:
        """`i_deconv`, `var_deconv`: q(I) with the sigma_A prior divided back out.

        The base class divides by the loss's Wilson prior, which is not the
        prior this class imposes; dividing by it would leave the sigma_A prior,
        and with it F_calc, inside the exported intensity. Here the divisor is
        the prior `_intensity_prior` built for this batch, so

            Gamma(alpha, beta) / Gamma(k, rate) -> Gamma(alpha - k + 1, beta - rate)

        For the conjugate q(I), alpha = k + sum(c g) and beta = rate + sum(p),
        so the result is Gamma(1 + sum(c g), sum(p)) and does not depend on the
        atoms or on sigma_A at all. That is what careless and phenix must
        receive: the working-set intensities otherwise carry F_calc and bias
        R-work low. Rows where beta <= rate keep the posterior and are flagged
        in `deconv_floored`, as in the base class.
        """
        from integrator.model.integrators.base_integrator import _DECONVOLVED_KEYS

        if not (set(_DECONVOLVED_KEYS) & set(self.predict_keys)):
            return
        qi = forward_out.get("qi")
        prior = self.__dict__.get("_prior")
        if qi is None or not hasattr(qi, "concentration") or prior is None:
            raise RuntimeError(
                "svae_refinement's deconvolved export needs the Gamma q(I) and "
                "the sigma_A prior of the same forward pass"
            )
        alpha = qi.concentration.reshape(-1)
        beta = qi.rate.reshape(-1)
        k, lam = (t.reshape(-1).to(alpha) for t in prior)
        rate = beta - lam
        floored = rate <= 0
        conc_like = torch.where(floored, alpha, torch.clamp(alpha - k + 1.0, min=1e-3))
        rate_like = torch.where(floored, beta, rate)
        forward_out["i_deconv"] = conc_like / rate_like
        forward_out["var_deconv"] = conc_like / rate_like.pow(2)
        forward_out["deconv_floored"] = floored.to(alpha.dtype)

    def _step(self, batch, step: Literal["train", "val"]):
        out = super()._step(batch, step)
        qi = self.__dict__.pop("_qi")
        k, rate = self.__dict__.pop("_prior")
        kl_i = kl_divergence(qi, Gamma(k, rate)).mean()
        kl_atoms = self.atoms.kl()
        loss = out["loss"] + kl_i + self.kl_atom_weight * kl_atoms
        log = dict(on_step=False, on_epoch=True)
        self.log(f"{step} kl_i_sigma_a", kl_i.detach(), **log)
        self.log(f"{step} kl_atoms", kl_atoms.detach(), **log)
        with torch.no_grad():
            s = torch.linspace(0.0, self.s_sq_max, 3, device=k.device)
            sa = self.sigma_a(s)
            self.log(f"{step} sigma_a_lowres", sa[0], **log)
            self.log(f"{step} sigma_a_highres", sa[-1], **log)
            self.log(f"{step} pos_rmsd", self.atoms.position_rmsd(), **log)
            self.log(f"{step} B_mean", self.atoms.atom_b_iso.mean(), **log)
        out["loss"] = loss
        out["loss_components"]["kl_i"] = kl_i.detach()
        out["loss_components"]["loss"] = loss.detach()
        return out

    def _build_optimizer(self) -> torch.optim.Optimizer:
        """The base groups, with the atoms at atom_lr and the physical scalars undecayed."""
        opt = super()._build_optimizer()
        atom = {id(p) for p in (self.atoms.atom_pos_mu, self.atoms.atom_raw_sigma)}
        physical = {id(self.sigma_a_coef)} | {
            id(p) for n, p in self.atoms.named_parameters() if "sol" in n
        }
        atom_params, physical_params = [], []
        for group in opt.param_groups:
            keep = []
            for p in group["params"]:
                if id(p) in atom:
                    atom_params.append(p)
                elif id(p) in physical:
                    physical_params.append(p)
                else:
                    keep.append(p)
            group["params"] = keep
        opt.param_groups = [g for g in opt.param_groups if g["params"]]
        opt.add_param_group(
            {"params": atom_params, "lr": self.atom_lr, "weight_decay": 0.0}
        )
        if physical_params:
            opt.add_param_group({"params": physical_params, "weight_decay": 0.0})
        return opt
