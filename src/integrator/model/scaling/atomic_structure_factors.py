"""An atomic model as a module: |F_calc|^2 and normalized |E_c|^2 per Miller index.

Atoms carry isotropic Gaussian position posteriors, q(x_j) = N(mu_j, sigma_j^2 I),
whose Fourier average is the Debye-Waller factor with B_j = 8 pi^2 sigma_j^2, so
F_calc is deterministic in (mu, sigma). An optional flat bulk-solvent term
(Jiang & Brunger 1994) is added with refinable k_sol, B_sol.

The structure factors come from SFcalculator (SFC_Torch). Its reflection list
is generated with `anomalous` honoured (see `sfc_refinement`), and every tensor
it holds follows the module across devices.

`lookup(H, K, L)` maps observed Miller indices to rows of the reflection list
through a dense table over all symmetry equivalents, folding Friedel mates
together unless `anomalous`.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

# importing the variational module applies the gemmi 0.7 compatibility patch
from integrator.model.scaling import (
    variational_refinement_integrator,  # noqa: F401
)
from integrator.model.scaling.sfc_refinement import _anomalous_sfcalculator_cls

EIGHT_PI_SQ = 8.0 * math.pi**2


def _softplus_inverse(x: Tensor) -> Tensor:
    return x + torch.log(-torch.expm1(-x))


class AtomicStructureFactors(nn.Module):
    """|F_calc(atoms)|^2 over the reciprocal ASU, with a Miller-index lookup."""

    def __init__(
        self,
        pdb_path: str,
        dmin: float,
        wavelength: float = 1.0,
        anomalous: bool = False,
        bulk_solvent: bool = True,
        k_sol_init: float = 0.35,
        B_sol_init: float = 46.0,
        atom_sigma_prior: float | None = None,
        n_shells: int = 20,
        anisou: str = "keep",
        solvent_units: str = "grid",
        solvent_dmin_nonzero: float = 3.0,
        solvent_falloff: str = "debye_waller",
        solvent_d_half_init: float = 3.59,
        solvent_n_init: float = 5.0,
    ):
        super().__init__()
        cls = _anomalous_sfcalculator_cls()
        self.sfcalc = cls(
            pdbmodel=pdb_path,
            dmin=dmin,
            anomalous=anomalous,
            wavelength=wavelength,
            device=torch.device("cpu"),
        )
        self.sfcalc.inspect_data()
        self.anomalous = anomalous

        # SFcalculator uses an atom's isotropic B only where its ANISOU matrix
        # is all zeros. A PDB with ANISOU records (shaken_7lvc_noh.pdb has one
        # for every atom) therefore fixes the Debye-Waller factor at the file's
        # anisotropic values and leaves the refined B posterior with no effect
        # on F_calc. `drop` zeros the matrices so the isotropic B is used, as
        # the Gaussian position posterior assumes; `keep` is SFcalculator's
        # behaviour and the default, so a run trained with it rebuilds the same.
        aniso = self.sfcalc.atom_aniso_uw
        has_aniso = ~torch.all(torch.all(aniso == 0.0, dim=-1), dim=-1)
        self.n_anisou = int(has_aniso.sum())
        if anisou == "drop":
            self.sfcalc.atom_aniso_uw = torch.zeros_like(aniso)
        elif anisou != "keep":
            raise ValueError(f"anisou must be 'keep' or 'drop', got {anisou!r}")
        self.anisou = anisou

        pos = self.sfcalc.atom_pos_orth.detach().clone()
        b = self.sfcalc.atom_b_iso.detach().clone().clamp(min=0.5)
        sigma = (b / EIGHT_PI_SQ).sqrt()
        self.atom_pos_mu = nn.Parameter(pos)
        self.atom_raw_sigma = nn.Parameter(_softplus_inverse(sigma))
        self.register_buffer("atom_pos_prior", pos.clone())
        prior = (
            torch.full_like(sigma, atom_sigma_prior)
            if atom_sigma_prior is not None
            else sigma.clone()
        )
        self.register_buffer("atom_sigma_prior", prior)

        self.bulk_solvent = bulk_solvent
        if bulk_solvent:
            self.sfcalc.calc_fprotein()
            self.sfcalc.calc_fsolvent(dmin_nonzero=float(solvent_dmin_nonzero))
            f_mask = self.sfcalc.Fmask_asu.detach().clone()
            # SFcalculator's mask transform is an unnormalised sum over FFT grid points
            # and the grid follows dmin (|F_mask| is 6.4x larger at 1.63 A than at 3 A on
            # 7LVC), so `grid` leaves k_sol without a fixed unit. `e_per_A3` multiplies by
            # V_cell / N_grid, the voxel volume, so k_sol is a solvent density in e/A^3
            # (mmtbx's convention, about 0.33-0.40) whatever dmin is.
            if solvent_units == "e_per_A3":
                n_grid = float(np.prod(self.sfcalc.gridsize))
                f_mask = f_mask * (float(self.sfcalc.unit_cell.volume) / n_grid)
            elif solvent_units != "grid":
                raise ValueError(f"solvent_units must be 'grid' or 'e_per_A3', got {solvent_units!r}")
            self.register_buffer("F_mask", f_mask)
            self.raw_k_sol = nn.Parameter(_softplus_inverse(torch.tensor(k_sol_init)))
            self.raw_B_sol = nn.Parameter(_softplus_inverse(torch.tensor(B_sol_init)))
            # `debye_waller`: k_sol exp(-B_sol s^2). `sigmoid`: TorchRef's (0.6.4)
            # k_sol exp(-ln2 (s^2 / s_half^2)^n), s^2 = 1/(4 d^2); n = 1 is a Debye-Waller
            # factor with B = ln2 / s_half^2, larger n a sharper cut at d_half.
            if solvent_falloff not in ("debye_waller", "sigmoid"):
                raise ValueError(f"solvent_falloff must be 'debye_waller' or 'sigmoid', got {solvent_falloff!r}")
            self.solvent_falloff = solvent_falloff
            if solvent_falloff == "sigmoid":
                ss_half = 1.0 / (4.0 * solvent_d_half_init**2)
                self.log_ss_half = nn.Parameter(torch.tensor(float(np.log(ss_half))))
                self.log_n_exp = nn.Parameter(torch.tensor(float(np.log(solvent_n_init))))

        hasu = np.asarray(self.sfcalc.Hasu_array, dtype=np.int64)
        d = torch.as_tensor(self.sfcalc.dHasu, dtype=torch.float32)
        self.register_buffer("d_hasu", d)
        self.register_buffer("s_sq", 1.0 / (4.0 * d.pow(2)))
        # equal-count resolution shells over the reflection list, for <|F|^2>
        order = torch.argsort(d, descending=True)
        shell = torch.empty_like(order)
        shell[order] = torch.arange(len(d)) * n_shells // len(d)
        self.register_buffer("shell", shell)
        self.n_shells = n_shells
        self._build_lookup(hasu)

    # ------------------------------------------------------------------

    def _build_lookup(self, hasu: np.ndarray) -> None:
        ops = list(self.sfcalc.space_group.operations())
        rows, idx = [], []
        for i, hkl in enumerate(hasu.tolist()):
            for op in ops:
                r = op.apply_to_hkl(hkl)
                rows.append(r)
                idx.append(i)
                if not self.anomalous:
                    rows.append([-r[0], -r[1], -r[2]])
                    idx.append(i)
        rows = np.asarray(rows, dtype=np.int64)
        lim = np.abs(rows).max(axis=0)
        table = np.full(tuple(2 * lim + 1), -1, dtype=np.int64)
        table[rows[:, 0] + lim[0], rows[:, 1] + lim[1], rows[:, 2] + lim[2]] = idx
        self.register_buffer("hkl_table", torch.from_numpy(table))
        self.register_buffer("hkl_lim", torch.from_numpy(lim))

    def lookup(self, H: Tensor, K: Tensor, L: Tensor) -> Tensor:
        """Row of the reflection list for each Miller index; -1 if absent."""
        hkl = torch.stack([H, K, L], dim=-1).long().to(self.hkl_table.device)
        lim = self.hkl_lim
        inside = (hkl.abs() <= lim).all(dim=-1)
        safe = torch.where(inside[:, None], hkl + lim, torch.zeros_like(hkl))
        out = self.hkl_table[safe[:, 0], safe[:, 1], safe[:, 2]]
        return torch.where(inside, out, torch.full_like(out, -1))

    # ------------------------------------------------------------------

    @property
    def atom_sigma(self) -> Tensor:
        return F.softplus(self.atom_raw_sigma) + 1e-6

    @property
    def atom_b_iso(self) -> Tensor:
        return EIGHT_PI_SQ * self.atom_sigma.pow(2)

    def f_sq(self) -> Tensor:
        """|F_calc|^2 over the reflection list."""
        return self.f_sq_of(self.atom_pos_mu, self.atom_b_iso)

    def f_sq_of(self, pos: Tensor, b_iso: Tensor, occ: Tensor | None = None) -> Tensor:
        """|F_calc|^2 from explicit positions, isotropic B and (optionally) occupancies.

        For a parameterisation other than this module's own (riding hydrogens and
        occupancy groups in `atom_refinement.RefinableModel`); the solvent term is this
        module's. `occ=None` keeps the occupancies read from the PDB.
        """
        self.sfcalc.atom_pos_orth = pos
        self.sfcalc.atom_b_iso = b_iso
        if occ is not None:
            occ0 = self.sfcalc.atom_occ
            self.sfcalc.atom_occ = occ
        fc = self.sfcalc.calc_fprotein(Return=True)
        # leave SFcalculator holding leaves, not this step's graph
        self.sfcalc.atom_pos_orth = pos.detach()
        self.sfcalc.atom_b_iso = b_iso.detach()
        if occ is not None:
            self.sfcalc.atom_occ = occ0
        if self.bulk_solvent:
            fc = fc + self.solvent_scale() * self.F_mask
        return (fc * fc.conj()).real

    def solvent_scale(self) -> Tensor:
        """The real factor multiplying F_mask per reflection: k_sol times the falloff."""
        k_sol = F.softplus(self.raw_k_sol)
        if getattr(self, "solvent_falloff", "debye_waller") == "sigmoid":
            ratio = (self.s_sq / self.log_ss_half.exp()).clamp_min(1e-12)
            return k_sol * torch.exp((-math.log(2.0) * ratio.pow(self.log_n_exp.exp())).clamp_min(-30.0))
        return k_sol * torch.exp(-F.softplus(self.raw_B_sol) * self.s_sq)

    def e_sq(self, f_sq: Tensor | None = None) -> Tensor:
        """|E_c|^2: |F_calc|^2 over its shell mean (detached), mean 1 per shell."""
        f_sq = self.f_sq() if f_sq is None else f_sq
        sums = torch.zeros(self.n_shells, device=f_sq.device).index_add_(
            0, self.shell, f_sq.detach()
        )
        counts = torch.bincount(self.shell, minlength=self.n_shells).clamp_min(1)
        mean = (sums / counts).clamp_min(1e-12)
        return f_sq / mean[self.shell]

    def kl(self) -> Tensor:
        """KL(q(x) || p(x)) summed over atoms, isotropic Gaussians in 3D."""
        s = self.atom_sigma
        s0 = self.atom_sigma_prior
        dmu2 = (self.atom_pos_mu - self.atom_pos_prior).pow(2).sum(dim=1)
        per_atom = 3.0 * torch.log(s0 / s) + (3.0 * s.pow(2) + dmu2) / (2.0 * s0.pow(2)) - 1.5
        return per_atom.sum()

    def position_rmsd(self) -> Tensor:
        return (self.atom_pos_mu - self.atom_pos_prior).pow(2).sum(dim=1).mean().sqrt()

    # ------------------------------------------------------------------

    def _apply(self, fn, *args, **kwargs):
        """Move SFcalculator's own tensors with the module."""
        out = super()._apply(fn, *args, **kwargs)
        moved = False
        for name, value in vars(self.sfcalc).items():
            if isinstance(value, torch.Tensor):
                setattr(self.sfcalc, name, fn(value))
                moved = True
        if moved:
            self.sfcalc.device = self.atom_pos_mu.device
        return out
