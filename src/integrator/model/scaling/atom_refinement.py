"""Restrained maximum-likelihood refinement of an atomic model against merged amplitudes.

The atom block of the merged-latent refinement design (D3 in the Fable audit of
`svae_refinement`, `docs/merging_svae.md`): the merging model supplies one merged
estimate per reflection, and the atoms are fitted to it in full batch with a
quasi-Newton optimiser and a geometry prior. It is written to be run on its own
against a merged MTZ (`scripts/sim_truth/refine_offline_vs_truth.py --engine own`),
where it can be compared with phenix and TorchRef on the same data, and to be called
from an integrator at the end of an epoch.

Model, per reflection h with |F_c,h| from `AtomicStructureFactors` (atoms + bulk solvent):

    F_o,h | F_c,h ~ Rice(D_s |F_c,h|, eps_h Sigma_s + 2 sigma_F,h^2)        acentric
    F_o,h | F_c,h ~ folded Normal(D_s |F_c,h|, eps_h Sigma_s + sigma_F,h^2)  centric

with (D_s, Sigma_s) one pair per resolution shell s. This is Read's (1986) sigma_A
likelihood with the measurement variance added to the model-error variance (MLF,
Pannu & Read 1996). D absorbs the overall scale and resolution falloff, so there is
no separate scale model; (D, Sigma) are fitted on the FREE reflections with the atoms
held fixed, as Read (1986) and phenix do, and the atoms see only the working set.

The geometry prior is the restraint energy of a CCP4 monomer library
(`GeometryRestraints`): bonds, angles, planes and chiral volumes as Gaussian terms
0.5 ((value - ideal) / esd)^2 on the coordinates, and bonded-pair B similarity. In
the Bayesian reading it is -log p(x) up to a constant, so at weight 1 the objective
is the negative log posterior of the atoms; linearised it is a sparse Gaussian
Markov random field on the coordinates.

The mean atomic B is not identified when D_s is free per shell (a uniform B shift is
absorbed by D); a weak tether of the mean B to its starting value fixes that gauge.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from integrator.model.scaling.atomic_structure_factors import AtomicStructureFactors

# ----------------------------------------------------------------------------
# geometry
# ----------------------------------------------------------------------------


def build_monomer_library(chem_data: str | Path, names: list[str], out_dir: str | Path) -> Path:
    """A gemmi-readable monomer directory for `names`, from a phenix `chem_data`.

    phenix keeps amino-acid and ligand definitions in `geostd/<l>/data_<NAME>.cif` and
    the link list and energy library in `mon_lib/`; gemmi expects
    `<dir>/<l>/<NAME>.cif` plus `list/` and `ener_lib.cif`. This links the files into
    that layout (symlinks, nothing copied or changed).
    """
    chem = Path(chem_data)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for src, dst in ((chem / "mon_lib" / "list", out / "list"),
                     (chem / "mon_lib" / "ener_lib.cif", out / "ener_lib.cif")):
        if not dst.exists():
            dst.symlink_to(src)
    for n in names:
        sub = out / n[0].lower()
        sub.mkdir(exist_ok=True)
        dst = sub / f"{n}.cif"
        if dst.exists():
            continue
        for src in (chem / "geostd" / n[0].lower() / f"data_{n}.cif", chem / "mon_lib" / n[0].lower() / f"{n}.cif"):
            if src.exists():
                dst.symlink_to(src)
                break
    return out


class GeometryRestraints(torch.nn.Module):
    """Monomer-library restraints on an atom array in file order (SFcalculator's order).

    Built with gemmi's `prepare_topology`. Atoms the library does not describe are
    dropped from the topology before it is built and stay unrestrained (on 7LVC: the
    C-terminal OXT, for which phenix's link list has no terminal modification).
    """

    def __init__(self, pdb_path: str | Path, monlib_dir: str | Path, drop_atoms: tuple[str, ...] = ("OXT",)):
        super().__init__()
        import gemmi

        st = gemmi.read_structure(str(pdb_path))
        st.setup_entities()
        # Each atom's index in file order (non-hydrogen) is carried through topology
        # building in the B field of this throwaway copy: prepare_topology renumbers the
        # serials, so they cannot carry it, and the Topo's atoms carry no residue.
        k = 0
        for ch in st[0]:
            for res in ch:
                for at in res:
                    if at.element.name in ("H", "D"):
                        continue
                    at.b_iso = float(k)
                    k += 1
        self.n_atoms = k
        for ch in st[0]:
            for res in ch:
                for i in reversed(range(len(res))):
                    if res[i].name in drop_atoms or res[i].element.name in ("H", "D"):
                        del res[i]
        names = sorted({r.name for ch in st[0] for r in ch})
        monlib = gemmi.read_monomer_lib(str(monlib_dir), names, ignore_missing=True)
        topo = gemmi.prepare_topology(st, monlib, h_change=gemmi.HydrogenChange.NoChange,
                                      warnings=None, ignore_unknown_links=True)

        def idx(atoms):
            return [int(round(a.b_iso)) for a in atoms]

        def reg(name, rows, dtype=torch.long):
            self.register_buffer(name, torch.tensor(rows, dtype=dtype) if rows else torch.zeros(0, dtype=dtype))

        reg("bond_idx", [idx(b.atoms) for b in topo.bonds])
        reg("bond_val", [[b.restr.value, b.restr.esd] for b in topo.bonds], torch.float32)
        reg("angle_idx", [idx(a.atoms) for a in topo.angles])
        reg("angle_val", [[a.restr.value, a.restr.esd] for a in topo.angles], torch.float32)
        signs = {gemmi.ChiralityType.Positive: 1.0, gemmi.ChiralityType.Negative: -1.0}
        chir = [c for c in topo.chirs if c.restr.sign in signs]
        reg("chir_idx", [idx(c.atoms) for c in chir])
        reg("chir_val", [[signs[c.restr.sign] * topo.ideal_chiral_abs_volume(c), 0.2] for c in chir], torch.float32)
        # planes have variable size: flatten with a plane id per member
        p_atoms, p_id, p_esd = [], [], []
        for j, p in enumerate(topo.planes):
            ii = idx(p.atoms)
            p_atoms += ii
            p_id += [j] * len(ii)
            p_esd.append(p.restr.esd)
        reg("plane_atom", p_atoms)
        reg("plane_id", p_id)
        reg("plane_esd", p_esd, torch.float32)
        self.n_planes = len(topo.planes)
        self.counts = {"bonds": len(topo.bonds), "angles": len(topo.angles), "planes": len(topo.planes),
                       "chirals": len(chir), "unrestrained_atoms": self.n_atoms - len(
                           {i for b in topo.bonds for i in idx(b.atoms)})}

    def energy(self, x: Tensor) -> dict[str, Tensor]:
        """0.5 sum z^2 per restraint class, z = (value - ideal) / esd."""
        out = {}
        a, b = x[self.bond_idx[:, 0]], x[self.bond_idx[:, 1]]
        d = (a - b).norm(dim=-1)
        out["bonds"] = 0.5 * (((d - self.bond_val[:, 0]) / self.bond_val[:, 1]) ** 2).sum()

        a, c, e = x[self.angle_idx[:, 0]], x[self.angle_idx[:, 1]], x[self.angle_idx[:, 2]]
        u, v = a - c, e - c
        cos = (u * v).sum(-1) / (u.norm(dim=-1) * v.norm(dim=-1)).clamp_min(1e-8)
        theta = torch.rad2deg(torch.acos(cos.clamp(-1 + 1e-7, 1 - 1e-7)))
        out["angles"] = 0.5 * (((theta - self.angle_val[:, 0]) / self.angle_val[:, 1]) ** 2).sum()

        if len(self.chir_idx):
            ctr, p1, p2, p3 = (x[self.chir_idx[:, k]] for k in range(4))
            vol = ((p1 - ctr) * torch.cross(p2 - ctr, p3 - ctr, dim=-1)).sum(-1)
            out["chirals"] = 0.5 * (((vol - self.chir_val[:, 0]) / self.chir_val[:, 1]) ** 2).sum()

        if self.n_planes:
            pts = x[self.plane_atom]
            n = torch.zeros(self.n_planes, device=x.device).index_add_(0, self.plane_id, torch.ones_like(self.plane_id, dtype=x.dtype))
            mean = torch.zeros(self.n_planes, 3, device=x.device, dtype=x.dtype).index_add_(0, self.plane_id, pts) / n[:, None]
            r = pts - mean[self.plane_id]
            scatter = torch.zeros(self.n_planes, 3, 3, device=x.device, dtype=x.dtype).index_add_(
                0, self.plane_id, r[:, :, None] * r[:, None, :])
            # sum of squared distances to the least-squares plane = smallest eigenvalue
            lam = torch.linalg.eigvalsh(scatter)[:, 0].clamp_min(0.0)
            out["planes"] = 0.5 * (lam / self.plane_esd**2).sum()
        return out

    def b_similarity(self, b_iso: Tensor, esd: float) -> Tensor:
        """0.5 sum over bonded pairs ((B_i - B_j) / esd)^2."""
        bi, bj = b_iso[self.bond_idx[:, 0]], b_iso[self.bond_idx[:, 1]]
        return 0.5 * (((bi - bj) / esd) ** 2).sum()

    def rmsz(self, x: Tensor) -> dict[str, float]:
        """Root-mean-square z per class, the number refinement programs report."""
        with torch.no_grad():
            e = self.energy(x)
        n = {"bonds": len(self.bond_idx), "angles": len(self.angle_idx), "chirals": len(self.chir_idx)}
        return {k: math.sqrt(2.0 * float(v) / n[k]) for k, v in e.items() if k in n and n[k]}


# ----------------------------------------------------------------------------
# likelihood
# ----------------------------------------------------------------------------


def _log_i0(x: Tensor) -> Tensor:
    """log I0(x) for x >= 0, stable: log(i0e(x)) + x."""
    return torch.log(torch.special.i0e(x).clamp_min(1e-300)) + x


def mlf_nll(f_obs: Tensor, sig_f: Tensor, f_calc: Tensor, d: Tensor, sigma: Tensor,
            eps: Tensor, centric: Tensor) -> Tensor:
    """-log p(F_o | |F_c|) per reflection under the sigma_A model with measurement error.

    `d`, `sigma` are per reflection (gathered from the shell values). Acentric: Rice
    with complex variance eps Sigma + 2 sigma_F^2; centric: folded Normal with
    variance eps Sigma + sigma_F^2.
    """
    a = d * f_calc
    v_ac = eps * sigma + 2.0 * sig_f**2
    nll_ac = (-torch.log(2.0 * f_obs.clamp_min(1e-6) / v_ac) + (f_obs**2 + a**2) / v_ac
              - _log_i0(2.0 * f_obs * a / v_ac))
    v_c = eps * sigma + sig_f**2
    x = f_obs * a / v_c
    log_cosh = x + torch.log1p(torch.exp(-2.0 * x)) - math.log(2.0)
    nll_c = -0.5 * torch.log(2.0 / (math.pi * v_c)) + (f_obs**2 + a**2) / (2.0 * v_c) - log_cosh
    return torch.where(centric, nll_c, nll_ac)


# ----------------------------------------------------------------------------
# refinement
# ----------------------------------------------------------------------------


@dataclass
class MergedAmplitudes:
    """Merged data on the atoms' reflection list: rows of `AtomicStructureFactors`."""

    rows: Tensor       # (n,) row in the atoms' list
    f_obs: Tensor      # (n,)
    sig_f: Tensor      # (n,)
    free: Tensor       # (n,) bool
    eps: Tensor        # (n,)
    centric: Tensor    # (n,) bool
    shell: Tensor      # (n,) long, equal-count shells in 1/d^2
    n_shells: int

    def to(self, device) -> "MergedAmplitudes":
        for k, v in vars(self).items():
            if torch.is_tensor(v):
                setattr(self, k, v.to(device))
        return self

    @classmethod
    def from_arrays(cls, atoms: AtomicStructureFactors, hkl: np.ndarray, f: np.ndarray, sig_f: np.ndarray,
                    free: np.ndarray, spacegroup, n_shells: int = 10) -> "MergedAmplitudes":
        import reciprocalspaceship as rs

        h = torch.as_tensor(hkl, dtype=torch.long)
        rows = atoms.lookup(h[:, 0], h[:, 1], h[:, 2]).cpu()
        ok = (rows >= 0).numpy() & np.isfinite(f) & np.isfinite(sig_f) & (sig_f > 0)
        hkl, f, sig_f, free, rows = hkl[ok], f[ok], sig_f[ok], free[ok], rows[torch.as_tensor(ok)]
        eps = rs.utils.compute_structurefactor_multiplicity(hkl, spacegroup).astype(np.float32)
        centric = rs.utils.is_centric(hkl, spacegroup)
        inv_d2 = (1.0 / atoms.d_hasu.cpu()[rows].double() ** 2).numpy()
        edges = np.quantile(inv_d2, np.linspace(0, 1, n_shells + 1))
        shell = np.clip(np.searchsorted(edges, inv_d2, side="right") - 1, 0, n_shells - 1)
        t = lambda v, dt=torch.float32: torch.as_tensor(np.asarray(v), dtype=dt)  # noqa: E731
        return cls(rows=rows, f_obs=t(f), sig_f=t(sig_f), free=t(free, torch.bool), eps=t(eps),
                   centric=t(centric, torch.bool), shell=t(shell, torch.long), n_shells=n_shells)


def fit_sigma_a(data: MergedAmplitudes, f_calc: Tensor, select: Tensor, iters: int = 200) -> tuple[Tensor, Tensor]:
    """(D_s, Sigma_s) per shell maximising the MLF likelihood of the selected rows, F_c fixed."""
    fc = f_calc.detach()
    s = data.shell
    # moment start: D from <F_o F_c>/<F_c^2>, Sigma from the residual power
    num = torch.zeros(data.n_shells, device=fc.device).index_add_(0, s[select], (data.f_obs * fc)[select])
    den = torch.zeros(data.n_shells, device=fc.device).index_add_(0, s[select], (fc**2)[select]).clamp_min(1e-12)
    d0 = (num / den).clamp_min(1e-6)
    res = torch.zeros(data.n_shells, device=fc.device).index_add_(0, s[select], ((data.f_obs - d0[s] * fc) ** 2 / data.eps)[select])
    cnt = torch.bincount(s[select], minlength=data.n_shells).clamp_min(1)
    log_d = torch.log(d0).clone().requires_grad_(True)
    log_s = torch.log((res / cnt).clamp_min(1e-6)).clone().requires_grad_(True)
    opt = torch.optim.LBFGS([log_d, log_s], max_iter=iters, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        nll = mlf_nll(data.f_obs, data.sig_f, fc, log_d.exp()[s], log_s.exp()[s], data.eps, data.centric)
        loss = nll[select].sum()
        loss.backward()
        return loss

    opt.step(closure)
    return log_d.detach().exp(), log_s.detach().exp()


@dataclass
class RefineConfig:
    macro_cycles: int = 5
    lbfgs_iter: int = 60
    w_geometry: float = 1.0
    w_adp: float = 1.0
    b_similarity_esd: float = 5.0
    b_mean_tether_esd: float = 1.0
    refine_b: bool = True


def refine_atoms(atoms: AtomicStructureFactors, data: MergedAmplitudes, restraints: GeometryRestraints | None,
                 cfg: RefineConfig, log=print) -> list[dict]:
    """Macro-cycles of: (D, Sigma) on the free set; L-BFGS on positions and B against the working set."""
    work = ~data.free
    b0_mean = float(atoms.atom_b_iso.mean())
    params = [atoms.atom_pos_mu] + ([atoms.atom_raw_sigma] if cfg.refine_b else [])
    history = []
    for cycle in range(cfg.macro_cycles):
        with torch.no_grad():
            fc = atoms.f_sq().clamp_min(0).sqrt()[data.rows]
        d_s, sig_s = fit_sigma_a(data, fc, data.free)
        opt = torch.optim.LBFGS(params, max_iter=cfg.lbfgs_iter, history_size=20, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            f = atoms.f_sq().clamp_min(1e-12).sqrt()[data.rows]
            nll = mlf_nll(data.f_obs, data.sig_f, f, d_s[data.shell], sig_s[data.shell], data.eps, data.centric)
            loss = nll[work].sum()
            if restraints is not None and cfg.w_geometry > 0:
                loss = loss + cfg.w_geometry * sum(restraints.energy(atoms.atom_pos_mu).values())
            if cfg.refine_b:
                b = atoms.atom_b_iso
                if restraints is not None and cfg.w_adp > 0:
                    loss = loss + cfg.w_adp * restraints.b_similarity(b, cfg.b_similarity_esd)
                loss = loss + 0.5 * ((b.mean() - b0_mean) / cfg.b_mean_tether_esd) ** 2
            loss.backward()
            return loss

        opt.step(closure)
        with torch.no_grad():
            f = atoms.f_sq().clamp_min(0).sqrt()[data.rows]
            d_s, sig_s = fit_sigma_a(data, f, data.free)
            # R after a least-squares scale per shell (fitted on the working set), the
            # resolution falloff being carried by D rather than by an overall B
            num = torch.zeros(data.n_shells, device=f.device).index_add_(0, data.shell[work], (data.f_obs * f)[work])
            den = torch.zeros(data.n_shells, device=f.device).index_add_(0, data.shell[work], (f * f)[work])
            k = (num / den.clamp_min(1e-12))[data.shell]
            r = lambda m: float((data.f_obs[m] - k[m] * f[m]).abs().sum() / data.f_obs[m].sum())  # noqa: E731
            nll = mlf_nll(data.f_obs, data.sig_f, f, d_s[data.shell], sig_s[data.shell], data.eps, data.centric)
        row = {"cycle": cycle + 1, "r_work": r(work), "r_free": r(data.free),
               "nll_free_per_refl": float(nll[data.free].mean()), "mean_b": float(atoms.atom_b_iso.mean())}
        if restraints is not None:
            row.update({f"rmsz_{k}": v for k, v in restraints.rmsz(atoms.atom_pos_mu.detach()).items()})
        history.append(row)
        log(row)
    return history


def write_pdb(template: str | Path, xyz, b_iso, out: str | Path) -> None:
    """`template` with its non-hydrogen atoms' positions and isotropic B replaced, in file order."""
    import gemmi

    st = gemmi.read_structure(str(template))
    k = 0
    for ch in st[0]:
        for res in ch:
            for at in res:
                if at.element.name in ("H", "D"):
                    continue
                at.pos = gemmi.Position(*map(float, xyz[k]))
                at.b_iso = float(b_iso[k])
                at.aniso = gemmi.SMat33f(0, 0, 0, 0, 0, 0)
                k += 1
    st.write_pdb(str(out))
