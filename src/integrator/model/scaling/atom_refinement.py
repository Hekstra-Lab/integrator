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

import logging
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from integrator.model.scaling.atomic_structure_factors import AtomicStructureFactors

logger = logging.getLogger(__name__)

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
# parameterisation: heavy atoms, riding hydrogens, occupancy groups
# ----------------------------------------------------------------------------


def _heavy_keys(st) -> list[tuple]:
    return [(ch.name, r.seqid.num, r.seqid.icode, r.name, a.name, a.altloc)
            for ch in st[0] for r in ch for a in r if a.element.name not in ("H", "D")]


class RefinableModel(torch.nn.Module):
    """An atomic model as refinement parameters, with structure factors from `AtomicStructureFactors`.

    Parameters are the heavy atoms' positions and isotropic B, in the start file's
    order (the order `GeometryRestraints` indexes), and optionally:

    - occupancy groups: a residue with exactly two conformers A and B gets one
      parameter s, occupancy s for A and 1 - s for B; a partial-occupancy atom with
      no altloc gets its own; every other atom keeps its file occupancy;
    - riding hydrogens: placed by gemmi from the monomer library on the current heavy
      atoms (`HydrogenChange.ReAddButWater`; waters get none), each translated with
      its parent between placements, B = 1.2 B_parent and the parent's occupancy --
      the convention of the DHFR simulation's true model;
    - the bulk-solvent k_sol, B_sol of the underlying `AtomicStructureFactors`.

    `replace_hydrogens()` re-places the hydrogens on the current heavy atoms; the
    refinement calls it once per macro-cycle.
    """

    def __init__(self, start_pdb: str | Path, monlib_dir: str | Path, dmin: float, riding_hydrogens: bool = False,
                 refine_occupancy: bool = False, refine_solvent: bool = False, work_dir: str | Path | None = None,
                 **asf_kwargs):
        super().__init__()
        import gemmi
        import tempfile

        self.monlib_dir = str(monlib_dir)
        self.riding = riding_hydrogens
        st = gemmi.read_structure(str(start_pdb))
        st.remove_hydrogens()
        st.setup_entities()
        self._heavy_st = st
        keys = _heavy_keys(st)
        self.n_heavy = len(keys)
        xyz = np.array([a.pos.tolist() for ch in st[0] for r in ch for a in r])
        b = np.array([a.b_iso for ch in st[0] for r in ch for a in r])
        occ = np.array([a.occ for ch in st[0] for r in ch for a in r])

        h_pos, h_parent = (self._place_hydrogens(xyz) if riding_hydrogens else (np.zeros((0, 3)), np.zeros(0, int)))
        self.n_h = len(h_parent)
        # the full model for SFcalculator: heavy atoms, then hydrogens (a separate chain)
        full = gemmi.Structure()
        full.cell = st.cell
        full.spacegroup_hm = st.spacegroup_hm
        model = gemmi.Model("1")
        for ch in st[0]:
            model.add_chain(ch)
        if self.n_h:
            hch = gemmi.Chain("H")
            for k, (pos, par) in enumerate(zip(h_pos, h_parent)):
                res = gemmi.Residue()
                res.name = "HYD"
                res.seqid = gemmi.SeqId(k + 1, " ")
                at = gemmi.Atom()
                at.name = "H"
                at.element = gemmi.Element("H")
                at.pos = gemmi.Position(*pos)
                at.b_iso = float(1.2 * b[par])
                at.occ = float(occ[par])
                res.add_atom(at)
                hch.add_residue(res)
            model.add_chain(hch)
        full.add_model(model)
        full.setup_entities()
        work = Path(work_dir) if work_dir else Path(tempfile.mkdtemp(prefix="refmodel_"))
        work.mkdir(parents=True, exist_ok=True)
        full_pdb = work / "model_with_riding_h.pdb"
        full.write_pdb(str(full_pdb))
        self.asf = AtomicStructureFactors(str(full_pdb), dmin=dmin, anisou="drop", **asf_kwargs)
        for p in self.asf.parameters():
            p.requires_grad_(False)
        if refine_solvent and self.asf.bulk_solvent:
            self.asf.raw_k_sol.requires_grad_(True)
            self.asf.raw_B_sol.requires_grad_(True)
        self.refine_solvent = refine_solvent and self.asf.bulk_solvent

        self.x = torch.nn.Parameter(torch.as_tensor(xyz, dtype=torch.float32))
        self.raw_b = torch.nn.Parameter(_softplus_inv(torch.as_tensor(b, dtype=torch.float32).clamp_min(1.0)))
        self.register_buffer("h_parent", torch.as_tensor(h_parent, dtype=torch.long))
        self.register_buffer("h_offset", torch.as_tensor(h_pos - xyz[h_parent] if self.n_h else np.zeros((0, 3)),
                                                         dtype=torch.float32))
        # occupancy groups
        self.register_buffer("occ_fixed", torch.as_tensor(occ, dtype=torch.float32))
        group = np.full(self.n_heavy, -1)
        sign = np.zeros(self.n_heavy)
        init = []
        if refine_occupancy:
            by_res: dict = {}
            for i, k in enumerate(keys):
                by_res.setdefault(k[:4], []).append(i)
            for res_key, idx in by_res.items():
                alts = sorted({keys[i][5] for i in idx if keys[i][5] not in ("\x00", " ", "")})
                if len(alts) == 2:
                    g = len(init)
                    a_idx = [i for i in idx if keys[i][5] == alts[0]]
                    init.append(float(np.mean(occ[a_idx])))
                    for i in idx:
                        if keys[i][5] == alts[0]:
                            group[i], sign[i] = g, 1.0
                        elif keys[i][5] == alts[1]:
                            group[i], sign[i] = g, -1.0
                for i in idx:
                    if group[i] < 0 and occ[i] < 0.999:
                        group[i], sign[i] = len(init), 1.0
                        init.append(float(occ[i]))
        self.register_buffer("occ_group", torch.as_tensor(group, dtype=torch.long))
        self.register_buffer("occ_sign", torch.as_tensor(sign, dtype=torch.float32))
        p0 = torch.as_tensor(init if init else [0.5], dtype=torch.float32).clamp(0.02, 0.98)
        self.occ_logit = torch.nn.Parameter(torch.log(p0 / (1 - p0)), requires_grad=bool(init))
        self.n_occ_groups = len(init)

    # -- hydrogens --------------------------------------------------------

    def _place_hydrogens(self, xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """gemmi-placed hydrogens on heavy positions `xyz` and each one's parent (heavy index)."""
        import gemmi

        st = self._heavy_st.clone()
        k = 0
        for ch in st[0]:
            for r in ch:
                for a in r:
                    a.pos = gemmi.Position(*map(float, xyz[k]))
                    a.b_iso = float(k)  # carries the heavy index through topology building
                    k += 1
        for ch in st[0]:
            for r in ch:
                for i in reversed(range(len(r))):
                    if r[i].name == "OXT":
                        del r[i]
        names = sorted({r.name for ch in st[0] for r in ch})
        monlib = gemmi.read_monomer_lib(self.monlib_dir, names, ignore_missing=True)
        topo = gemmi.prepare_topology(st, monlib, h_change=gemmi.HydrogenChange.ReAddButWater,
                                      warnings=None, ignore_unknown_links=True)
        pos, parent = [], []
        for bond in topo.bonds:
            a1, a2 = bond.atoms
            if a1.element.name == "H" and a2.element.name != "H":
                a1, a2 = a2, a1
            if a2.element.name == "H" and a1.element.name != "H":
                pos.append(a2.pos.tolist())
                parent.append(int(round(a1.b_iso)))
        return np.asarray(pos, dtype=float), np.asarray(parent, dtype=int)

    def replace_hydrogens(self) -> None:
        if not self.n_h:
            return
        xyz = self.x.detach().cpu().double().numpy()
        pos, parent = self._place_hydrogens(xyz)
        if len(parent) != self.n_h or not np.array_equal(parent, self.h_parent.cpu().numpy()):
            raise RuntimeError("hydrogen placement changed its atom list between macro-cycles")
        with torch.no_grad():
            self.h_offset.copy_(torch.as_tensor(pos - xyz[parent], dtype=torch.float32))

    # -- the model --------------------------------------------------------

    @property
    def b_iso(self) -> Tensor:
        return torch.nn.functional.softplus(self.raw_b)

    def occupancy(self) -> Tensor:
        if not self.n_occ_groups:
            return self.occ_fixed
        s = torch.sigmoid(self.occ_logit)
        g = self.occ_group.clamp_min(0)
        grouped = torch.where(self.occ_sign > 0, s[g], 1.0 - s[g])
        return torch.where(self.occ_group >= 0, grouped, self.occ_fixed)

    def f_sq(self) -> Tensor:
        occ = self.occupancy()
        b = self.b_iso
        if self.n_h:
            pos = torch.cat([self.x, self.x[self.h_parent] + self.h_offset])
            b = torch.cat([b, 1.2 * b[self.h_parent]])
            occ = torch.cat([occ, occ[self.h_parent]])
        else:
            pos = self.x
        return self.asf.f_sq_of(pos, b, occ)

    def refinable(self) -> dict[str, list]:
        groups = {"xyz": [self.x], "b": [self.raw_b]}
        if self.n_occ_groups:
            groups["occ"] = [self.occ_logit]
        if self.refine_solvent:
            groups["solvent"] = [self.asf.raw_k_sol, self.asf.raw_B_sol]
        return groups


def _softplus_inv(x: Tensor) -> Tensor:
    return x + torch.log(-torch.expm1(-x))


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


_GL_CACHE: dict = {}


def intensity_marginal_nll(y: Tensor, sig: Tensor, f_calc: Tensor, d: Tensor, sigma: Tensor,
                           eps: Tensor, centric: Tensor, n_nodes: int = 48, width: float = 8.0,
                           eta: Tensor | None = None) -> Tensor:
    """-log int p_sigmaA(I | |F_c|) N(y; I, sig^2) dI per reflection (Rice x Gaussian, intensities).

    p_sigmaA is the moment-matched Gamma of the sigma_A model (mean D^2|F_c|^2 + eps Sigma;
    variance (eps Sigma)^2 + 2 D^2 |F_c|^2 eps Sigma, doubled for centrics), the same prior
    svae_pixel_refinement uses. The integral is Gauss-Legendre over the posterior's bulk,
    located by the Gaussian product of the prior's moments with the measurement and taken
    to +-`width` of its sd, clamped at I = 0. y may be negative.

    With `eta` the measurement variance is sig^2 + eta^2 I^2: an error proportional to the
    intensity and shared by all of a reflection's observations (a scale error), which the
    merged sig cannot see because the mates' scatter does not contain it.
    """
    key = (n_nodes, y.device, y.dtype)
    if key not in _GL_CACHE:
        x, w = np.polynomial.legendre.leggauss(n_nodes)
        _GL_CACHE[key] = (torch.as_tensor(x, dtype=y.dtype, device=y.device),
                          torch.as_tensor(w, dtype=y.dtype, device=y.device))
    gx, gw = _GL_CACHE[key]
    a2 = d**2 * f_calc**2
    es = eps * sigma
    mean = a2 + es
    var = es**2 + 2.0 * a2 * es
    var = torch.where(centric, 2.0 * var, var).clamp_min(1e-12)
    k = (mean**2 / var).clamp_min(1e-3)
    r = mean / var
    with torch.no_grad():
        sig_loc = sig if eta is None else (sig**2 + (eta * mean) ** 2).sqrt()
        s2 = 1.0 / (1.0 / var + 1.0 / sig_loc**2)
        m = s2 * (mean / var + y / sig_loc**2)
        sd = s2.sqrt()
        lo = (m - width * sd).clamp_min(0.0)
        hi = torch.maximum(m + width * sd, lo + 1e-6)
        half = 0.5 * (hi - lo)
        nodes = (lo + half)[:, None] + half[:, None] * gx[None, :]
        log_w = torch.log(half)[:, None] + torch.log(gw)[None, :]
    log_prior = (k * torch.log(r) - torch.lgamma(k))[:, None] + (k[:, None] - 1.0) * torch.log(nodes) \
        - r[:, None] * nodes
    sd_n = sig[:, None] if eta is None else (sig[:, None] ** 2 + (eta[:, None] * nodes) ** 2).sqrt()
    log_lik = -0.5 * ((y[:, None] - nodes) / sd_n) ** 2 - torch.log(sd_n) - 0.5 * math.log(2 * math.pi)
    return -torch.logsumexp(log_w + log_prior + log_lik, dim=1)


def data_nll(data: "MergedAmplitudes", f_calc: Tensor, d: Tensor, sigma: Tensor) -> Tensor:
    """The per-reflection target for `data.target`: MLF on amplitudes or the intensity marginal."""
    if data.target == "intensity":
        eta = data.eta[data.shell] if data.eta is not None else None
        return intensity_marginal_nll(data.f_obs, data.sig_f, f_calc, d, sigma, data.eps, data.centric, eta=eta)
    return mlf_nll(data.f_obs, data.sig_f, f_calc, d, sigma, data.eps, data.centric)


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
    # "amplitude": f_obs, sig_f are French-Wilson F and SigF (MLF). "intensity": they are
    # the merged I and SigI, and the target is `intensity_marginal_nll`.
    target: str = "amplitude"
    # intensity target only: fit a per-shell dispersion eta_s with (D, Sigma) on the free
    # set (`fit_sigma_a` stores it in `eta`), measurement variance sig^2 + eta_s^2 I^2
    obs_dispersion: bool = False
    eta: Tensor | None = None

    def to(self, device) -> "MergedAmplitudes":
        for k, v in vars(self).items():
            if torch.is_tensor(v):
                setattr(self, k, v.to(device))
        return self

    @classmethod
    def from_arrays(cls, atoms: AtomicStructureFactors, hkl: np.ndarray, f: np.ndarray, sig_f: np.ndarray,
                    free: np.ndarray, spacegroup, n_shells: int = 10, target: str = "amplitude") -> "MergedAmplitudes":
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
                   centric=t(centric, torch.bool), shell=t(shell, torch.long), n_shells=n_shells, target=target)


def fit_sigma_a(data: MergedAmplitudes, f_calc: Tensor, select: Tensor, iters: int = 200) -> tuple[Tensor, Tensor]:
    """(D_s, Sigma_s) per shell maximising the likelihood of the selected rows, F_c fixed.

    With `data.obs_dispersion` (intensity target) a per-shell eta_s is fitted jointly and
    stored in `data.eta`, so the atom step that follows uses it at fixed value.
    """
    disp = data.obs_dispersion and data.target == "intensity"
    fc = f_calc.detach()
    s = data.shell
    # moment start: D from <F_o F_c>/<F_c^2>, Sigma from the residual power
    if data.target == "intensity":
        # D^2 from <y F_c^2>/<F_c^4>, Sigma from the mean absolute residual
        num = torch.zeros(data.n_shells, device=fc.device).index_add_(0, s[select], (data.f_obs * fc**2)[select])
        den = torch.zeros(data.n_shells, device=fc.device).index_add_(0, s[select], (fc**4)[select]).clamp_min(1e-12)
        d0 = (num / den).clamp_min(1e-12).sqrt()
        res = torch.zeros(data.n_shells, device=fc.device).index_add_(
            0, s[select], ((data.f_obs - d0[s] ** 2 * fc**2).abs() / data.eps)[select])
    else:
        num = torch.zeros(data.n_shells, device=fc.device).index_add_(0, s[select], (data.f_obs * fc)[select])
        den = torch.zeros(data.n_shells, device=fc.device).index_add_(0, s[select], (fc**2)[select]).clamp_min(1e-12)
        d0 = (num / den).clamp_min(1e-6)
        res = torch.zeros(data.n_shells, device=fc.device).index_add_(
            0, s[select], ((data.f_obs - d0[s] * fc) ** 2 / data.eps)[select])
    cnt = torch.bincount(s[select], minlength=data.n_shells).clamp_min(1)
    log_d = torch.log(d0).clone().requires_grad_(True)
    log_s = torch.log((res / cnt).clamp_min(1e-6)).clone().requires_grad_(True)
    free_params = [log_d, log_s]
    if disp:
        start = data.eta if data.eta is not None else torch.full((data.n_shells,), 0.05, device=fc.device)
        log_eta = torch.log(start.to(fc.device).clamp_min(1e-4)).clone().requires_grad_(True)
        free_params.append(log_eta)
    opt = torch.optim.LBFGS(free_params, max_iter=iters, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        if disp:
            data.eta = log_eta.exp()
        nll = data_nll(data, fc, log_d.exp()[s], log_s.exp()[s])
        # with eta the float32 sum stops changing before eta has moved (Sigma absorbs the
        # dispersion first); accumulate in float64 so L-BFGS sees the change
        loss = nll[select].double().sum() if disp else nll[select].sum()
        loss.backward()
        return loss

    opt.step(closure)
    if disp:
        data.eta = log_eta.detach().exp()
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
    # one L-BFGS over every parameter (False), or one per block in turn -- positions,
    # B, occupancy, solvent -- within each macro-cycle (True). From a flat B start the
    # joint optimiser leaves B nearly unchanged (correlation with the true B 0.61, from
    # 0.0 at a flat start); B alone from the true positions reaches 0.96.
    alternate: bool = False


def _lbfgs_step(block, all_params, atoms, data, work, d_s, sig_s, restraints, cfg, pos_of, b_of, b0_mean) -> None:
    """One L-BFGS run over `block` on the working-set NLL plus the restraints, the other parameters fixed."""
    opt = torch.optim.LBFGS(block, max_iter=cfg.lbfgs_iter, history_size=20, line_search_fn="strong_wolfe")

    def closure():
        for p in all_params:
            p.grad = None
        f = atoms.f_sq().clamp_min(1e-12).sqrt()[data.rows]
        nll = data_nll(data, f, d_s[data.shell], sig_s[data.shell])
        loss = nll[work].sum()
        if restraints is not None and cfg.w_geometry > 0:
            loss = loss + cfg.w_geometry * sum(restraints.energy(pos_of()).values())
        if cfg.refine_b:
            b = b_of()
            if restraints is not None and cfg.w_adp > 0:
                loss = loss + cfg.w_adp * restraints.b_similarity(b, cfg.b_similarity_esd)
            loss = loss + 0.5 * ((b.mean() - b0_mean) / cfg.b_mean_tether_esd) ** 2
        loss.backward()
        return loss

    # a line-search trial can carry the positions to non-finite values, where the plane
    # restraint's eigendecomposition raises; the block is then restored and left unchanged
    # for this step (a run that never fails is unaffected)
    saved = [p.detach().clone() for p in block]
    try:
        opt.step(closure)
        failed = not all(torch.isfinite(p).all() for p in block)
    except (torch.linalg.LinAlgError, RuntimeError) as err:
        failed = True
        logger.warning("atom L-BFGS step failed (%s); block restored", err)
    if failed:
        with torch.no_grad():
            for p, s in zip(block, saved, strict=True):
                p.copy_(s)
        for p in all_params:
            p.grad = None


def refine_atoms(atoms: AtomicStructureFactors | RefinableModel, data: MergedAmplitudes,
                 restraints: GeometryRestraints | None, cfg: RefineConfig, log=print) -> list[dict]:
    """Macro-cycles of: (D, Sigma) on the free set; L-BFGS on the atoms against the working set.

    `atoms` is an `AtomicStructureFactors` (positions and B) or a `RefinableModel`
    (positions, B, and whichever of occupancy groups, riding hydrogens and solvent it
    was built with; hydrogens are re-placed at the start of each macro-cycle).
    """
    work = ~data.free
    if isinstance(atoms, RefinableModel):
        pos_of, b_of = (lambda: atoms.x), (lambda: atoms.b_iso)
        groups = atoms.refinable()
        if not cfg.refine_b:
            groups.pop("b")
        blocks = list(groups.values())
    else:
        pos_of, b_of = (lambda: atoms.atom_pos_mu), (lambda: atoms.atom_b_iso)
        blocks = [[atoms.atom_pos_mu]] + ([[atoms.atom_raw_sigma]] if cfg.refine_b else [])
    params = [p for g in blocks for p in g]
    steps = blocks if cfg.alternate else [params]
    b0_mean = float(b_of().mean())
    history = []
    for cycle in range(cfg.macro_cycles):
        if isinstance(atoms, RefinableModel):
            atoms.replace_hydrogens()
        with torch.no_grad():
            fc = atoms.f_sq().clamp_min(0).sqrt()[data.rows]
        d_s, sig_s = fit_sigma_a(data, fc, data.free)
        for block in steps:
            _lbfgs_step(block, params, atoms, data, work, d_s, sig_s, restraints, cfg, pos_of, b_of, b0_mean)
        with torch.no_grad():
            f = atoms.f_sq().clamp_min(0).sqrt()[data.rows]
            d_s, sig_s = fit_sigma_a(data, f, data.free)
            # R after a least-squares scale per shell (fitted on the working set), the
            # resolution falloff being carried by D rather than by an overall B
            # on intensities the comparison is with |F_c|^2 (R on I, not on F)
            fm = f * f if data.target == "intensity" else f
            num = torch.zeros(data.n_shells, device=f.device).index_add_(0, data.shell[work], (data.f_obs * fm)[work])
            den = torch.zeros(data.n_shells, device=f.device).index_add_(0, data.shell[work], (fm * fm)[work])
            k = (num / den.clamp_min(1e-12))[data.shell]
            r = lambda m: float((data.f_obs[m] - k[m] * fm[m]).abs().sum() / data.f_obs[m].abs().sum())  # noqa: E731
            nll = data_nll(data, f, d_s[data.shell], sig_s[data.shell])
        row = {"cycle": cycle + 1, "r_work": r(work), "r_free": r(data.free),
               "nll_free_per_refl": float(nll[data.free].mean()), "mean_b": float(b_of().mean())}
        if data.obs_dispersion and data.eta is not None:
            row["sigma_s"] = " ".join(f"{v:.3g}" for v in sig_s.tolist())
            row["eta_s"] = " ".join(f"{v:.3g}" for v in data.eta.tolist())
        if isinstance(atoms, RefinableModel):
            if atoms.n_occ_groups:
                row["occ_mean"] = float(torch.sigmoid(atoms.occ_logit).mean())
            if atoms.refine_solvent:
                row["k_sol"] = float(torch.nn.functional.softplus(atoms.asf.raw_k_sol))
                row["B_sol"] = float(torch.nn.functional.softplus(atoms.asf.raw_B_sol))
        if restraints is not None:
            row.update({f"rmsz_{k}": v for k, v in restraints.rmsz(pos_of().detach()).items()})
        history.append(row)
        log(row)
    return history


def write_pdb(template: str | Path, xyz, b_iso, out: str | Path, occ=None) -> None:
    """`template` with its non-hydrogen atoms' positions, isotropic B (and occupancies) replaced, in file order."""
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
                if occ is not None:
                    at.occ = float(occ[k])
                at.aniso = gemmi.SMat33f(0, 0, 0, 0, 0, 0)
                k += 1
    st.remove_hydrogens()
    st.write_pdb(str(out))
