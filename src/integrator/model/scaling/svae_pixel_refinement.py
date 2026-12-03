"""svae_merging whose working reflections take their intensity from an atomic model, refined on pixels.

One objective for the whole chain: the atoms (positions, B, optionally occupancy
groups, riding hydrogens and bulk solvent; `atom_refinement.RefinableModel`) predict
F_calc for every reflection, and the pixel likelihood of the shoeboxes reaches them
through the per-reflection intensity. Nothing is merged or French-Wilson-corrected in
between. Two links between F_calc and the intensity of a WORKING reflection
(`atom_intensity`):

    latent   I_h ~ q(I_h), the conjugate Gamma posterior of svae_merging, with the
             sigma_A prior given the atoms in place of the Wilson prior: moment
             matched, mean D_s^2 |F_c|^2 + eps Sigma_s and variance
             (eps Sigma_s)^2 + 2 D_s^2 |F_c|^2 eps Sigma_s (twice that for centrics).
             The atoms' gradient arrives through the posterior's rsample and the KL
             to the prior; Sigma absorbs the atomic model's own error.
    direct   I_h = k_s |F_c|^2 exactly, k_s one scale per resolution shell. Written
             as a Gamma of concentration `direct_concentration` and mean k_s |F_c|^2
             used as both posterior and prior: its rsample is that value to 1/sqrt(K)
             with the pathwise gradient, and its KL is zero. The atoms' gradient is
             the pixel likelihood's alone.

FREE reflections (R-free flag in `rfree_mtz_path`) and reflections outside the atoms'
list keep svae_merging's own latent with the Wilson prior in both modes, so the atoms
never see them and R-free of an export stays a held-out measure. (D_s, Sigma_s) are
fitted on the free reflections alone, by E_q[log p_sigmaA(I_h)] with q and the atoms
detached (Read 1986; the separation the audit asked for); in the working prior they are
detached.

The atoms are not in the Adam optimiser the network uses. A minibatch holds a few
hundred reflections and every reflection depends on every atom, so a single batch's
atom gradient is mostly noise (per-coordinate signal-to-noise 0.16 at 500 reflections).
The class accumulates the atoms' data gradient over `atom_accumulate_batches` batches,
rescales it to the whole training set, adds the restraint gradient once, and takes one
Adam step per block (positions, B, occupancy, solvent; each its own learning rate, which
is the preconditioning the alternating L-BFGS needed). Riding hydrogens follow their
parent atoms by translation within an epoch and are re-placed by gemmi at epoch ends.

Training of the network differs from svae_merging only through the working
reflections' prior; the free reflections and the export path are the parent's.
"""

from __future__ import annotations

import logging
import math
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch import Tensor
from torch.distributions import Gamma

from integrator.model.scaling.atom_refinement import (
    GeometryRestraints,
    RefinableModel,
    build_monomer_library,
    write_pdb,
)
from integrator.model.scaling.svae_merging import SVAEMergingIntegrator

logger = logging.getLogger(__name__)


class SVAEPixelRefinementIntegrator(SVAEMergingIntegrator):
    """svae_merging with the atoms' sigma_A prior (or |F_c|^2 itself) on working reflections."""

    def __init__(self, cfg, loss, encoders, surrogates):
        super().__init__(cfg, loss, encoders, surrogates)
        for key in ("pdb_path", "chem_data", "rfree_mtz_path"):
            if getattr(cfg, key) is None:
                raise ValueError(f"svae_pixel_refinement requires {key}.")
        if cfg.atom_intensity not in ("latent", "direct", "marginal"):
            raise ValueError(f"atom_intensity must be 'latent', 'direct' or 'marginal', got {cfg.atom_intensity!r}")
        if cfg.gate_em_iters:
            raise ValueError("svae_pixel_refinement: the gate EM fixed point uses the Wilson prior; "
                             "set gate_em_iters: 0.")
        import gemmi

        self.atom_intensity = cfg.atom_intensity
        self.direct_concentration = float(cfg.direct_concentration)
        self.marginal_nodes = int(cfg.marginal_nodes)
        self.marginal_width = float(cfg.marginal_width)
        self._marginal_nll = None
        st = gemmi.read_structure(cfg.pdb_path)
        names = sorted({r.name for ch in st[0] for r in ch})
        self._work_dir = Path(tempfile.mkdtemp(prefix="pixref_"))
        monlib = build_monomer_library(cfg.chem_data, names, self._work_dir / "monlib")
        self.model_atoms = RefinableModel(
            cfg.pdb_path, monlib, dmin=cfg.atom_dmin if cfg.atom_dmin is not None else cfg.dmin,
            riding_hydrogens=cfg.riding_hydrogens, refine_occupancy=cfg.refine_occupancy,
            refine_solvent=cfg.refine_solvent, work_dir=self._work_dir,
            bulk_solvent=cfg.bulk_solvent, solvent_units=cfg.solvent_units,
            solvent_falloff=cfg.solvent_falloff, k_sol_init=cfg.k_sol_init, B_sol_init=cfg.B_sol_init,
        )
        self.restraints = GeometryRestraints(cfg.pdb_path, monlib)
        self._pdb_template = cfg.pdb_path
        asf = self.model_atoms.asf

        # per row of the atoms' reflection list: free flag, epsilon, centric, shell
        import reciprocalspaceship as rs

        hasu = np.asarray(asf.sfcalc.Hasu_array, dtype=np.int64)
        sg = asf.sfcalc.space_group
        eps = rs.utils.compute_structurefactor_multiplicity(hasu, sg).astype(np.float32)
        centric = rs.utils.is_centric(hasu, sg)
        f = rs.read_mtz(str(cfg.rfree_mtz_path))
        flags = {tuple(map(int, k)): int(v) for k, v in f["R-free-flags"].items()}
        free = np.array([flags.get(tuple(h), -1) == cfg.rfree_flag_value for h in hasu.tolist()])
        inv_d2 = 1.0 / np.square(asf.d_hasu.numpy().astype(np.float64))
        n_sh = int(cfg.sigma_a_shells)
        edges = np.quantile(inv_d2, np.linspace(0, 1, n_sh + 1))
        shell = np.clip(np.searchsorted(edges, inv_d2, side="right") - 1, 0, n_sh - 1)
        self.register_buffer("row_free", torch.as_tensor(free))
        self.register_buffer("row_eps", torch.as_tensor(eps))
        self.register_buffer("row_centric", torch.as_tensor(centric))
        self.register_buffer("row_shell", torch.as_tensor(shell, dtype=torch.long))
        self.n_shells_sa = n_sh
        # (D, Sigma) per shell for `latent`, k per shell for `direct`; initialised
        # from the data on the first batch (`_init_from_batch`)
        self.log_d2 = nn.Parameter(torch.zeros(n_sh))
        self.log_sigma = nn.Parameter(torch.zeros(n_sh))
        self.log_k = nn.Parameter(torch.zeros(n_sh))
        self.register_buffer("_initialised", torch.zeros((), dtype=torch.bool))
        # each link trains only its own shell parameters; the other set is never reached
        unused = (self.log_d2, self.log_sigma) if self.atom_intensity == "direct" else (self.log_k,)
        for p in unused:
            p.requires_grad_(False)

        # the atoms' own optimiser and gradient accumulator
        for p in self.model_atoms.parameters():
            p.requires_grad_(False)
        self._atom_groups = self.model_atoms.refinable()
        lrs = {"xyz": cfg.atom_lr_xyz, "b": cfg.atom_lr_b, "occ": cfg.atom_lr_occ, "solvent": cfg.atom_lr_solvent}
        for g in self._atom_groups.values():
            for p in g:
                p.requires_grad_(True)
        self._atom_opt = torch.optim.Adam(
            [{"params": ps, "lr": lrs[name]} for name, ps in self._atom_groups.items()])
        self.atom_accumulate_batches = int(cfg.atom_accumulate_batches)
        self.atom_start_epoch = int(cfg.atom_start_epoch)
        self.atom_b_start_epoch = int(cfg.atom_b_start_epoch)
        self.atom_prior_to_network = bool(cfg.atom_prior_to_network)
        if not self.atom_prior_to_network and cfg.atom_intensity != "marginal":
            raise ValueError("atom_prior_to_network: false needs atom_intensity: marginal "
                             "(otherwise the atoms receive no gradient)")
        self.atom_lr_gamma = float(cfg.atom_lr_gamma)
        self.w_geometry = float(cfg.atom_restraint_weight)
        self.b_similarity_esd = 5.0
        self._acc_batches = 0
        self._acc_obs = 0
        self._b0_mean = float(self.model_atoms.b_iso.mean())
        self._fsq_cache: Tensor | None = None
        self._batch_metadata: dict | None = None
        self._last_batch_size = 1
        self.register_buffer("x_start", self.model_atoms.x.detach().clone())
        self._grad_log: list[dict] = []
        self.atoms_only = cfg.atoms_only_from is not None
        if self.atoms_only:
            self._load_and_freeze_network(cfg.atoms_only_from)
        self.atom_history: list[dict] = []

    def _load_and_freeze_network(self, path: str) -> None:
        """Load a parent checkpoint's network and freeze it; the shell parameters stay trainable."""
        sd = torch.load(path, map_location="cpu", weights_only=False)["state_dict"]
        own = self.state_dict()
        keep = {k: v for k, v in sd.items() if k in own and own[k].shape == v.shape}
        res = self.load_state_dict(keep, strict=False)
        mine = ("model_atoms.", "restraints.", "log_d2", "log_sigma", "log_k", "x_start", "row_", "_initialised")
        missing = [k for k in res.missing_keys if not k.startswith(mine)]
        if missing:
            raise RuntimeError(f"atoms_only_from: checkpoint lacks network weights {missing[:8]}")
        shell = {id(p) for p in (self.log_d2, self.log_sigma, self.log_k) if p.requires_grad}
        atom = {id(p) for p in self.model_atoms.parameters()}
        for p in self.parameters():
            if id(p) not in shell and id(p) not in atom:
                p.requires_grad_(False)
        logger.info("atoms_only_from %s: loaded %d tensors, network frozen", path, len(keep))

    # ------------------------------------------------------------------
    # optimiser: the network's Adam without the atoms

    def _build_optimizer(self) -> torch.optim.Optimizer:
        opt = super()._build_optimizer()
        atom = {id(p) for p in self.model_atoms.parameters()}
        for g in opt.param_groups:
            g["params"] = [p for p in g["params"] if id(p) not in atom and p.requires_grad]
        opt.param_groups = [g for g in opt.param_groups if g["params"]]
        return opt

    # ------------------------------------------------------------------
    # the atoms' prior per HKL row of a batch

    def _rows_of(self, metadata: dict, inverse: Tensor, n_unique: int, device) -> Tensor:
        """Row of the atoms' list for each unique HKL of the batch; -1 outside the list."""
        asf = self.model_atoms.asf
        rows_obs = asf.lookup(metadata["H"].to(device), metadata["K"].to(device), metadata["L"].to(device))
        rows = torch.full((n_unique,), -1, dtype=torch.long, device=device)
        rows[inverse] = rows_obs
        return rows

    def _sigma_a_moments(self, fsq: Tensor, rows: Tensor, d2: Tensor, sigma: Tensor) -> tuple[Tensor, Tensor]:
        sh = self.row_shell[rows]
        eps = self.row_eps[rows]
        es = eps * sigma[sh]
        a2 = d2[sh] * fsq
        mean = a2 + es
        var = es**2 + 2.0 * a2 * es
        var = torch.where(self.row_centric[rows], 2.0 * var, var)
        return mean, var

    def _init_from_batch(self, fsq_rows: Tensor, tau_h: Tensor, rows: Tensor) -> None:
        """D^2, Sigma and k per shell from the Wilson prior mean of the first batch's rows."""
        with torch.no_grad():
            wmean = 1.0 / tau_h.clamp(min=1e-12)
            sh = self.row_shell[rows]
            for s in range(self.n_shells_sa):
                m = sh == s
                if m.sum() < 3:
                    continue
                ratio = float((wmean[m] / fsq_rows[m].clamp(min=1e-6)).median())
                self.log_k[s] = math.log(max(ratio, 1e-12))
                self.log_d2[s] = math.log(max(0.8 * ratio, 1e-12))
                self.log_sigma[s] = math.log(max(0.2 * float(wmean[m].median()), 1e-12))
            self._initialised.fill_(True)

    def _responsibility_merge(self, logits, gate, counts, scale, profile_mean, mask, asu_ids, d_per_obs,
                              group_labels, wl_per_obs=None, extras=None, bg_pin=None):
        qi_h, alpha_h, beta_h, inverse, unique, tau_h, qbg, r = super()._responsibility_merge(
            logits, gate, counts, scale, profile_mean, mask, asu_ids, d_per_obs, group_labels,
            wl_per_obs, extras, bg_pin)
        meta = self._batch_metadata
        if meta is None:
            return qi_h, alpha_h, beta_h, inverse, unique, tau_h, qbg, r
        device = alpha_h.device
        rows = self._rows_of(meta, inverse, unique.shape[0], device)
        inside = rows >= 0
        safe = rows.clamp_min(0)
        fsq = self._fsq_cache if self._fsq_cache is not None else self.model_atoms.f_sq()
        fsq_rows = fsq[safe]
        working = inside & ~self.row_free[safe]
        if not bool(self._initialised) and bool(working.any()):
            self._init_from_batch(fsq_rows[working].detach(), tau_h[working].detach(), safe[working])
        # the data part of the conjugate update, without the Wilson prior
        a_data = alpha_h - self.alpha_W
        b_data = beta_h - tau_h
        if self.atom_intensity in ("latent", "marginal"):
            # marginal: the network's posterior takes the sigma_A prior with the atoms
            # detached; the atoms' gradient is the exact pixel marginal below
            f_prior = fsq_rows.detach() if self.atom_intensity == "marginal" else fsq_rows
            mean, var = self._sigma_a_moments(f_prior, safe, self.log_d2.detach().exp(),
                                              self.log_sigma.detach().exp())
            k0 = (mean**2 / var.clamp(min=1e-12)).clamp(min=1e-3)
            r0 = (mean / var.clamp(min=1e-12)).clamp(min=1e-12)
            if self.atom_prior_to_network:
                alpha_w = torch.where(working, k0 + a_data, alpha_h)
                beta_w = torch.where(working, r0 + b_data, beta_h)
            else:
                alpha_w, beta_w = alpha_h, beta_h  # the parent's Wilson-prior posterior
        else:
            mu = self.log_k.exp()[self.row_shell[safe]] * fsq_rows
            K = self.direct_concentration
            alpha_w = torch.where(working, torch.full_like(mu, K), alpha_h)
            beta_w = torch.where(working, K / mu.clamp(min=1e-12), beta_h)
            k0, r0 = alpha_w, beta_w
        self._prior_working = (working, k0, r0)
        self._prior_rows = safe
        qi_h = Gamma(alpha_w.clamp(min=1e-6), beta_w.clamp(min=1e-12))
        self._marginal_nll = None
        if self.atom_intensity == "marginal" and self.training and bool(working.any()):
            self._marginal_nll = self._pixel_marginal_nll(
                counts, mask, profile_mean, scale, qbg, inverse, safe, working, fsq_rows,
                alpha_w.detach(), beta_w.detach(), k0.detach(), r0.detach())
        return qi_h, alpha_w, beta_w, inverse, unique, tau_h, qbg, r

    def _pixel_marginal_nll(self, counts, mask, profile_mean, scale, qbg, inverse, rows, working, fsq_rows,
                            alpha_post, beta_post, k_prior, r_prior) -> Tensor:
        """-sum_h log int p_sigmaA(I | F_c,h) prod_i prod_p Poisson(c_ip | s_i I p_ip + b_i) dI, working rows.

        The integral is a quadrature over `marginal_nodes` points log-spaced across the
        union of the posterior's and the prior's +-`marginal_width` sd ranges (both
        detached, so the nodes are fixed numbers). The pixel term at each node is then
        constant in the atoms and is computed without gradient; the atoms enter through
        the sigma_A density at the nodes alone. Profile, background and scale are the
        network's, detached: this term trains the atoms only.
        """
        n_k, w = self.marginal_nodes, self.marginal_width
        with torch.no_grad():
            b = counts.shape[0]
            m = mask.reshape(b, -1).float()
            c = counts.clamp(min=0).reshape(b, -1).float() * m
            p = profile_mean.reshape(b, -1).float() * m
            s = scale.reshape(-1).float()
            bg = qbg.mean.reshape(-1).float()
            mu_q, sd_q = alpha_post / beta_post, alpha_post.sqrt() / beta_post
            mu_p, sd_p = k_prior / r_prior, k_prior.sqrt() / r_prior
            hi = torch.maximum(mu_q + w * sd_q, mu_p + w * sd_p).clamp(min=1e-6)
            lo = torch.minimum(mu_q - w * sd_q, mu_p - w * sd_p)
            lo = torch.maximum(lo, 1e-4 * hi)
            t = torch.linspace(0.0, 1.0, n_k, device=c.device)
            u = lo.log()[:, None] + (hi.log() - lo.log())[:, None] * t[None, :]   # (H, K)
            nodes = u.exp()
            du = (hi.log() - lo.log())[:, None] / (n_k - 1)
            trap = torch.ones(n_k, device=c.device)
            trap[0] = trap[-1] = 0.5
            log_w = torch.log(du * trap[None, :]) + u                             # dI = I du
            # per observation and node: sum_p c log(s I p + b) - (s I sum_p p + P b)
            node_obs = nodes[inverse]                                              # (B, K)
            ll_obs = torch.empty_like(node_obs)
            chunk = 16
            for j in range(0, n_k, chunk):
                ik = node_obs[:, j:j + chunk]                                      # (B, k)
                lam = s[:, None, None] * ik[:, None, :] * p[:, :, None] + bg[:, None, None]
                lam = torch.where(m[:, :, None] > 0, lam.clamp(min=1e-12), torch.ones_like(lam))
                ll_obs[:, j:j + chunk] = (c[:, :, None] * lam.log()).sum(1) - (
                    s[:, None] * ik * p.sum(1, keepdim=True) + (m.sum(1) * bg)[:, None])
            ll_h = torch.zeros(alpha_post.shape[0], n_k, device=c.device).index_add_(0, inverse, ll_obs)
        # the atoms' sigma_A density at the nodes (attached), D and Sigma detached
        mean, var = self._sigma_a_moments(fsq_rows, rows, self.log_d2.detach().exp(), self.log_sigma.detach().exp())
        kk = (mean**2 / var.clamp(min=1e-12)).clamp(min=1e-3)
        rr = (mean / var.clamp(min=1e-12)).clamp(min=1e-12)
        log_prior = (kk * rr.log() - torch.lgamma(kk))[:, None] + (kk[:, None] - 1.0) * u - rr[:, None] * nodes
        log_marg = torch.logsumexp(log_w + log_prior + ll_h, dim=1)
        return -(log_marg[working]).sum()

    # ------------------------------------------------------------------
    # forward: metadata for the merge, F_calc once per batch

    def _forward_impl(self, counts, shoebox, mask, metadata):
        self._batch_metadata = metadata
        self._fsq_cache = self.model_atoms.f_sq()
        try:
            return super()._forward_impl(counts, shoebox, mask, metadata)
        finally:
            self._batch_metadata = None

    def finalize_merge(self, dataloader) -> None:
        """The parent's full-dataset merge, with every row on the Wilson prior.

        The exported posterior is therefore svae_merging's; the merged rb export, the
        one this class is scored with, is free of any prior either way.
        """
        self._batch_metadata = None
        self._fsq_cache = None
        super().finalize_merge(dataloader)

    def _wilson_kl_per_hkl(self, qi_h: Gamma, tau_h: Tensor, centric: Tensor | None = None) -> Tensor:
        """Wilson KL for free and out-of-list rows; the atoms' prior for working rows (zero in `direct`)."""
        kl = super()._wilson_kl_per_hkl(qi_h, tau_h, centric)
        prior = getattr(self, "_prior_working", None)
        if prior is None:
            return kl
        working, k0, r0 = prior
        if not self.atom_prior_to_network:
            return kl
        if self.atom_intensity == "direct":
            return torch.where(working, torch.zeros_like(kl), kl)
        kl_atoms = torch.distributions.kl_divergence(qi_h, Gamma(k0.clamp(min=1e-6), r0.clamp(min=1e-12)))
        return torch.where(working, kl_atoms, kl)

    def _sigma_a_free_loss(self, qi_h: Gamma) -> Tensor:
        """-E_q[log p_sigmaA(I_h)] over the batch's free rows, q and the atoms detached."""
        rows = getattr(self, "_prior_rows", None)
        if rows is None or self.atom_intensity == "direct":
            return self.log_d2.sum() * 0.0
        free = self.row_free[rows] & (rows >= 0)
        if not bool(free.any()):
            return self.log_d2.sum() * 0.0
        if self._fsq_cache is None:
            return self.log_d2.sum() * 0.0
        fsq = self._fsq_cache.detach()[rows[free]]
        mean, var = self._sigma_a_moments(fsq, rows[free], self.log_d2.exp(), self.log_sigma.exp())
        k = (mean**2 / var.clamp(min=1e-12)).clamp(min=1e-3)
        r = (mean / var.clamp(min=1e-12)).clamp(min=1e-12)
        a, b = qi_h.concentration.detach()[free], qi_h.rate.detach()[free]
        e_i, e_log_i = a / b, torch.digamma(a) - torch.log(b)
        log_p = k * torch.log(r) - torch.lgamma(k) + (k - 1.0) * e_log_i - r * e_i
        return -log_p.sum()

    # ------------------------------------------------------------------
    # training step: the parent's loss plus the free-set sigma_A term

    def training_step(self, batch, batch_idx):
        out = super().training_step(batch, batch_idx)
        n = batch[0].shape[0]
        # the free-set sigma_A term, scaled like the parent's per-observation mean
        qi_h = getattr(self, "_last_qi_h", None)
        if qi_h is not None and self.atom_intensity in ("latent", "marginal"):
            extra = self._sigma_a_free_loss(qi_h) / n
            if self.atom_intensity == "marginal" and getattr(self, "_marginal_nll", None) is not None:
                extra = extra + self._marginal_nll / n
            if isinstance(out, dict):
                out["loss"] = out["loss"] + extra
            else:
                out = out + extra
        self._acc_obs += n
        return out

    def forward(self, counts, shoebox, mask, metadata):
        out = super().forward(counts, shoebox, mask, metadata)
        if isinstance(out, dict) and "qi_h" in out:
            self._last_qi_h = out["qi_h"]
        return out

    def on_after_backward(self) -> None:
        super_hook = getattr(super(), "on_after_backward", None)
        if super_hook is not None:
            super_hook()
        if not self.training:
            return
        # the batch loss is a per-observation mean: bring the atoms' gradient to a sum
        n = max(int(self._last_batch_size), 1)
        for g in self._atom_groups.values():
            for p in g:
                if p.grad is not None:
                    acc = getattr(p, "_acc", None)
                    p._acc = p.grad * n if acc is None else acc + p.grad * n
                    p.grad = None
        self._acc_batches += 1
        every = self.atom_accumulate_batches
        n_batches = int(getattr(self.trainer, "num_training_batches", 0) or 0)
        if every <= 0:
            every = max(n_batches, 1)
        if self._acc_batches >= every:
            if int(getattr(self, "current_epoch", 0)) < self.atom_start_epoch:
                self._discard_atom_gradient()
            else:
                self._atom_step(n_batches)

    def on_train_batch_start(self, batch, batch_idx):
        self._last_batch_size = batch[0].shape[0]
        hook = getattr(super(), "on_train_batch_start", None)
        return hook(batch, batch_idx) if hook is not None else None

    def _discard_atom_gradient(self) -> None:
        for g in self._atom_groups.values():
            for p in g:
                p._acc = None
                p.grad = None
        self._acc_batches = 0
        self._acc_obs = 0

    def _atom_step(self, n_batches: int) -> None:
        """One Adam step on the atoms from the accumulated data gradient plus the restraints."""
        frac = self._acc_batches / max(n_batches, self._acc_batches)
        scale = 1.0 / frac if frac > 0 else 1.0
        params = [p for g in self._atom_groups.values() for p in g]
        for p in params:
            p.grad = None
        with torch.enable_grad():
            e = sum(self.restraints.energy(self.model_atoms.x).values()) * self.w_geometry
            b = self.model_atoms.b_iso
            e = e + self.w_geometry * self.restraints.b_similarity(b, self.b_similarity_esd)
            e.backward()
        norms = {}
        b_frozen = int(getattr(self, "current_epoch", 0)) < self.atom_b_start_epoch
        for name, ps in self._atom_groups.items():
            for p in ps:
                if name == "b" and b_frozen:
                    p._acc = None
                    p.grad = None
                    continue
                acc = getattr(p, "_acc", None)
                data = acc * scale if acc is not None else torch.zeros_like(p)
                restr = p.grad if p.grad is not None else torch.zeros_like(p)
                if name in ("xyz", "b"):
                    norms[f"grad_{name}_data"] = float(data.norm())
                    norms[f"grad_{name}_restraint"] = float(restr.norm())
                p.grad = data + restr
                p._acc = None
        self._grad_log.append(norms)
        self._atom_opt.step()
        self._atom_opt.zero_grad(set_to_none=True)
        # The mean atomic B is a gauge direction: D_s (latent) or k_s (direct) per shell
        # absorbs a uniform shift, and a tether is negligible against a data gradient
        # rescaled to the training set (+0.2 A^2 per epoch on mos005). Project it back
        # exactly: shift every B by the same amount so the mean is the start's.
        # (skipped while B is frozen: it took no step, and the softplus round trip
        # would perturb it at float precision)
        if not b_frozen:
            with torch.no_grad():
                m = self.model_atoms
                b = m.b_iso
                target = (b - b.mean() + self._b0_mean).clamp_min(0.5)
                m.raw_b.copy_(target + torch.log(-torch.expm1(-target)))
        self._acc_batches = 0
        self._acc_obs = 0

    def on_train_epoch_end(self) -> None:
        super().on_train_epoch_end()
        if self._acc_batches:
            if int(self.current_epoch) < self.atom_start_epoch:
                self._discard_atom_gradient()
            else:
                self._atom_step(int(getattr(self.trainer, "num_training_batches", 0) or self._acc_batches))
        if int(self.current_epoch) >= self.atom_start_epoch and self.atom_lr_gamma != 1.0:
            for g in self._atom_opt.param_groups:
                g["lr"] *= self.atom_lr_gamma
        self.model_atoms.replace_hydrogens()
        m = self.model_atoms
        row = {"epoch": int(self.current_epoch), "mean_b": float(m.b_iso.mean()),
               "rmsd_from_start": float((m.x.detach() - self.x_start).pow(2).sum(1).mean().sqrt())}
        if self.atom_intensity in ("latent", "marginal"):
            row["d_lowres"] = float(self.log_d2.exp()[0].sqrt())  # D of the lowest shell, |F_c| -> sqrt(I) units
        if m.refine_solvent:
            row["k_sol"] = float(torch.nn.functional.softplus(m.asf.raw_k_sol))
        if self._grad_log:
            for k in self._grad_log[0]:
                row[k] = float(np.mean([g[k] for g in self._grad_log if k in g]))
            row["atom_steps"] = len(self._grad_log)
            self._grad_log = []
        rz = self.restraints.rmsz(m.x.detach())
        row.update({f"rmsz_{k}": v for k, v in rz.items()})
        self.atom_history.append(row)
        for k, v in row.items():
            if k != "epoch":
                self.log(f"atoms/{k}", float(v), on_epoch=True)
        out = self._atoms_dir()
        if out is not None:
            out.mkdir(parents=True, exist_ok=True)
            self.write_model(out / f"epoch_{self.current_epoch:04d}.pdb")
            import csv

            with open(out / "atom_trajectory.csv", "w", newline="") as fh:
                keys = sorted({k for r in self.atom_history for k in r}, key=lambda k: (k != "epoch", k))
                w = csv.DictWriter(fh, fieldnames=keys)
                w.writeheader()
                w.writerows(self.atom_history)

    def _atoms_dir(self) -> Path | None:
        """`atoms/` beside the run's checkpoints (train.py's `files/`), else the trainer's log_dir."""
        cb = getattr(self.trainer, "checkpoint_callback", None)
        dirpath = getattr(cb, "dirpath", None)
        if dirpath:
            return Path(dirpath).parent / "atoms"
        log_dir = getattr(self.trainer, "log_dir", None)
        return Path(log_dir) / "atoms" if log_dir else None

    def write_model(self, path) -> None:
        m = self.model_atoms
        write_pdb(self._pdb_template, m.x.detach().cpu().numpy(), m.b_iso.detach().cpu().numpy(), path,
                  occ=m.occupancy().detach().cpu().numpy())
