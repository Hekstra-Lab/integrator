"""svae_pixel_collapsed_refinement with an unknown scale per group of observations, fed by the atoms.

The serial-crystallography case: each still (here, each `scale_group` of ~30 spots made
by `scripts/sim_truth/make_scale_groups.py`) carries one unknown scale k_g, and each
reflection is seen once or twice, so redundancy says little about k_g. Merging cannot
recover it; an atomic model predicts every reflection's intensity and can.

The rate of observation i in group g is k_g s_i I_h p + b_i, with s_i the parent's
scale (`_get_scale`) and log k_g a buffer, centred to mean zero over the groups (the
overall scale is the atoms' D_s and the Wilson G). At epoch ends from
`scale_group_start_epoch`, every `scale_group_every` epochs, after the parent's atom step
when one is due, k_g is re-estimated from the merged rb statistics of all observations
(`merged_rb.merge` with the per-observation table): observation i gives y_i = J_i / s_i
with variance v_i, and its reflection's reference intensity R_i is the precision-weighted
combination of

- the leave-one-out merge of its mates, x_{h,-i} with variance 1 / (W_h - 1 / v_i), and
- for a working reflection, with weight lambda = `scale_feedback_weight`, the refined
  atoms' sigma_A expectation T_h = D_s^2 |F_c|^2 + eps Sigma_s with variance
  (eps Sigma_s)^2 + 2 D_s^2 |F_c|^2 eps Sigma_s, (D_s, Sigma_s) refitted on the free set
  after the atom step;

then a_g = Sum w y R / Sum w R^2 with w = 1 / (v + var R) over the group's observations
with a reference, and log k_g += log a_g (clipped to +-1 per update). With
`scale_group_prior_sd` = tau > 0, log k_g ~ N(0, tau^2) a priori: the updated estimate
m_g = log k_g + log a_g, of variance s_g^2 = 1 / (a_g^2 Sum w R^2), is replaced by its
posterior mean m_g tau^2 / (tau^2 + s_g^2). The observations are divided by the current
k_g, so m_g is an estimate from all the data and the shrinkage does not compound over
updates. lambda = 0 is
scaling from redundancy alone, so that run is merge-then-refine on the same network and
schedule; lambda = 1 adds the atoms at their own precision. Free reflections never
enter T, so they take no part in setting any k_g through the atoms.

The network is trained on its own ELBO as in the parent (no atom prior); the scale
correction is the only path from the atoms to integration.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import torch

from integrator.model.scaling.atom_refinement import fit_sigma_a, refine_atoms
from integrator.model.scaling.svae_pixel_collapsed_refinement import SVAEPixelCollapsedRefinementIntegrator

logger = logging.getLogger(__name__)


class SVAEPixelScaleFeedbackIntegrator(SVAEPixelCollapsedRefinementIntegrator):
    """Per-group scale k_g, estimated at epoch ends from mates and (lambda > 0) the refined atoms."""

    def __init__(self, cfg, loss, encoders, surrogates):
        super().__init__(cfg, loss, encoders, surrogates)
        n = int(cfg.n_scale_groups)
        if n <= 0:
            raise ValueError("svae_pixel_scale_feedback needs n_scale_groups > 0 (and the loader's "
                             "extra_columns to carry `scale_group`)")
        self.n_scale_groups = n
        self.scale_feedback_weight = float(cfg.scale_feedback_weight)
        if self.scale_feedback_weight < 0:
            raise ValueError("scale_feedback_weight must be non-negative")
        self.scale_group_start_epoch = int(cfg.scale_group_start_epoch)
        self.scale_group_every = max(int(cfg.scale_group_every), 1)
        self.scale_group_min_obs = int(cfg.scale_group_min_obs)
        self.scale_group_prior_sd = float(getattr(cfg, "scale_group_prior_sd", 0.0))
        if self.scale_group_prior_sd < 0:
            raise ValueError("scale_group_prior_sd must be non-negative")
        self.register_buffer("group_log_scale", torch.zeros(n))
        # the atoms' reference per row of their reflection list, set after each atom step
        self._atom_ref: dict[str, np.ndarray] | None = None
        self._asu_row: np.ndarray | None = None
        self.scale_history: list[dict] = []

    # -- the scale --------------------------------------------------------

    def _get_scale(self, metadata: dict, device: torch.device):
        base = super()._get_scale(metadata, device)
        if "scale_group" not in metadata:
            raise KeyError("svae_pixel_scale_feedback: batch metadata has no `scale_group`; add it to the "
                           "loader's extra_columns")
        g = metadata["scale_group"].to(device).reshape(-1).round().long().clamp(0, self.n_scale_groups - 1)
        return base * torch.exp(self.group_log_scale.to(device)[g])

    # -- the atoms' reference ---------------------------------------------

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
            with torch.no_grad():
                fc = self.model_atoms.f_sq().clamp_min(0).sqrt()[data.rows]
            d_s, sig_s = fit_sigma_a(data, fc, data.free)
        finally:
            self.train(was_training)
        with torch.no_grad():
            self._fsq_epoch = self.model_atoms.f_sq().detach()
            n_rows = int(self._fsq_epoch.numel())
            a2 = (d_s[data.shell] ** 2 * fc**2).double().cpu().numpy()
            es = (data.eps * sig_s[data.shell]).double().cpu().numpy()
            var = es**2 + 2.0 * a2 * es
            var = np.where(data.centric.cpu().numpy(), 2.0 * var, var)
            rows = data.rows.cpu().numpy()
            ref = {"T": np.full(n_rows, np.nan), "var": np.full(n_rows, np.nan),
                   "work": np.zeros(n_rows, dtype=bool)}
            ref["T"][rows], ref["var"][rows] = a2 + es, var
            ref["work"][rows] = ~data.free.cpu().numpy()
        self._atom_ref = ref
        return hist

    def _asu_to_row(self, data_dir) -> np.ndarray:
        if self._asu_row is None:
            from integrator.cli.utils.merged_mtz_writer import _load_asu_hkl

            hkl = _load_asu_hkl(Path(data_dir) / "asu_id_to_hkl.pt")
            asf = self.model_atoms.asf
            h = torch.as_tensor(hkl, dtype=torch.long, device=asf.hkl_table.device)
            self._asu_row = asf.lookup(h[:, 0], h[:, 1], h[:, 2]).cpu().numpy()
        return self._asu_row

    # -- the group scale update -------------------------------------------

    @torch.no_grad()
    def update_group_scales(self, loader, data_dir) -> dict:
        from integrator.cli.utils.merged_rb import collect_observations, merge

        device = self.alpha_buffer.device
        was_training = self.training
        try:
            self.finalize_merge(loader)
            obs, x_model = collect_observations(self, loader, device)
            res = merge(obs, len(x_model), x_model, device=str(device), return_obs=True)
        finally:
            self.train(was_training)
        t = res.obs_table
        stats = group_scale_step(
            y=t["y"], v=t["v"], asu=t["asu_id"].astype(np.int64),
            group=np.rint(t["scale_group"]).astype(np.int64), n_groups=self.n_scale_groups,
            asu_row=self._asu_to_row(data_dir), atom_ref=self._atom_ref,
            weight=self.scale_feedback_weight, min_obs=self.scale_group_min_obs,
        )
        log_k = shrink_log_scale(self.group_log_scale.double().cpu().numpy(), stats.pop("log_a"),
                                 stats.pop("var_log_a"), self.scale_group_prior_sd)
        log_k -= log_k.mean()
        self.group_log_scale.copy_(torch.as_tensor(log_k, dtype=self.group_log_scale.dtype))
        if "true_group_scale" in t:
            # error of the model's whole per-observation scale against the truth, the
            # overall level removed (a gauge): the group scale is what the data set lacks
            g = np.rint(t["scale_group"]).astype(np.int64)
            truth = np.log(np.bincount(g, np.asarray(t["true_group_scale"], float), self.n_scale_groups)
                           / np.maximum(np.bincount(g, minlength=self.n_scale_groups), 1))
            seen = np.bincount(g, minlength=self.n_scale_groups) > 0
            err = log_k[seen] - truth[seen]
            stats["group_scale_rms_err"] = float((err - err.mean()).std())
            stats["group_scale_corr"] = float(np.corrcoef(log_k[seen], truth[seen])[0, 1])
        return stats

    def on_train_epoch_end(self) -> None:
        super().on_train_epoch_end()
        trainer = getattr(self, "_trainer", None)
        if trainer is None:
            return
        epoch = int(self.current_epoch)
        if epoch < self.scale_group_start_epoch or (epoch - self.scale_group_start_epoch) % self.scale_group_every:
            return
        dm = self._dm()
        stats = self.update_group_scales(dm.predict_dataloader(grouped=True), dm.data_dir)
        row = {"epoch": epoch, **stats}
        self.scale_history.append(row)
        logger.info("group scales: %s", row)
        for k, v in stats.items():
            if isinstance(v, (int, float)):
                self.log(f"scale_groups/{k}", float(v), on_epoch=True)


def group_scale_step(y, v, asu, group, n_groups, asu_row, atom_ref, weight, min_obs, clip=1.0) -> dict:
    """One weighted-least-squares update of the group scales (module docstring); returns log a_g and counts."""
    y, v = np.asarray(y, float), np.maximum(np.asarray(v, float), 1e-12)
    n_hkl = int(asu.max()) + 1
    w_h = np.bincount(asu, 1.0 / v, n_hkl)
    s_h = np.bincount(asu, y / v, n_hkl)
    p_m = np.maximum(w_h[asu] - 1.0 / v, 0.0)
    p_m = np.where(p_m > 1e-12 * w_h[asu], p_m, 0.0)
    x_m = np.where(p_m > 0, (s_h[asu] - y / v) / np.where(p_m > 0, p_m, 1.0), 0.0)
    p_a = np.zeros_like(y)
    t_a = np.zeros_like(y)
    if weight > 0 and atom_ref is not None:
        row = asu_row[asu]
        ok = row >= 0
        T = np.full_like(y, np.nan)
        var = np.full_like(y, np.nan)
        work = np.zeros_like(y, dtype=bool)
        T[ok], var[ok], work[ok] = atom_ref["T"][row[ok]], atom_ref["var"][row[ok]], atom_ref["work"][row[ok]]
        use = work & np.isfinite(T) & np.isfinite(var) & (var > 0)
        p_a[use] = weight / var[use]
        t_a[use] = T[use]
    p = p_m + p_a
    has = p > 0
    R = np.where(has, (p_m * x_m + p_a * t_a) / np.where(has, p, 1.0), 0.0)
    valid = has & (R > 0)
    w = np.where(valid, 1.0 / (v + 1.0 / np.where(has, p, 1.0)), 0.0)
    num = np.bincount(group, w * y * R, n_groups)
    den = np.bincount(group, w * R * R, n_groups)
    cnt = np.bincount(group, valid.astype(float), n_groups)
    upd = (cnt >= min_obs) & (den > 0) & (num > 0)
    log_a = np.zeros(n_groups)
    log_a[upd] = np.clip(np.log(num[upd] / den[upd]), -clip, clip)
    var_log_a = np.full(n_groups, np.inf)
    var_log_a[upd] = 1.0 / (den[upd] * np.exp(2.0 * log_a[upd]))
    return {"log_a": log_a, "var_log_a": var_log_a, "groups_updated": int(upd.sum()),
            "frac_obs_with_mates": float((p_m > 0).mean()), "frac_obs_with_atoms": float((p_a > 0).mean()),
            "rms_log_a": float(log_a[upd].std()) if upd.any() else 0.0}


def shrink_log_scale(log_k, log_a, var_log_a, prior_sd) -> np.ndarray:
    """log k + log a, replaced for updated groups by its posterior mean under log k ~ N(0, prior_sd^2)."""
    m = np.asarray(log_k, float) + np.asarray(log_a, float)
    if prior_sd <= 0:
        return m
    v = np.asarray(var_log_a, float)
    upd = np.isfinite(v)
    out = m.copy()
    out[upd] = m[upd] * prior_sd**2 / (prior_sd**2 + v[upd])
    return out
