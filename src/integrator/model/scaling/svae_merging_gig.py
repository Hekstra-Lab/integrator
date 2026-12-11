"""`svae_merging_bg_gate` with a per-observation Gamma random effect and a GIG merge.

The generative model is `hierarchical_svae`'s, on this model's responsibility,
scale and conjugate background:

    I_h        ~ Gamma(alpha_h, alpha_h tau_h)          Wilson (alpha_h = 1, 1/2 centric)
    J_i | I_h  ~ Gamma(nu, nu / I_h)                    E[J_i] = I_h, Var = I_h^2 / nu
    c_ip       ~ Poisson(s_i J_i p_ip + b_i)

Integrating J_i out leaves each observation's signal count with variance
`mu_i + mu_i^2 / nu`, `mu_i = s_i I_h sum_p p_ip`: the Poisson term plus an
error-model floor with fractional error `1 / sqrt(nu)`. In `svae_merging` the
weight of an observation in I_h, and so in the scale's gradient, grows without
bound with its exposure; here it saturates near `nu`. On hewl_1118 the same
scale fitted to J with a 10% error term reached mean anomalous peak 8.35, and
trained on pixels without one 6.29-7.06.

Mean-field q(I_h) prod_i q(J_i). With S_i = sum_p r_p c_p the signal counts of
the parent's responsibility and E_i = s_i sum_p p_p m_p the exposure, the
fixed point is

    q(J_i) = Gamma(nu + S_i, nu E[1/I_h] + E_i),
    q(I_h) = GIG(p = alpha_h - nu N_h, a = 2 alpha_h tau_h, b = 2 nu sum_i E[J_i]),

iterated `cavi_iters` times from E[1/I_h] = alpha_h tau_h, with gradients.
The intensity ELBO is, per observation and per reflection,

    J-block = nu log nu - lgamma nu + lgamma a_i + a_i + (nu - a_i) psi(a_i) - nu log b_i,
    I-block = log 2 K_p(sqrt(a b)) - (p / 2) log(a / b) + alpha_h log(alpha_h tau_h) - lgamma alpha_h,

in which E[log I_h] and E[I_h] cancel exactly and the E[1/I_h] coefficient is
zero at the returned (b_i, b_h) pair. Both blocks were re-derived on
2026-12-11 and `gig.py`'s E[1/I], log-partition and order derivative checked
against mpmath; `tests/test_gig.py` pins them. `gig_moments`' E[I] is not used:
it takes K_{p+1}/K_p by a recurrence that cancels catastrophically at the
|p| = nu N_h the merge reaches (17% off at p = -1999).

nu is one learned scalar, nu = exp(log_nu) clamped to [nu_min, nu_max],
starting at nu_init = 50 (a 14% per-observation error). The reconstruction
draws J_i from q(J_i). `finalize_merge` moment-matches each reflection's GIG
to a Gamma (`gig_mean_var`) for the merged writer and the rb export.

Options of the parent whose terms read the Poisson-Gamma q(I_h), or that
change the merge this class replaces, are refused.
"""

import math
from typing import Any, Literal

import torch
import torch.nn as nn
from torch import Tensor
from torch.distributions import Gamma

from integrator.model.distributions.gig import (
    gig_intensity_elbo,
    gig_mean_var,
    gig_moments,
)
from integrator.model.integrators.base_integrator import _log_loss
from integrator.model.integrators.hierarchical_integrator import (
    _add_group_outputs,
)
from integrator.model.integrators.integrator_utils import (
    IntegratorBaseOutputs,
    _assemble_outputs,
)
from integrator.model.scaling.conjugate_merging import _scatter_sum_compact
from integrator.model.scaling.svae_merging_bg_gate import (
    SVAEMergingBgGateIntegrator,
)

_UNSUPPORTED = (
    "gate_em_iters",
    "merge_error_model",
    "merge_dump_terms",
    "wilson_prior_per_obs",
    "consistency_weight",
    "centric_anchor_weight",
    "double_wilson_weight",
)


class SVAEMergingGIGIntegrator(SVAEMergingBgGateIntegrator):
    """`svae_merging_bg_gate` with a Gamma random effect per observation; see the module docstring."""

    nu_init = 50.0
    nu_min = 1.0
    nu_max = 1.0e4
    cavi_iters = 5

    def __init__(self, cfg, loss, encoders, surrogates):
        set_keys = [k for k in _UNSUPPORTED if getattr(cfg, k, None)]
        if set_keys:
            raise ValueError(
                f"svae_merging_gig does not support {', '.join(set_keys)}: each reads "
                "or replaces the Poisson-Gamma merge this class does not have"
            )
        super().__init__(cfg, loss, encoders, surrogates)
        self.log_nu = nn.Parameter(torch.tensor(math.log(self.nu_init)))

    def nu(self) -> Tensor:
        return self.log_nu.exp().clamp(self.nu_min, self.nu_max)

    def _row_alpha(self, tau_h: Tensor, inverse: Tensor, metadata: dict) -> Tensor:
        """Wilson shape per reflection row: alpha_W, halved for centric rows."""
        alpha = torch.full_like(tau_h, float(self.alpha_W))
        if self.wilson_centric_prior and "centric" in metadata:
            centric = torch.zeros(tau_h.shape[0], dtype=torch.bool, device=tau_h.device)
            centric[inverse] = metadata["centric"].bool().to(tau_h.device)
            alpha = torch.where(centric, alpha * 0.5, alpha)
        return alpha

    def _gig_merge(self, r: Tensor, counts: Tensor, mask: Tensor, scale: Tensor, profile_mean: Tensor,
                   tau_h: Tensor, alpha_row: Tensor, inverse: Tensor, asu_ids: Tensor) -> dict[str, Tensor]:
        """The two-level fixed point and its ELBO blocks; see the module docstring."""
        b = counts.shape[0]
        m = mask.reshape(b, -1).float()
        c = counts.clamp(min=0).reshape(b, -1).float() * m
        sig = (r.reshape(b, -1) * c).sum(-1)
        expo = scale.reshape(-1) * (profile_mean.reshape(b, -1) * m).sum(-1)
        nu = self.nu()
        n_h, _, _ = _scatter_sum_compact(torch.ones_like(sig), asu_ids)
        rate0 = (alpha_row * tau_h).clamp(min=1e-30)
        p_h = alpha_row - nu * n_h
        a_h = 2.0 * rate0
        a_i = nu + sig
        e_inv = rate0
        b_i = b_h = None
        for _ in range(self.cavi_iters):
            b_i = (nu * e_inv[inverse] + expo).clamp(min=1e-12)
            ej_sum, _, _ = _scatter_sum_compact(a_i / b_i, asu_ids)
            b_h = (2.0 * nu * ej_sum).clamp(min=1e-12)
            _, e_inv = gig_moments(p_h, a_h, b_h)
        i_block = (gig_intensity_elbo(p_h, a_h, b_h) + alpha_row * rate0.log()
                   - torch.lgamma(alpha_row))
        log_b = b_i.log()
        j_block = (nu * nu.log() - torch.lgamma(nu) + torch.lgamma(a_i) + a_i
                   + (nu - a_i) * torch.digamma(a_i) - nu * log_b)
        return {"a_i": a_i, "b_i": b_i, "p_h": p_h, "a_h": a_h, "b_h": b_h,
                "i_block": i_block, "j_block": j_block}

    def _merge_inputs(self, counts, shoebox, mask, metadata, mc_samples):
        """Encoders, profile, scale and the parent's responsibility merge for one batch."""
        b = shoebox.shape[0]
        device = shoebox.device
        sr = (shoebox * mask).reshape(b, 1, *self.shoebox_shape)
        x_k_i = self.encoders["k_i"](sr)
        qp = self.surrogates["qp"](self.encoders["profile"](sr), mc_samples=mc_samples,
                                   metadata=metadata, mask=mask)
        profile_mean, profile_logits, _ = self._profile_terms(qp, b, device)
        scale = self._get_scale(metadata, device)
        asu_ids = metadata["asu_id"].long().to(device)
        d_obs = metadata["d"].to(device).float()
        group_labels = metadata["group_label"].long().to(device) if "group_label" in metadata else None
        _, _, _, inverse, unique, tau_h, qbg, r = self._responsibility_merge(
            profile_logits, self._gate(x_k_i), counts, scale, profile_mean, mask, asu_ids, d_obs,
            group_labels,
            metadata["wavelength"].to(device).float() if "wavelength" in metadata else None,
            bg_pin=self._get_bg_pin(metadata, device),
        )
        alpha_row = self._row_alpha(tau_h, inverse, metadata)
        g = self._gig_merge(r, counts, mask, scale, profile_mean, tau_h, alpha_row, inverse, asu_ids)
        return qp, profile_mean, scale, asu_ids, inverse, unique, tau_h, qbg, r, g

    def _forward_impl(self, counts: Tensor, shoebox: Tensor, mask: Tensor, metadata: dict) -> dict[str, Any]:
        counts = torch.clamp(counts, min=0)
        b = shoebox.shape[0]
        device = shoebox.device
        qp, _, scale, asu_ids, inverse, unique, tau_h, qbg, r, g = self._merge_inputs(
            counts, shoebox, mask, metadata, self.mc_samples)
        qj = Gamma(g["a_i"].clamp(min=1e-6), g["b_i"].clamp(min=1e-12))
        zj = qj.rsample([self.mc_samples]).clamp(min=1e-10)  # (S, B)
        zj_scaled = (self._rate_scale(scale, zj.shape[0]) * zj).unsqueeze(-1).permute(1, 0, 2)
        zbg = qbg.rsample([self.mc_samples]).unsqueeze(-1).permute(1, 0, 2)
        _, _, zp = self._profile_terms(qp, b, device)
        rate = zj_scaled * zp + zbg
        if "is_coset" in metadata:
            coset = metadata["is_coset"].bool().view(-1, 1, 1)
            rate = torch.where(coset, zbg, rate)
        out = IntegratorBaseOutputs(rates=rate, counts=counts, mask=mask, qbg=qbg, qp=qp, qi=qj, zp=zp,
                                    zbg=zbg, metadata=metadata)
        out = _assemble_outputs(out)
        out["asu_id"] = asu_ids
        if "group_label" in metadata:
            _add_group_outputs(out, metadata, self.loss)
        return {"forward_out": out, "qp": qp, "qi": qj, "qbg": qbg, "tau_h": tau_h, "inverse": inverse,
                "unique_hkls": unique, "scale": scale, "responsibility": r, **g}

    def _step(self, batch, step: Literal["train", "val"]):
        counts, shoebox, mask, metadata = batch
        outputs = self(counts, shoebox, mask, metadata)
        forward_out = outputs["forward_out"]
        loss_dict = self.loss(rate=forward_out["rates"], counts=forward_out["counts"], qp=outputs["qp"],
                              qi=outputs["qi"], qbg=outputs["qbg"], mask=forward_out["mask"],
                              group_labels=metadata["group_label"].long(), metadata=metadata)
        b = counts.shape[0]
        nelbo_i = -(outputs["j_block"].sum() + outputs["i_block"].sum()) / b * self.merge_kl_weight
        total_loss = loss_dict["loss"] + nelbo_i
        smooth = self._profile_basis_penalty()
        if smooth.requires_grad or float(smooth) != 0.0:
            total_loss = total_loss + smooth
        _log_loss(self, kl=loss_dict["kl_mean"] + nelbo_i, nll=loss_dict["neg_ll_mean"],
                  total_loss=total_loss, step=step,
                  kl_components={"kl_prf": loss_dict["kl_prf_mean"], "kl_bg": loss_dict["kl_bg_mean"],
                                 "kl_i_gig": nelbo_i.detach()})
        with torch.no_grad():
            nu = self.nu()
            self.log(f"{step} nu", nu, on_epoch=True)
            self.log(f"{step} nu_cv", nu.rsqrt(), on_epoch=True)
            self.log(f"{step} J_mean", (outputs["a_i"] / outputs["b_i"]).mean(), on_epoch=True)
        if step == "train":
            self._collect_scatters(outputs, metadata, mask, counts)
        return {"loss": total_loss, "forward_out": forward_out,
                "loss_components": {"loss": total_loss.detach(), "nll": loss_dict["neg_ll_mean"].detach(),
                                    "kl": (loss_dict["kl_mean"] + nelbo_i).detach(),
                                    "kl_prf": loss_dict["kl_prf_mean"].detach(),
                                    "kl_i": nelbo_i.detach(), "kl_bg": loss_dict["kl_bg_mean"].detach()}}

    @torch.no_grad()
    def finalize_merge(self, dataloader) -> None:
        """Each reflection's GIG over the full dataset, moment-matched to a Gamma in the merge buffers.

        Needs complete reflection groups per batch, as the parent does.
        """
        self.eval()
        device = self.alpha_buffer.device
        seen = torch.zeros(self.n_hkl, dtype=torch.bool, device=device)
        self.alpha_buffer.fill_(self.alpha_W)
        self.beta_buffer.fill_(1.0)
        for batch in dataloader:
            counts, shoebox, mask, metadata = batch
            counts, shoebox, mask = counts.to(device), shoebox.to(device), mask.to(device)
            *_, unique, _, _, _, g = self._merge_inputs(counts.clamp(min=0), shoebox, mask, metadata, 1)
            if bool(seen[unique].any()):
                raise RuntimeError(
                    "finalize_merge requires a grouped (group_by_asu_id) loader so each HKL is "
                    "complete in one batch; found an HKL spanning batches."
                )
            mean, var = gig_mean_var(g["p_h"], g["a_h"], g["b_h"])
            var = var.clamp(min=1e-12 * mean.pow(2).clamp(min=1e-30))
            self.alpha_buffer[unique] = (mean.pow(2) / var).clamp(min=1e-6)
            self.beta_buffer[unique] = (mean / var).clamp(min=1e-12)
            seen[unique] = True
        self.buffer_seen.copy_(seen)
