"""`svae_merging` with the anomalous difference as an empirical-Bayes latent.

Ported from the `amortized-merging` branch at `5aab1f0e` (22 Jun 2026), the
commit checked out eleven minutes before the first `delta_mode: eb` run on 9b7c
(job 24148998). Those runs are the "anomalous" curve of the 15 June slides,
which put IOD 204 at about 34 sigma against DIALS's 32.7; their checkpoints and
scoring did not survive the netscratch purge, so this port is how that number
gets measured again. Only the `eb` branch of June's `delta_mode` is ported: the
free `head` branch decayed over training and no slide result came from it.

Each Friedel pair is written in a common-mode / difference coordinate,

    I(+) = I0 (1 + delta),    I(-) = I0 (1 - delta),

and the Wilson prior acts on `I0` alone, which is merged on the Friedel-POOLED
id (`nonanom_id`). A Wilson KL on each mate separately pulls both towards the
same `1/tau_h`, which shrinks the Bijvoet difference; on `I0` it cannot touch
the difference at all.

`I0` is the parent's conjugate responsibility merge, unchanged except that it
groups by `nonanom_id` instead of `asu_id`. `delta` has no network of its own.
Splitting the same per-observation signal counts `S_i = sum_p r c` and
exposures `E_i = s_i sum_p prf` by Friedel sign gives per-mate Gammas,

    a(+-) = alpha_W/2 + sum_{i in +-} S_i,   b(+-) = tau_h/2 + sum_{i in +-} E_i,

whose means `m(+-)` give `delta_hat = (m+ - m-)/(m+ + m-)` and, by the delta
method, its variance

    v_h = 4 m+^2 m-^2 / (m+ + m-)^4 * (1/a+ + 1/a-).

The posterior is the precision-weighted shrink of slide 16,

    w = sigma^2 / (sigma^2 + v_h),
    q(delta) = N(w delta_hat, sigma^2 v_h / (sigma^2 + v_h)),

with `sigma^2` estimated by the method of moments, `mean(delta_hat^2 - v_h)`
over acentric pairs, and carried as a detached EMA buffer. It is not learned:
learning it through the ELBO drives it to zero, which shrinks every difference
away. Centric pairs are pinned to `delta = 0`.

`finalize_merge` moment-matches each pair's `(I0, delta)` into two per-mate
Gamma posteriors keyed on the Friedel-separate `asu_id`, so the merged MTZ
writer is the one every other merging model uses.

Port notes. June merged on `miller_idx_friedelized` /
`miller_idx_unfriedelized`; those are `nonanom_id` / `asu_id` here, and
`metadata_aliased.pt` carries June's own columns under these names. June's
`_extra_loss_terms` hook added nothing to the loss in `eb` mode and only logged
`abs_delta` and `sigma_delta`; `_step` logs the same two quantities here.
The parent's diagnostic options (`gate_em_iters`, `bg_from_metadata`,
`profile_pin_path`, `responsibility_per_pixel`, `wilson_prior_per_obs`,
`merge_error_model`, `merge_dump_terms`) did not exist in June and are refused
rather than silently half-applied.
"""

from typing import Any, Literal

import torch
from torch import Tensor
from torch.distributions import Gamma, Normal

from integrator.model.integrators.hierarchical_integrator import (
    _add_group_outputs,
)
from integrator.model.integrators.integrator_utils import (
    IntegratorBaseOutputs,
    _assemble_outputs,
)
from integrator.model.scaling.svae_merging import SVAEMergingIntegrator

_DELTA_CLAMP = 0.95  # keeps 1 +/- delta strictly positive

# parent options June's model did not have; each changes the merge or the
# export in a way the (I0, delta) split below does not account for
_UNSUPPORTED = (
    "gate_em_iters",
    "bg_from_metadata",
    "profile_pin_path",
    "responsibility_per_pixel",
    "wilson_prior_per_obs",
    "merge_error_model",
    "merge_dump_terms",
)

_REQUIRED_METADATA = ("asu_id", "nonanom_id", "friedel_plus", "centric")


class SVAEDifferenceMergingIntegrator(SVAEMergingIntegrator):
    """`SVAEMergingIntegrator` with an empirical-Bayes anomalous difference.

    See the module docstring. Needs `nonanom_id`, `friedel_plus` and `centric`
    in the metadata and a loader grouped by `nonanom_id`, so that both mates of
    a pair are in one batch.
    """

    def __init__(self, cfg, loss, encoders, surrogates, optimizer=None):
        super().__init__(cfg, loss, encoders, surrogates)
        # The merging classes do not take `optimizer`, so the factory never
        # passes it and BaseIntegrator falls back to OptimizerConfig()'s
        # defaults: a merging config's `optimizer:` block is ignored. June's
        # constructor took it, and run 24185754 trained at lr 0.002, so it is
        # accepted here and applied as BaseIntegrator would have.
        if optimizer is not None:
            self._apply_optimizer_cfg(optimizer)
        set_keys = [k for k in _UNSUPPORTED if getattr(cfg, k, None)]
        if set_keys:
            raise ValueError(
                "svae_difference_merging does not support "
                f"{', '.join(set_keys)}; these are svae_merging diagnostics "
                "that June's model did not have."
            )
        sigma0 = float(getattr(cfg, "sigma_delta_init", 0.05))
        self.sigma_delta_ema = float(getattr(cfg, "sigma_delta_ema", 0.99))
        # persistent: the finalize pass and the export read the value training
        # reached, so it has to travel with the checkpoint
        self.register_buffer(
            "sigma_delta_sq", torch.tensor(sigma0**2), persistent=True
        )
        self._delta_logs: dict[str, Tensor] = {}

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

    @staticmethod
    def _check_metadata(metadata: dict) -> None:
        missing = [k for k in _REQUIRED_METADATA if k not in metadata]
        if missing:
            raise KeyError(
                f"svae_difference_merging needs {missing} in metadata; point "
                "the loader's reference at a file that carries them "
                "(hewl_9b7c/scaling_dataset/metadata_aliased.pt does)."
            )

    def _eb_delta(
        self,
        sig_counts: Tensor,
        exposure: Tensor,
        tau_pooled: Tensor,
        inverse0: Tensor,
        n_pooled: int,
        plus: Tensor,
        centric_pooled: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Closed-form precision-weighted empirical-Bayes `q(delta)`.

        Returns `(mu_delta, sd_delta, sigma_delta)` per pooled id. Updates the
        `sigma_delta_sq` EMA only in training mode.
        """
        device = sig_counts.device
        eps = 1e-6

        def scatter(vals: Tensor, sel: Tensor) -> Tensor:
            out = torch.zeros(n_pooled, device=device, dtype=vals.dtype)
            return out.scatter_add(0, inverse0[sel], vals[sel])

        a_plus = 0.5 * self.alpha_W + scatter(sig_counts, plus)
        a_minus = 0.5 * self.alpha_W + scatter(sig_counts, ~plus)
        b_plus = 0.5 * tau_pooled + scatter(exposure, plus) + eps
        b_minus = 0.5 * tau_pooled + scatter(exposure, ~plus) + eps
        m_plus = a_plus / b_plus
        m_minus = a_minus / b_minus
        tot = (m_plus + m_minus).clamp(min=eps)
        delta_hat = (m_plus - m_minus) / tot
        v_h = (
            4.0
            * m_plus.pow(2)
            * m_minus.pow(2)
            / tot.pow(4)
            * (1.0 / a_plus.clamp(min=eps) + 1.0 / a_minus.clamp(min=eps))
        )

        acentric = ~centric_pooled
        with torch.no_grad():
            if self.training and bool(acentric.any()):
                s2 = (
                    (delta_hat[acentric].pow(2) - v_h[acentric])
                    .mean()
                    .clamp(min=1e-8)
                )
                self.sigma_delta_sq.mul_(self.sigma_delta_ema).add_(
                    (1.0 - self.sigma_delta_ema) * s2
                )
            sig2 = self.sigma_delta_sq.clamp(min=1e-8)

        w = sig2 / (sig2 + v_h.clamp(min=eps))
        mu_delta = (w * delta_hat).clamp(-_DELTA_CLAMP, _DELTA_CLAMP)
        sd_delta = (sig2 * v_h / (sig2 + v_h)).clamp(min=1e-12).sqrt() + eps

        mu_delta = torch.where(centric_pooled, torch.zeros_like(mu_delta), mu_delta)
        sd_delta = torch.where(
            centric_pooled, torch.full_like(sd_delta, eps), sd_delta
        )
        return mu_delta, sd_delta, sig2.sqrt().expand(n_pooled)

    @staticmethod
    def _pooled_flags(
        metadata: dict, inverse0: Tensor, n_pooled: int, device
    ) -> tuple[Tensor, Tensor]:
        """`(plus per observation, centric per pooled id)`."""
        plus = metadata["friedel_plus"].bool().to(device)
        centric_obs = metadata["centric"].bool().to(device)
        centric_pooled = torch.zeros(n_pooled, dtype=torch.bool, device=device)
        centric_pooled[inverse0[centric_obs]] = True
        return plus, centric_pooled

    def _common_mode(
        self,
        qp,
        x_k_i: Tensor,
        counts: Tensor,
        mask: Tensor,
        scale: Tensor,
        metadata: dict,
        device,
    ):
        """The parent's responsibility merge on the Friedel-pooled id.

        Returns the parent's outputs plus the per-observation signal counts and
        exposures the difference is read from.
        """
        b = counts.shape[0]
        profile_mean, profile_logits, _ = self._profile_terms(qp, b, device)
        pooled = metadata["nonanom_id"].long().to(device)
        d_obs = metadata["d"].to(device).float()
        group_labels = (
            metadata["group_label"].long().to(device)
            if "group_label" in metadata
            else None
        )
        qi0, alpha0, beta0, inverse0, unique0, tau0, qbg, r = (
            self._responsibility_merge(
                profile_logits,
                self._gate(x_k_i),
                counts,
                scale,
                profile_mean,
                mask,
                pooled,
                d_obs,
                group_labels,
            )
        )
        m = mask.reshape(b, -1).float()
        c = counts.clamp(min=0).reshape(b, -1).float() * m
        sig_counts = (r * c).sum(dim=-1)
        exposure = scale * (profile_mean * m).sum(dim=-1)
        return (
            qi0, alpha0, beta0, inverse0, unique0, tau0, qbg, sig_counts,
            exposure,
        )

    def _forward_impl(
        self,
        counts: Tensor,
        shoebox: Tensor,
        mask: Tensor,
        metadata: dict,
    ) -> dict[str, Any]:
        self._check_metadata(metadata)
        counts = torch.clamp(counts, min=0)
        b = shoebox.shape[0]
        device = shoebox.device
        sr = (shoebox * mask).reshape(b, 1, *self.shoebox_shape)

        x_profile = self.encoders["profile"](sr)
        x_k_i = self.encoders["k_i"](sr)
        qp = self.surrogates["qp"](
            x_profile, mc_samples=self.mc_samples, metadata=metadata, mask=mask
        )
        scale = self._get_scale(metadata, device)
        asu_ids = metadata["asu_id"].long().to(device)

        (
            qi0_h, alpha0, beta0, inverse0, unique0, tau0, qbg, sig_counts,
            exposure,
        ) = self._common_mode(qp, x_k_i, counts, mask, scale, metadata, device)
        n_pooled = unique0.shape[0]
        plus, centric_pooled = self._pooled_flags(
            metadata, inverse0, n_pooled, device
        )
        mu_delta, sd_delta, sigma_delta = self._eb_delta(
            sig_counts, exposure, tau0, inverse0, n_pooled, plus, centric_pooled
        )

        zI0_h = qi0_h.rsample([self.mc_samples]).clamp(min=1e-10)
        z_delta_h = Normal(mu_delta, sd_delta).rsample([self.mc_samples])
        z_delta_h = torch.where(
            centric_pooled.unsqueeze(0),
            torch.zeros_like(z_delta_h),
            z_delta_h.clamp(-_DELTA_CLAMP, _DELTA_CLAMP),
        )
        sign = torch.where(plus, 1.0, -1.0)
        zI_mate = (
            zI0_h[:, inverse0] * (1.0 + sign.unsqueeze(0) * z_delta_h[:, inverse0])
        ).clamp(min=1e-10)
        zI_scaled = (scale.unsqueeze(0) * zI_mate).unsqueeze(-1).permute(1, 0, 2)
        zbg = qbg.rsample([self.mc_samples]).unsqueeze(-1).permute(1, 0, 2)
        _, _, zp = self._profile_terms(qp, b, device)
        rate = zI_scaled * zp + zbg
        if "is_coset" in metadata:
            coset = metadata["is_coset"].bool().view(-1, 1, 1)
            rate = torch.where(coset, zbg, rate)

        # per-observation mate posterior: mean E[I0](1 +/- mu_delta), shape from I0
        mean_obs = (
            (alpha0 / beta0.clamp(min=1e-12))[inverse0]
            * (1.0 + sign * mu_delta[inverse0])
        ).clamp(min=1e-10)
        alpha_obs = alpha0[inverse0].clamp(min=1e-6)
        qi = Gamma(alpha_obs, (alpha_obs / mean_obs).clamp(min=1e-12))

        out = IntegratorBaseOutputs(
            rates=rate,
            counts=counts,
            mask=mask,
            qbg=qbg,
            qp=qp,
            qi=qi,
            zp=zp,
            zbg=zbg,
            metadata=metadata,
        )
        out = _assemble_outputs(out)
        out["asu_id"] = asu_ids
        if "group_label" in metadata:
            _add_group_outputs(out, metadata, self.loss)

        acentric = ~centric_pooled
        if bool(acentric.any()):
            self._delta_logs = {
                "abs_delta": mu_delta[acentric].abs().mean().detach(),
                "sigma_delta": sigma_delta[acentric].mean().detach(),
            }

        # qi_h, tau_h, inverse and unique_hkls are the COMMON MODE, so the
        # parent's Wilson KL in `_step` acts on I0 only
        return {
            "forward_out": out,
            "qp": qp,
            "qi": qi,
            "qbg": qbg,
            "qi_h": qi0_h,
            "alpha_h": alpha0,
            "beta_h": beta0,
            "tau_h": tau0,
            "inverse": inverse0,
            "unique_hkls": unique0,
            "scale": scale,
            "mu_delta": mu_delta,
            "sd_delta": sd_delta,
            "sigma_delta": sigma_delta,
            "centric_pooled": centric_pooled,
        }

    def _step(self, batch, step: Literal["train", "val"]):
        result = super()._step(batch, step)
        for name, value in self._delta_logs.items():
            self.log(f"{step} {name}", value, on_step=False, on_epoch=True)
        return result

    def _write_mate_buffers(
        self,
        alpha0: Tensor,
        beta0: Tensor,
        mu_delta: Tensor,
        sd_delta: Tensor,
        inverse0: Tensor,
        n_pooled: int,
        plus: Tensor,
        centric_pooled: Tensor,
        asu_ids: Tensor,
        seen: Tensor,
    ) -> None:
        """Moment-match each pair's `(I0, delta)` into per-mate Gamma buffers.

        A centric pair's two observations share one `asu_id`, so it is written
        once with `delta = 0`.
        """
        device = asu_ids.device
        uf_plus = torch.full((n_pooled,), -1, dtype=torch.long, device=device)
        uf_minus = torch.full_like(uf_plus, -1)
        uf_plus[inverse0[plus]] = asu_ids[plus]
        uf_minus[inverse0[~plus]] = asu_ids[~plus]
        uf_centric = torch.maximum(uf_plus, uf_minus)
        acentric = ~centric_pooled

        mean0 = (alpha0 / beta0.clamp(min=1e-12)).clamp(min=1e-10)
        var0 = (alpha0 / beta0.clamp(min=1e-12).pow(2)).clamp(min=1e-20)

        def write(uf_id: Tensor, factor: Tensor, rows: Tensor) -> None:
            sel = (uf_id >= 0) & rows
            ids = uf_id[sel]
            if bool(seen[ids].any()):
                raise RuntimeError(
                    "finalize_merge needs a loader grouped by nonanom_id so "
                    "each Friedel pair is complete in one batch; found an id "
                    "spanning batches. Use predict_dataloader(grouped=True)."
                )
            mean = (mean0[sel] * factor[sel]).clamp(min=1e-10)
            var = (
                var0[sel] * factor[sel].pow(2)
                + mean0[sel].pow(2) * sd_delta[sel].pow(2)
            ).clamp(min=1e-20)
            self.alpha_buffer[ids] = (mean.pow(2) / var).clamp(min=1e-6)
            self.beta_buffer[ids] = (mean / var).clamp(min=1e-12)
            seen[ids] = True

        write(uf_plus, 1.0 + mu_delta, acentric)
        write(uf_minus, 1.0 - mu_delta, acentric)
        write(uf_centric, torch.ones_like(mu_delta), centric_pooled)

    @torch.no_grad()
    def finalize_merge(self, dataloader) -> None:
        """Merge over the dataset, then expand `(I0, delta)` per mate.

        Needs complete Friedel pairs per batch
        (`predict_dataloader(grouped=True)` with `group_by_key: nonanom_id`).
        Runs in eval mode, so `sigma_delta_sq` stays at its trained value.
        """
        self.eval()
        device = self.alpha_buffer.device
        seen = torch.zeros(self.n_hkl, dtype=torch.bool, device=device)
        self.alpha_buffer.fill_(self.alpha_W)
        self.beta_buffer.fill_(1.0)

        for batch in dataloader:
            counts, shoebox, mask, metadata = batch
            self._check_metadata(metadata)
            counts = counts.to(device)
            shoebox = shoebox.to(device)
            mask = mask.to(device)
            b = shoebox.shape[0]
            sr = (shoebox * mask).reshape(b, 1, *self.shoebox_shape)
            qp = self.surrogates["qp"](
                self.encoders["profile"](sr),
                mc_samples=1,
                metadata=metadata,
                mask=mask,
            )
            x_k_i = self.encoders["k_i"](sr)
            scale = self._get_scale(metadata, device)
            (
                _, alpha0, beta0, inverse0, unique0, tau0, _, sig_counts,
                exposure,
            ) = self._common_mode(qp, x_k_i, counts, mask, scale, metadata, device)
            n_pooled = unique0.shape[0]
            plus, centric_pooled = self._pooled_flags(
                metadata, inverse0, n_pooled, device
            )
            mu_delta, sd_delta, _ = self._eb_delta(
                sig_counts, exposure, tau0, inverse0, n_pooled, plus,
                centric_pooled,
            )
            self._write_mate_buffers(
                alpha0,
                beta0,
                mu_delta,
                sd_delta,
                inverse0,
                n_pooled,
                plus,
                centric_pooled,
                metadata["asu_id"].long().to(device),
                seen,
            )
        self.buffer_seen.copy_(seen)
