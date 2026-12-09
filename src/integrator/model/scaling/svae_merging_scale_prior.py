"""`svae_merging_stochastic_scale` with a proper prior on the scale width.

With weight 1 on the entropy of q(log s) and no other term, the objective is
an ELBO under a flat prior on log s, and the width sd_i rises wherever the
pixel likelihood does not constrain it. On hewl_1118 (run 3, poly_66889031)
sd reached its clamp e for 10% of observations and for the whole beamstop
strip, the mean scale E[s] = exp(mu + sd^2/2) reached 40x exp(mu), and the
13-site mean anomalous peak fell from 7.06 to 4.23.

Here each observation's log-scale has the prior N(mu_i, tau^2), centred on
its own mean (mu_i held fixed in the KL), so the prior constrains the width
only and the scale's mean stays free, as in the parent. Per observation

    KL(N(mu_i, sd_i^2) || N(mu_i, tau^2)) = log tau - log sd_i + sd_i^2 / (2 tau^2) - 1/2,

minimised at sd_i = tau where the likelihood is flat. The loss adds
`scale_entropy_weight` times its mean over the batch's observations, in
place of the parent's flat-prior entropy term. `scale_prior_sd` is tau.

The merge and the export use the median exp(mu) through
`LaueMLPScaleStochasticMedian`; the pixel rate still averages over draws of
q(log s), whose mean exceeds the median by exp(sd^2/2), 1.005 at sd = 0.1.
"""

import math
from typing import Literal

from integrator.model.scaling.chebyshev_scale import (
    LaueMLPScaleStochasticMedian,
)
from integrator.model.scaling.svae_merging_stochastic_scale import (
    SVAEMergingStochasticScaleIntegrator,
)


class SVAEMergingScalePriorIntegrator(SVAEMergingStochasticScaleIntegrator):
    """`svae_merging_stochastic_scale` with a N(mu_i, tau^2) prior on log s_i; see the module docstring."""

    laue_mlp_scale_cls = LaueMLPScaleStochasticMedian

    def __init__(self, cfg, loss, encoders, surrogates):
        super().__init__(cfg, loss, encoders, surrogates)
        tau = float(getattr(cfg, "scale_prior_sd", 0.1))
        if not tau > 0:
            raise ValueError("scale_prior_sd must be positive")
        self.scale_prior_sd = tau
        # the parent's flat-prior entropy term is replaced by the KL below
        self.scale_kl_weight = self.scale_entropy_weight
        self.scale_entropy_weight = 0.0

    def _step(self, batch, step: Literal["train", "val"]):
        out = super()._step(batch, step)
        log_sd = self.scale_fn.last_log_sd
        tau = self.scale_prior_sd
        kl = (math.log(tau) - log_sd + 0.5 * (log_sd.exp() / tau) ** 2 - 0.5).mean()
        if self.scale_kl_weight != 0.0:
            out["loss"] = out["loss"] + self.scale_kl_weight * kl
            out["loss_components"]["loss"] = out["loss"].detach()
        out["loss_components"]["scale_kl"] = kl.detach()
        self.log(f"{step} scale_kl", kl.detach(), on_epoch=True)
        return out
