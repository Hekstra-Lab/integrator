"""`svae_merging` with a random per-observation scale, log s_i ~ N(mu_i, sd_i^2).

careless's scale is a distribution: its MLP ends in `Normal(loc, exp(raw) +
eps)` and the likelihood is averaged over `mc_samples` draws, so each
observation carries a learned scale width while the model trains. Ours is a
point, and the only allowance for per-observation multiplicative scatter is
the eta inflation applied after training. This class gives `svae_merging`
careless's form with `LaueMLPScaleStochastic`:

- the pixel rate uses a fresh draw of s per Monte Carlo sample of I_h, so the
  Poisson likelihood is averaged over q(log s);
- the conjugate merge and the export use the mean E[s] = exp(mu + sd^2/2),
  so the expected rate matches the scale the merge conditioned on;
- the loss adds `scale_entropy_weight * (-mean_i log sd_i)`, the negative
  entropy of q(log s) up to a constant. Weight 1 is a flat prior on log s, so
  the objective is an ELBO; without it the expected likelihood is maximised by
  sd -> 0 and the width only injects noise. careless config4 sets no scale
  prior, i.e. weight 0.

Needs `scale_laue_mlp: true`; every other key is `svae_merging`'s.
"""

import math
from typing import Literal

import torch
from torch import Tensor

from integrator.model.scaling.chebyshev_scale import LaueMLPScaleStochastic
from integrator.model.scaling.svae_merging import SVAEMergingIntegrator


class SVAEMergingStochasticScaleIntegrator(SVAEMergingIntegrator):
    """`svae_merging` with `LaueMLPScaleStochastic`; see the module docstring."""

    laue_mlp_scale_cls = LaueMLPScaleStochastic

    def __init__(self, cfg, loss, encoders, surrogates):
        if not getattr(cfg, "scale_laue_mlp", False):
            raise ValueError(
                "svae_merging_stochastic_scale needs scale_laue_mlp: true"
            )
        super().__init__(cfg, loss, encoders, surrogates)
        sd_init = float(getattr(cfg, "scale_sd_init", 0.05))
        if not sd_init > 0:
            raise ValueError("scale_sd_init must be positive")
        with torch.no_grad():
            self.scale_fn.sd_head.bias.fill_(math.log(sd_init))
        self.scale_entropy_weight = float(getattr(cfg, "scale_entropy_weight", 1.0))

    def _rate_scale(self, scale: Tensor, n_samples: int) -> Tensor:  # noqa: ARG002
        return self.scale_fn.rsample(n_samples)

    def _step(self, batch, step: Literal["train", "val"]):
        out = super()._step(batch, step)
        log_sd = self.scale_fn.last_log_sd
        neg_entropy = -log_sd.mean()
        if self.scale_entropy_weight != 0.0:
            out["loss"] = out["loss"] + self.scale_entropy_weight * neg_entropy
            out["loss_components"]["loss"] = out["loss"].detach()
        out["loss_components"]["scale_neg_entropy"] = neg_entropy.detach()
        self.log(f"{step} scale_neg_entropy", neg_entropy.detach(), on_epoch=True)
        with torch.no_grad():
            sd = torch.exp(log_sd)
            self.log(f"{step} scale_sd_median", sd.median(), on_epoch=True)
            self.log(f"{step} scale_sd_q90", sd.quantile(0.9), on_epoch=True)
        return out
