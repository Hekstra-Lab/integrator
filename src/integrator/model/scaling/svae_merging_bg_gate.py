"""`svae_merging` with `svae_bg`'s computed responsibility in place of the learned gate.

Both models split each pixel's count by the Poisson responsibility

    r_p = I p_p / (I p_p + B) = sigmoid(log p_p + log(I / B)),

and differ in where the per-observation offset `log(I / B)` comes from.
`svae_merging` learns it: `responsibility_head` on the k_i features emits a
free scalar that never sees `s_i`, `I_h` or `b_i`, and on hewl_1118 it keeps
45% of the signal below `I/sigma` 0.5 and 149% near 2, an error that tracks
the spectrum and so enters any scale fitted from these counts.
`SVAEBackgroundIntegrator` (`svae_bg`) computes it: `B` per pixel from a
linear head on the signal encoder, `softplus(W x + c)`, and `I` by
profile-weighted least squares on that shoebox's counts given `B`,

    I_0 = max(0, sum_p p_p (c_p - B) / sum_p p_p^2),

so the gate has no free parameters of its own. This class takes that
computation into the merge unchanged: `_gate` returns the background head's
pre-activation, and `_responsibility_merge` turns it into the per-pixel gate
`logit(r_p) - profile_logit_p`, which the parent's
`sigmoid(profile_logit + gate)` maps back to exactly `r_p`. Everything
downstream -- the conjugate `I_h` and background readouts, `gate_em_iters`,
the export -- is `svae_merging`'s.

The background head is initialised as `svae_bg`'s: weights N(0, 1e-3^2) so
the encoder receives gradient from the first step, bias 0 so `B` starts at
softplus(0) = 0.69 counts per pixel. `responsibility_head` is not built.
`responsibility_per_pixel` is refused: the computed gate is already per pixel.
"""

import torch
import torch.nn as nn
from torch import Tensor

from integrator.model.scaling.svae_merging import SVAEMergingIntegrator

_R_CLAMP = 1e-6  # keeps logit(r) finite where the computed r is 0 or 1


class SVAEMergingBgGateIntegrator(SVAEMergingIntegrator):
    """`svae_merging` with `svae_bg`'s computed gate; see the module docstring."""

    def __init__(self, cfg, loss, encoders, surrogates):
        if getattr(cfg, "responsibility_per_pixel", False):
            raise ValueError(
                "svae_merging_bg_gate computes a per-pixel responsibility already; "
                "responsibility_per_pixel does not apply"
            )
        super().__init__(cfg, loss, encoders, surrogates)
        d = self.responsibility_head[0].in_features
        # the free gate this class replaces; leaving it built would put
        # parameters in the model that no gradient ever reaches
        self.responsibility_head = None
        self.bg_head = nn.Linear(d, 1)
        nn.init.normal_(self.bg_head.weight, std=1e-3)
        nn.init.zeros_(self.bg_head.bias)

    def _gate(self, x_k_i: Tensor) -> Tensor:
        """The background head's pre-activation, `(B,)`; made into a gate in the merge."""
        return self.bg_head(x_k_i).squeeze(-1)

    def _responsibility_merge(self, logits: Tensor, gate: Tensor, counts: Tensor, scale: Tensor,
                              profile_mean: Tensor, mask: Tensor, *args, **kwargs):
        b = counts.shape[0]
        m = mask.reshape(b, -1).float()
        c = counts.clamp(min=0).reshape(b, -1).float() * m
        prf = profile_mean.reshape(b, -1)
        b0 = nn.functional.softplus(gate).clamp_min(1e-6).unsqueeze(-1)
        s2 = (prf.pow(2) * m).sum(-1, keepdim=True).clamp_min(1e-12)
        i0 = ((prf * (c - b0) * m).sum(-1, keepdim=True) / s2).clamp_min(0.0)
        lam = i0 * prf
        r = (lam / (lam + b0)).clamp(_R_CLAMP, 1.0 - _R_CLAMP)
        pixel_gate = torch.logit(r) - logits.reshape(b, -1)
        return super()._responsibility_merge(logits, pixel_gate, counts, scale, profile_mean, mask,
                                             *args, **kwargs)
