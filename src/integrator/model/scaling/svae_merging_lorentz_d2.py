"""`svae_merging` with the d^2 of the Laue Lorentz factor fixed in the scale.

The scale is `LaueMLPScaleLorentzD2`: log s = 2 ln d + MLP(lambda, x, y) + per-image offset,
with d removed from the MLP's inputs. On hewl_1118 `_enc` (poly_66452301) the merged I carried
d^1.99 against |F_calc|^2 over 1.8-3.4 A, a factor constant within each reflection that the
likelihood cannot separate from I_h; dividing it out after training gave R-free 0.1649 against
0.1776 and a mean anomalous peak of 9.62 against 7.35. This class fixes the factor during
training instead. Needs `scale_laue_mlp: true`; every other key is `svae_merging`'s.
"""

from integrator.model.scaling.chebyshev_scale import LaueMLPScaleLorentzD2
from integrator.model.scaling.svae_merging import SVAEMergingIntegrator


class SVAEMergingLorentzD2Integrator(SVAEMergingIntegrator):
    """`svae_merging` with `LaueMLPScaleLorentzD2`; see the module docstring."""

    laue_mlp_scale_cls = LaueMLPScaleLorentzD2

    def __init__(self, cfg, loss, encoders, surrogates):
        if not getattr(cfg, "scale_laue_mlp", False):
            raise ValueError(f"{type(self).__name__} needs scale_laue_mlp: true")
        super().__init__(cfg, loss, encoders, surrogates)
