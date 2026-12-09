"""`svae_merging` with careless's scale network.

On hewl_1118 careless's per-observation Scale under our J and our merge gives
R-free 0.1709 and a 13-site mean iodine peak of 9.38; our trained scale gives
0.1773 and 7.06 (`_enc`). Our MLP fitted supervised to careless's Scale reaches
0.0985 rms within reflection, so it can represent that scale; this class tests
whether careless's network, trained against our pixel likelihood, finds it.

`svae_merging_careless_scale` uses `LaueCarelessMLPScale` (careless's
10 x 32 LeakyReLU network with identity kernels, linear output kept positive
by a softplus); `svae_merging_careless_scale_log` uses `LaueCarelessMLPScaleLog`
(the same network read as log s). Both keep the per-image log offset and the
input features of the config. `scale_mlp_hidden` and `scale_mlp_layers` are
ignored. Needs `scale_laue_mlp: true`; every other key is `svae_merging`'s.
"""

from integrator.model.scaling.chebyshev_scale import (
    LaueCarelessMLPScale,
    LaueCarelessMLPScaleLog,
)
from integrator.model.scaling.svae_merging import SVAEMergingIntegrator


class SVAEMergingCarelessScaleIntegrator(SVAEMergingIntegrator):
    """`svae_merging` with `LaueCarelessMLPScale`; see the module docstring."""

    laue_mlp_scale_cls = LaueCarelessMLPScale

    def __init__(self, cfg, loss, encoders, surrogates):
        if not getattr(cfg, "scale_laue_mlp", False):
            raise ValueError(f"{type(self).__name__} needs scale_laue_mlp: true")
        super().__init__(cfg, loss, encoders, surrogates)


class SVAEMergingCarelessScaleLogIntegrator(SVAEMergingCarelessScaleIntegrator):
    """`svae_merging` with `LaueCarelessMLPScaleLog`; see the module docstring."""

    laue_mlp_scale_cls = LaueCarelessMLPScaleLog
