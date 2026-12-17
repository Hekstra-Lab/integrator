"""TEST 9 -- isolated, non-production Normal qi surrogate.

THIS FILE DOES NOT MODIFY ANY PRODUCTION SOURCE FILE.
src/integrator/model/distributions/folded_normal.py is only IMPORTED and
SUBCLASSED here.

NormalDistribution reuses the FoldedNormalDistribution network UNCHANGED
(it is a subclass and inherits __init__):

    linear_loc   : Linear(in_features, 1)                  -> loc (unconstrained)
    linear_scale : Linear(in_features, 1)
    scale        = positive_constraint(linear_scale(x_)) + scale_min + eps

Same parameter names (linear_loc.*, linear_scale.*), same initialisation,
same args. The ONLY difference is the returned distribution:

    FoldedNormal : |Normal(loc, scale)|           (support >= 0)
    Test 9       :  Normal(loc, scale)            (support = all reals)

so qi samples, and therefore rate = qi * profile + qbg, can be negative.

Registered at runtime (never in registry.py) under SURROGATE_KEY by
run_test9.py.
"""

from __future__ import annotations

import torch
from torch.distributions import Normal

from integrator.model.distributions.folded_normal import (
    FoldedNormalDistribution,
    _folded_normal_valid_args,
    _reject_unknown_folded_normal_args,
)

SURROGATE_KEY = "normal_test9"


class NormalDistribution(FoldedNormalDistribution):
    """Normal qi posterior with the FoldedNormal network structure."""

    def forward(self, x: torch.Tensor, x_: torch.Tensor) -> Normal:
        # Identical to FoldedNormalDistribution.forward except for the
        # returned distribution class.
        loc = self.linear_loc(x)
        scale = self.scale_constrain(self.linear_scale(x_))
        scale = scale + self.scale_min + self.eps

        loc = loc.flatten()
        scale = scale.flatten()

        return Normal(loc=loc, scale=scale)


def build_normal(**kwargs) -> NormalDistribution:
    """Factory used by the (runtime-injected) surrogate registry entry."""
    _reject_unknown_folded_normal_args(kwargs)
    return NormalDistribution(**kwargs)


# Same accepted args as foldednormal, so the factory's runtime in_features
# injection and arg validation behave identically.
build_normal.arg_names = _folded_normal_valid_args()  # type: ignore[attr-defined]
