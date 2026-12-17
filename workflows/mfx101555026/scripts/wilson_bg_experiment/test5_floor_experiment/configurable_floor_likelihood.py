"""TEST 5 — isolated, non-production subclasses for the ADU-floor experiment.

Purpose
-------
Test whether the g=9.5 ADU observation-likelihood FLOOR (as opposed to
the GAIN, which is also 9.5 and is NOT changed here) contributes to the
qi_mean collapse documented across Tests 1-4
(workflows/mfx101555026/notes/n10_tests1_4_combined_summary.txt) and
quantified on the real n10 dataset in
workflows/mfx101555026/notes/n10_adu_floor_quantification.txt.

THIS FILE DOES NOT MODIFY, OVERWRITE, OR MONKEYPATCH ANY PRODUCTION
SOURCE FILE. src/integrator/model/loss/wilson_loss.py and
src/integrator/model/loss/monochromatic_wilson_loss.py remain
byte-for-byte untouched. This module only IMPORTS (read-only) the
existing, unmodified ObservationLikelihood and MonochromaticWilsonLoss
classes and SUBCLASSES them here, in an isolated experiment-only
location outside src/integrator/.

Current production behavior being tested (quoted verbatim from
src/integrator/model/loss/wilson_loss.py, ObservationLikelihood.forward(),
"normal" branch, lines 120-137 — UNCHANGED by this file):

    g = 9.5
    scale = torch.sqrt(g * y.clamp(min=g)) + self.eps
    return Normal(loc=rate, scale=scale).log_prob(y)

Here, g=9.5 plays two simultaneous roles: (a) the physical GAIN
multiplier in Var(y) = g * E[y], and (b) the FLOOR threshold inside
y.clamp(min=g). This experiment separates those two roles: the GAIN
stays hardcoded at 9.5 (UNCHANGED, identical to production), while the
FLOOR becomes a new, separately configurable, strictly-positive
constructor argument (obs_floor).

IMPORTANT WORDING NOTE: setting obs_floor < 9.5 (e.g. obs_floor=1.0)
LOWERS the floor -- it does NOT remove or disable clamping. The clamp
itself is NEVER deleted; y.clamp(min=self.obs_floor) still clamps every
pixel count below obs_floor up to exactly obs_floor before the sqrt is
evaluated. This preserves the exact numerical-safety property of the
production code (protecting sqrt() from negative or zero raw ADU
counts, which exist in this dataset -- see
notes/n10_adu_floor_quantification.txt, min observed raw count =
-20,887 ADU) at a new, lower, but still strictly positive threshold.
Pixels between obs_floor and 9.5 ADU, which were previously floored to
a constant scale=9.5, now receive a smaller, brightness-dependent
scale instead -- i.e. the floor is being LOWERED, not eliminated.

obs_floor is validated to be > 0 at construction time; obs_floor <= 0
raises ValueError immediately, so this mechanism can never produce a
non-positive argument to sqrt() for ANY pixel, by construction.
"""

from __future__ import annotations

import torch
from torch import Tensor
from torch.distributions import Normal

from integrator.model.loss.monochromatic_wilson_loss import (
    MonochromaticWilsonLoss,
)
from integrator.model.loss.wilson_loss import ObservationLikelihood

# The production GAIN. Hardcoded here identically to
# src/integrator/model/loss/wilson_loss.py's own hardcoded g=9.5 inside
# ObservationLikelihood.forward()'s "normal" branch. This value is NOT
# exposed as a constructor argument anywhere in this experiment --
# Test 5 holds the gain fixed; only the floor is varied.
PRODUCTION_GAIN_G: float = 9.5


class ObservationLikelihoodConfigurableFloor(ObservationLikelihood):
    """Subclass of the existing, unmodified ObservationLikelihood.

    Overrides ONLY the "normal" branch of forward() to use a separately
    configurable floor (obs_floor) instead of reusing the gain (g) as
    the clamp minimum. The gain itself (g=9.5) is hardcoded, unchanged,
    exactly matching production.

    For any other likelihood family (poisson, student_t) — neither of
    which Test 5 exercises (Test 5's config sets
    observation_likelihood: normal, matching Test 1) — forward()
    delegates to the parent class's UNMODIFIED, production behavior,
    so this subclass introduces no behavior change outside the single
    code path Test 5 actually uses.
    """

    def __init__(
        self,
        *,
        obs_floor: float,
        name: str = "poisson",
        init_scale: float = 1.0,
        student_t_df: float = 4.0,
        eps: float = 1e-6,
    ):
        if not (obs_floor > 0.0):
            raise ValueError(
                "obs_floor must be strictly positive (> 0) so that "
                "y.clamp(min=obs_floor) can never produce a non-positive "
                "argument to sqrt(). Got obs_floor="
                f"{obs_floor!r}. (Negative/zero raw ADU pixel counts exist "
                "in this dataset's counts.npy -- see "
                "notes/n10_adu_floor_quantification.txt -- and the clamp "
                "is REQUIRED to remain active for all of them; it is "
                "never removed by this experiment, only its threshold is "
                "lowered.)"
            )
        super().__init__(
            name=name,
            init_scale=init_scale,
            student_t_df=student_t_df,
            eps=eps,
        )
        self.obs_floor = float(obs_floor)

    def forward(self, rate: Tensor, counts: Tensor) -> Tensor:
        if self.name != "normal":
            # Delegate to the parent class's UNMODIFIED production
            # forward() for any likelihood family other than "normal".
            # Test 5's config sets observation_likelihood: normal
            # (identical to Test 1), so this branch is never exercised
            # by Test 5 itself; it exists only so this subclass does not
            # silently change behavior for likelihood families it was
            # not designed to test.
            return super().forward(rate, counts)

        y = counts.unsqueeze(1)

        # g = PRODUCTION_GAIN_G: the GAIN, UNCHANGED from production
        # (wilson_loss.py's own hardcoded g=9.5). This experiment does
        # NOT alter the gain under any circumstance.
        g = PRODUCTION_GAIN_G

        # The ONLY semantic change from production: the clamp minimum
        # is self.obs_floor (a new, separately configurable, strictly
        # positive value) instead of reusing g as the floor. The clamp
        # itself is NOT removed -- every pixel count below obs_floor is
        # still clamped up to exactly obs_floor before sqrt() is
        # evaluated, exactly as production clamps below g. Setting
        # obs_floor < g LOWERS the floor (more pixels keep their
        # brightness-dependent scale instead of being pinned to a
        # single constant scale=g); it does not disable clamping.
        scale = torch.sqrt(g * y.clamp(min=self.obs_floor)) + self.eps

        return Normal(loc=rate, scale=scale).log_prob(y)


class MonochromaticWilsonLossTest5(MonochromaticWilsonLoss):
    """Test-5-only subclass of the existing, unmodified MonochromaticWilsonLoss.

    Calls the PRODUCTION, UNMODIFIED MonochromaticWilsonLoss.__init__
    (and, transitively, WilsonLoss.__init__) with every kwarg passed
    through unchanged -- this preserves, byte-for-byte, Test 1's exact
    behavior for: cctbx B/G loading (wilson_bg_init_path), B/G freezing
    (wilson_bg_trainable), per-image embeddings, the Wilson KL/tau
    machinery, the profile/background KL terms, and every other part of
    the loss.

    The ONLY thing this subclass does differently is: after the
    production __init__ runs (and therefore after it has already built
    self.observation_model, a standard ObservationLikelihood instance,
    exactly as Test 1 would), it REPLACES self.observation_model with
    an ObservationLikelihoodConfigurableFloor instance constructed from
    the SAME name/student_t_df/eps values the production init already
    resolved (read directly off the just-built self.observation_model,
    so there is no possibility of them silently drifting out of sync
    with what the YAML config actually requested), plus the new
    obs_floor argument.
    """

    def __init__(self, *, obs_floor: float = 1.0, **kwargs):
        # Unchanged, production MonochromaticWilsonLoss.__init__ (and,
        # transitively, WilsonLoss.__init__) runs FIRST, exactly as it
        # would for Test 1. This builds self.observation_model as a
        # standard ObservationLikelihood with clamp(min=9.5) (the
        # production floor), among everything else (cctbx B/G loading,
        # freeze logic, embeddings, etc.) — all identical to Test 1.
        super().__init__(**kwargs)

        # Read back the exact name/student_t_df/eps the production
        # init just resolved from the YAML config, so the replacement
        # ObservationLikelihoodConfigurableFloor is built with IDENTICAL
        # settings except for the floor.
        old_model = self.observation_model
        self.observation_model = ObservationLikelihoodConfigurableFloor(
            obs_floor=obs_floor,
            name=old_model.name,
            init_scale=1.0,  # dead/unused parameter in the production
            # ObservationLikelihood too (see wilson_loss.py's own
            # comment at lines 93-100); kept only for constructor-
            # signature parity.
            student_t_df=old_model.student_t_df,
            eps=old_model.eps,
        )
