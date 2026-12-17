"""TEST 9 -- isolated, non-production Photon-latent loss with a
moment-matched Normal Wilson intensity prior.

THIS FILE DOES NOT MODIFY, OVERWRITE, OR MONKEYPATCH ANY PRODUCTION SOURCE
FILE, nor the Test 8 file photon_space_likelihood.py. Both are only
IMPORTED and SUBCLASSED.

What is inherited UNCHANGED (Photon-latent / Test 8-Claude):
  - MonochromaticWilsonLossTest8.__init__ and .forward (photon_mode,
    gain_source, fixed_gain, obs_min_var validation; PhotonNoiseLikelihood;
    gain = 12.398419843 / wavelength; counts_ph = counts / gain;
    claude_latent: rate_in = rate)
  - MonochromaticWilsonLoss (cctbx per-image B/G init + freezing, _get_tau)
  - background Gamma prior + KL, profile prior + KL, observation NLL

What changes (ONLY the qi Wilson prior, wilson_loss.py:305-308):

    production / Test 8:  p_i = Gamma(concentration=1, rate=tau.clamp(min=eps))
    Test 9:               mu  = 1 / tau.clamp(min=eps)
                          p_i = Normal(loc=mu, scale=mu)

  Gamma(1, tau) == Exponential(tau): mean = std = 1/tau, so this is the
  moment-matched Normal. tau is per reflection (per-image B/G, per-
  reflection d), so mu is per reflection.

KL: kl_divergence(Normal, Normal) -> PyTorch's exact closed form
(_kl_normal_normal). The MC fallback is never needed. Both qi and p_i are
type-checked to be exactly torch.distributions.Normal on every call, because
KL(Normal || Gamma) is registered by PyTorch as +inf (not an error) and a
silent fallback to the Gamma prior would poison the loss.

Mechanism (method resolution order):

    MonochromaticWilsonLossTest9NormalQi
      -> MonochromaticWilsonLossTest8      (forward: gain/count conversion)
      -> MonochromaticWilsonLoss           (_get_tau, B/G)
      -> NormalWilsonPriorMixin            (forward: ELBO w/ Normal prior)
      -> WilsonLoss                        (__init__, get_B, ...)

Test 8's forward calls super().forward(rate_in, counts_ph, ...), which now
resolves to NormalWilsonPriorMixin.forward instead of WilsonLoss.forward.
The MRO is asserted at import time and at construction.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from torch import Tensor
from torch.distributions import Distribution, Gamma, Normal, kl_divergence
from torch.distributions.kl import _dispatch_kl

from integrator.model.distributions.profile_surrogates import (
    ProfileSurrogateOutput,
)
from integrator.model.loss.kl_helpers import compute_profile_kl
from integrator.model.loss.monochromatic_wilson_loss import (
    MonochromaticWilsonLoss,
)
from integrator.model.loss.wilson_loss import (
    _DEFAULT_PROFILE_PRIOR_SCALE,
    WilsonLoss,
)

TEST8_DIR = (
    Path(__file__).resolve().parent.parent / "test8_photon_space"
)
if str(TEST8_DIR) not in sys.path:
    sys.path.insert(0, str(TEST8_DIR))

from photon_space_likelihood import MonochromaticWilsonLossTest8  # noqa: E402

LOSS_KEY = "monochromatic_wilson_test9_normal_qi"


def moment_matched_normal_prior(tau: Tensor, eps: float) -> Normal:
    """Normal with the mean and std of production's Gamma(1, tau.clamp(eps)).

    mu = 1 / tau.clamp(min=eps)  (== Gamma(1, tau.clamp(eps)).mean == .stddev)
    """
    mu = 1.0 / tau.clamp(min=eps)
    return Normal(loc=mu, scale=mu)


def _require_exact_normal(name: str, d: object) -> None:
    if type(d) is not Normal:
        raise TypeError(
            f"Test 9 requires {name} to be exactly torch.distributions.Normal, "
            f"got {type(d).__module__}.{type(d).__name__}. "
            "(KL(Normal || Gamma) is +inf in PyTorch; a FoldedNormal/Gamma qi "
            "or a Gamma prior must never reach this loss.)"
        )


class NormalWilsonPriorMixin(WilsonLoss):
    """WilsonLoss whose qi Wilson prior is the moment-matched Normal.

    forward() is a VERBATIM copy of WilsonLoss.forward
    (src/integrator/model/loss/wilson_loss.py:261-354 at HEAD 50e2813)
    except for the block marked 'TEST 9'.
    """

    def _build_intensity_prior(self, tau: Tensor) -> Normal:
        return moment_matched_normal_prior(tau, self.eps)

    def forward(
        self,
        rate: Tensor,
        counts: Tensor,
        qp: Distribution | ProfileSurrogateOutput,
        qi: Distribution,
        qbg: Distribution,
        mask: Tensor,
        group_labels: Tensor | None = None,
        **kwargs,
    ) -> dict[str, Tensor]:
        device = rate.device
        batch_size = rate.shape[0]

        counts = counts.to(device)
        mask = mask.to(device)

        kl = torch.zeros(batch_size, device=device)

        # Metadata is needed for Wilson prior calculation.
        metadata = kwargs.get("metadata")
        if metadata is None or "d" not in metadata:
            raise ValueError("Wilson loss requires metadata['d'].")

        # Profile KL-divergence.
        prf_prior_scale = getattr(
            qp,
            "prior_scale",
            _DEFAULT_PROFILE_PRIOR_SCALE,
        )
        kl_prf = compute_profile_kl(
            qp,
            prf_prior_scale,
            self.profile_kl_weight,
            device,
        )
        kl = kl + kl_prf

        # Wilson intensity KL.
        d = metadata["d"].to(device)
        s_sq = 1.0 / (4.0 * d.clamp(min=1e-6).pow(2))

        tau = self._get_tau(metadata, s_sq, device)

        # ---------------- TEST 9 (only change vs WilsonLoss.forward) -------
        # production: p_i = Gamma(concentration=ones_like(tau),
        #                         rate=tau.clamp(min=self.eps))
        #             kl_i = _kl_divergence_with_mc_fallback(qi, p_i) * w
        p_i = self._build_intensity_prior(tau)
        _require_exact_normal("qi posterior", qi)
        _require_exact_normal("qi prior", p_i)
        kl_i = kl_divergence(qi, p_i) * self.intensity_kl_weight
        # --------------------------------------------------------------------
        kl = kl + kl_i

        # Background prior: shared Gamma, or per-resolution-bin.
        if self.bg_concentration.ndim == 1:
            if group_labels is None:
                raise ValueError(
                    "per-bin background prior requires group_labels"
                )
            groups = group_labels.to(device).long()
            bg_conc = self.bg_concentration[groups]
            bg_rate = self.bg_rate[groups]
        else:
            bg_conc = self.bg_concentration
            bg_rate = self.bg_rate

        p_bg = Gamma(
            concentration=bg_conc,
            rate=bg_rate,
        )
        kl_bg = kl_divergence(qbg, p_bg) * self.background_kl_weight
        kl = kl + kl_bg

        # Pixel negative log likelihood.
        ll = self.observation_model(rate, counts)

        # Average over Monte Carlo samples, then apply valid-pixel mask.
        ll_mean = torch.mean(ll, dim=1) * mask.squeeze(-1)

        # Negative log likelihood per reflection.
        neg_ll = (-ll_mean).sum(1)

        loss = (neg_ll + kl).mean()

        return {
            "loss": loss,
            "neg_ll_mean": neg_ll.mean(),
            "kl_mean": kl.mean(),
            "kl_prf_mean": kl_prf.mean(),
            "kl_i_mean": kl_i.mean(),
            "kl_bg_mean": kl_bg.mean(),
        }


class MonochromaticWilsonLossTest9NormalQi(
    MonochromaticWilsonLossTest8, NormalWilsonPriorMixin
):
    """Test 8 Photon-latent loss + moment-matched Normal qi Wilson prior.

    No code of its own besides the guards: Test 8's __init__/forward run
    unchanged; Test 8's super().forward lands in NormalWilsonPriorMixin.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        assert_mro()


EXPECTED_MRO = (
    MonochromaticWilsonLossTest9NormalQi,
    MonochromaticWilsonLossTest8,
    MonochromaticWilsonLoss,
    NormalWilsonPriorMixin,
    WilsonLoss,
)


def assert_mro() -> None:
    mro = MonochromaticWilsonLossTest9NormalQi.__mro__
    if mro[: len(EXPECTED_MRO)] != EXPECTED_MRO:
        raise RuntimeError(
            "Unexpected MRO for MonochromaticWilsonLossTest9NormalQi: "
            f"{[c.__name__ for c in mro]}"
        )
    # Test 8's forward must still be the one that runs first, and the
    # first forward after Test 8 / MonochromaticWilsonLoss must be the mixin.
    if MonochromaticWilsonLossTest9NormalQi.forward is not (
        MonochromaticWilsonLossTest8.forward
    ):
        raise RuntimeError("Test 9 loss must use Test 8's forward unchanged.")
    if "forward" in MonochromaticWilsonLoss.__dict__:
        raise RuntimeError(
            "MonochromaticWilsonLoss now defines forward(); the Test 9 MRO "
            "assumption (Test8.super().forward -> mixin) no longer holds."
        )
    # Normal-Normal KL must dispatch to PyTorch's exact closed form.
    fn = _dispatch_kl(Normal, Normal)
    if fn.__name__ != "_kl_normal_normal":
        raise RuntimeError(f"KL(Normal, Normal) dispatches to {fn!r}")


assert_mro()
