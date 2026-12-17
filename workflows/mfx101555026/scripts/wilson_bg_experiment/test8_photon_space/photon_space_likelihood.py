"""TEST 8 -- isolated, non-production subclasses for the photon-space
observation-likelihood experiment.

THIS FILE DOES NOT MODIFY, OVERWRITE, OR MONKEYPATCH ANY PRODUCTION SOURCE
FILE. src/integrator/model/loss/wilson_loss.py and
src/integrator/model/loss/monochromatic_wilson_loss.py are only IMPORTED and
SUBCLASSED here (same isolation pattern as Test 5).

Production behaviour being compared against (wilson_loss.py, "normal"
branch, UNCHANGED):

    y = counts.unsqueeze(1)
    g = 9.5
    scale = torch.sqrt(g * y.clamp(min=g)) + self.eps
    return Normal(loc=rate, scale=scale).log_prob(y)

Two photon-space formulations are implemented, selected by `photon_mode`:

  photon_mode = "kevin_literal"   (Test 8-Kevin, Test 8-Kevin-control)
      y            = counts / gain
      rate_photon  = rate   / gain
      scale        = sqrt(y.clamp(min=min_var))
      log_prob     = Normal(rate_photon, scale).log_prob(y)
    qi, qbg and rate stay DETECTOR-unit parameters; the division happens only
    inside the likelihood. By the location-scale identity
        log N(y/g; r/g, s) = log N(y; r, g*s) + log g,   g*s = sqrt(g*max(y,g))
    this is the production detector-space likelihood with g -> gain, shifted
    by the constant -log(gain) per valid pixel (no gradient effect).

  photon_mode = "claude_latent"   (Test 8-Claude)
      y            = counts / gain
      rate         = zI * zp + zbg       (NOT divided)
      scale        = sqrt(y.clamp(min=min_var))
      log_prob     = Normal(rate, scale).log_prob(y)
    Because the likelihood target is photon-valued, qi -> photons,
    qbg -> photons / pixel, rate -> photons. The existing CCTBX Wilson prior
    (G in photons) and background prior (photons / pixel) are then in the
    same units as the latents and are left UNCHANGED.

Gain (`gain_source`):
  "wavelength": per reflection, gain = HC_KEV_A / metadata["wavelength"].
      This is exactly the dxtbx panel gain (FormatXTCJungfrau:
      p.set_gain(factor_kev_angstrom / wavelength)), i.e. what DIALS divided
      by to put intensity.sum.value / background.mean in photons.
  "fixed": a single constant `fixed_gain` (used ONLY for the literal
      Kevin-suggested 9.75 control, and for CPU equivalence tests).

Wilson B/G, the background prior, the profile prior, qi/qbg surrogates and
every KL term are inherited UNCHANGED from the production classes.
"""

from __future__ import annotations

import torch
from torch import Tensor
from torch.distributions import Normal, StudentT

from integrator.model.loss.monochromatic_wilson_loss import (
    MonochromaticWilsonLoss,
)
from integrator.model.loss.wilson_loss import ObservationLikelihood

# cctbx/scitbx factor_kev_angstrom = h*c/e = 6.62607015*2.99792458/1.602176634
HC_KEV_A: float = 6.62607015 * 2.99792458 / 1.602176634  # 12.398419843320026

VALID_PHOTON_MODES = ("kevin_literal", "claude_latent")
VALID_GAIN_SOURCES = ("wavelength", "fixed")

# Sanity window for any gain this experiment will accept (n10 frames are
# 9.688-9.718; Kevin's literal control is 9.75).
_GAIN_MIN, _GAIN_MAX = 9.0, 10.5


def gain_from_wavelength(wavelength: Tensor) -> Tensor:
    """Photon energy in keV == dxtbx Jungfrau panel gain."""
    return HC_KEV_A / wavelength


class PhotonNoiseLikelihood(ObservationLikelihood):
    """Photon-unit noise model. Expects `counts` ALREADY in photons.

    scale = sqrt(y.clamp(min=min_var)) + eps, for both Normal and Student-t
    (Student-t keeps production's df handling). Poisson is refused, so this
    class can never silently fall back to detector units.
    """

    def __init__(
        self,
        *,
        min_var: float = 1.0,
        name: str = "normal",
        init_scale: float = 1.0,
        student_t_df: float = 4.0,
        eps: float = 1e-6,
    ):
        super().__init__(
            name=name,
            init_scale=init_scale,
            student_t_df=student_t_df,
            eps=eps,
        )
        if self.name not in ("normal", "student_t"):
            raise ValueError(
                "Test 8 photon-space likelihood supports only "
                f"'normal' and 'student_t', got {self.name!r}."
            )
        if not (min_var > 0.0):
            raise ValueError(f"min_var must be > 0, got {min_var!r}")
        self.min_var = float(min_var)

    def forward(self, rate: Tensor, counts: Tensor) -> Tensor:
        y = counts.unsqueeze(1)
        scale = torch.sqrt(y.clamp(min=self.min_var)) + self.eps
        if self.name == "normal":
            return Normal(loc=rate, scale=scale).log_prob(y)
        df = torch.tensor(
            self.student_t_df, device=rate.device, dtype=rate.dtype
        )
        return StudentT(df=df, loc=rate, scale=scale).log_prob(y)


class MonochromaticWilsonLossTest8(MonochromaticWilsonLoss):
    """Test-8-only subclass of the unmodified MonochromaticWilsonLoss.

    The production __init__ runs first with every kwarg unchanged (cctbx B/G
    loading, freezing, embeddings, bg prior, KL weights). Afterwards only
    self.observation_model is replaced by PhotonNoiseLikelihood, built from
    the name/student_t_df/eps the production init already resolved.

    forward() converts counts (and, for kevin_literal only, rate) to photons
    and then calls the UNMODIFIED production WilsonLoss.forward(). In that
    parent forward, counts/rate are used ONLY by the observation likelihood;
    the KL terms see qi/qbg/qp directly and are therefore untouched.
    """

    def __init__(
        self,
        *,
        photon_mode: str,
        gain_source: str = "wavelength",
        fixed_gain: float | None = None,
        obs_min_var: float = 1.0,
        **kwargs,
    ):
        if photon_mode not in VALID_PHOTON_MODES:
            raise ValueError(
                f"photon_mode must be one of {VALID_PHOTON_MODES}, "
                f"got {photon_mode!r}"
            )
        if gain_source not in VALID_GAIN_SOURCES:
            raise ValueError(
                f"gain_source must be one of {VALID_GAIN_SOURCES}, "
                f"got {gain_source!r}"
            )
        if gain_source == "fixed":
            if fixed_gain is None or not (
                _GAIN_MIN <= float(fixed_gain) <= _GAIN_MAX
            ):
                raise ValueError(
                    "gain_source='fixed' requires fixed_gain in "
                    f"[{_GAIN_MIN}, {_GAIN_MAX}], got {fixed_gain!r}"
                )
        elif fixed_gain is not None:
            raise ValueError(
                "fixed_gain must be null when gain_source='wavelength'"
            )

        super().__init__(**kwargs)

        self.photon_mode = photon_mode
        self.gain_source = gain_source
        self.fixed_gain = None if fixed_gain is None else float(fixed_gain)

        old = self.observation_model
        self.observation_model = PhotonNoiseLikelihood(
            min_var=obs_min_var,
            name=old.name,
            init_scale=1.0,  # unused, parity with production
            student_t_df=old.student_t_df,
            eps=old.eps,
        )

    # ------------------------------------------------------------------
    def get_gain(self, metadata: dict, batch_size: int, ref: Tensor) -> Tensor:
        """Per-reflection gain, shape (batch,)."""
        if self.gain_source == "fixed":
            gain = torch.full(
                (batch_size,),
                self.fixed_gain,
                device=ref.device,
                dtype=ref.dtype,
            )
        else:
            if "wavelength" not in metadata:
                raise ValueError(
                    "gain_source='wavelength' requires metadata['wavelength']"
                )
            wl = metadata["wavelength"].to(device=ref.device, dtype=ref.dtype)
            gain = gain_from_wavelength(wl).reshape(-1)
        if gain.shape[0] != batch_size:
            raise ValueError(
                f"gain has {gain.shape[0]} rows, batch has {batch_size}"
            )
        if not torch.all(torch.isfinite(gain)) or not torch.all(
            (gain >= _GAIN_MIN) & (gain <= _GAIN_MAX)
        ):
            raise ValueError(
                f"gain outside [{_GAIN_MIN}, {_GAIN_MAX}]: "
                f"min={float(gain.min())}, max={float(gain.max())}"
            )
        return gain

    def forward(
        self,
        rate: Tensor,
        counts: Tensor,
        qp,
        qi,
        qbg,
        mask: Tensor,
        group_labels: Tensor | None = None,
        **kwargs,
    ) -> dict[str, Tensor]:
        metadata = kwargs.get("metadata")
        if metadata is None:
            raise ValueError("Test 8 loss requires metadata.")

        gain = self.get_gain(metadata, rate.shape[0], rate)  # (B,)

        counts_ph = counts.to(rate.device) / gain[:, None]  # (B, P)
        if self.photon_mode == "kevin_literal":
            rate_in = rate / gain[:, None, None]  # (B, S, P)
        else:  # claude_latent: rate is already photon-valued
            rate_in = rate

        return super().forward(
            rate_in,
            counts_ph,
            qp,
            qi,
            qbg,
            mask,
            group_labels=group_labels,
            **kwargs,
        )
