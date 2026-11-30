"""Detector-geometry features for profile surrogates.

A profile surrogate that only sees a reflection's own pixels has to fall back to
one dataset-global profile when the counts stop constraining it. On Laue stills
that fallback is wrong by construction: spots streak along the radial direction,
so averaging over azimuth gives a round blob. Roughly half the variance in PDZ2
spot elongation and second moments is predictable from `(x, y, lambda)` alone,
and a third of the orientation, so it is worth conditioning on.

These helpers turn the metadata every data module already carries into a small,
scale-free feature vector, plus the analytic azimuth used to steer a profile
along the local streak direction.
"""

import math

import torch
from torch import Tensor

# Number of geometry features
N_GEOM_FEATURES = 9


def detector_polar(
    metadata: dict,
    beam_center: tuple[float, float] | list[float],
) -> tuple[Tensor, Tensor, Tensor]:
    """Radius, normalized radius and azimuth of each reflection about the beam centre.

    The azimuth is the direction of increasing radius on the detector, which for
    a still is the direction a spot smears as its wavelength changes. Measured
    PDZ2 streaks sit 1.7 degrees from it, so it is taken as exact rather than learned.

    Returns:
        r: Radius in pixels, shape (B,).
        r_norm: Radius divided by the beam-centre radius, shape (B,).
        phi: Azimuth in radians, shape (B,).
    """
    x = metadata["xyzcal.px.0"].reshape(-1).float()
    y = metadata["xyzcal.px.1"].reshape(-1).float()
    x0, y0 = float(beam_center[0]), float(beam_center[1])
    dx, dy = x - x0, y - y0
    r = torch.hypot(dx, dy)
    r_scale = math.hypot(x0, y0) or 1.0
    return r, r / r_scale, torch.atan2(dy, dx)


def geometry_features(
    metadata: dict,
    beam_center: tuple[float, float] | list[float],
    lambda_min: float | None = None,
    lambda_max: float | None = None,
) -> tuple[Tensor, Tensor]:
    """Scale-free geometry features and the analytic azimuth.

    Azimuth enters as `cos`/`sin` of `phi` and `2 phi` rather than as `phi`, so the
    features are continuous across the branch cut and can express a two-fold
    (axis-like) dependence without a discontinuity.

    Args:
        metadata: Batch metadata; needs `xyzcal.px.0`, `xyzcal.px.1` and, when a
            wavelength is present, `wavelength`.
        beam_center: Detector beam centre in pixels.
        lambda_min: Low end of the spectrum, used to map wavelength to [-1, 1].
        lambda_max: High end of the spectrum.

    Returns:
        features: Shape (B, `N_GEOM_FEATURES`).
        phi: Azimuth in radians, shape (B,).
    """
    _, r_norm, phi = detector_polar(metadata, beam_center)

    lam = metadata.get("wavelength")
    if lam is None:
        lam_n = torch.zeros_like(r_norm)
    else:
        lam = lam.reshape(-1).float()
        if (
            lambda_min is not None
            and lambda_max is not None
            and lambda_max > lambda_min
        ):
            # rescaling wavelength linearly
            # maps [lambda_min,lambda_max] -> [-1,1]
            mid = 0.5 * (lambda_max + lambda_min)
            half = 0.5 * (lambda_max - lambda_min)
            lam_n = (lam - mid) / half
        else:
            lam_n = lam - 1.0

    features = torch.stack(
        [
            r_norm,
            r_norm**2,
            torch.cos(phi),
            torch.sin(phi),
            torch.cos(2 * phi),
            torch.sin(2 * phi),
            lam_n,
            lam_n**2,
            r_norm * lam_n,
        ],
        dim=-1,
    )
    return features, phi


if __name__ == "__main__":
    import matplotlib.pyplot as plt
    import numpy as np

    # one spot and the beam centre, in detector pixels
    x, y = 175.0, 250.0
    x0, y0 = 2500.0, 2500.0
    dx, dy = x - x0, y - y0

    # what detector_polar computes
    r = math.hypot(dx, dy)  # radius, px
    r_scale = (
        math.hypot(x0, y0) or 1.0
    )  # distance from pixel (0, 0) to the beam centre
    phi = math.atan2(dy, dx)  # azimuth, radians in (-pi, pi]

    fig, ax = plt.subplots(figsize=(6, 6))

    # beam centre and spot
    ax.scatter(
        [x0], [y0], color="k", zorder=3, label="beam centre $(x_0, y_0)$"
    )
    ax.scatter([x], [y], color="C3", zorder=3, label="spot $(x, y)$")

    # dx and dy legs (axhline takes axes fractions, not data, so draw the lines directly)
    ax.plot([x0, x], [y0, y0], color="C0", ls="--")
    ax.plot([x, x], [y0, y], color="C1", ls="--")
    ax.text(
        (x0 + x) / 2,
        y0 + 80,
        f"dx = {dx:.0f}",
        color="C0",
        ha="center",
        va="bottom",
    )
    ax.text(
        x - 60,
        (y0 + y) / 2,
        f"dy = {dy:.0f}",
        color="C1",
        ha="right",
        va="center",
    )

    # the radius: the streak direction runs along this line, outward from the beam
    ax.plot([x0, x], [y0, y], color="C3")
    ax.text(
        (x0 + x) / 2 - 150,
        (y0 + y) / 2 + 150,
        f"r = {r:.0f} px\nr / r_scale = {r / r_scale:.2f}",
        color="C3",
        ha="right",
    )

    # the azimuth: the angle from the +x axis to the radius, counter-clockwise positive
    ax.plot(
        [x0, x0 + 0.6 * r], [y0, y0], color="0.6", lw=0.8
    )  # +x axis through the beam centre
    t = np.linspace(0.0, phi, 100)
    ax.plot(x0 + 0.25 * r * np.cos(t), y0 + 0.25 * r * np.sin(t), color="C2")
    ax.text(
        x0 + 0.3 * r * np.cos(phi / 2),
        y0 + 0.3 * r * np.sin(phi / 2),
        f"phi = atan2(dy, dx)\n= {phi:.3f} rad = {math.degrees(phi):.1f} deg",
        color="C2",
    )

    # r_scale: the distance from pixel (0, 0) to the beam centre
    ax.plot([0, x0], [0, y0], color="0.6", ls=":")
    ax.text(
        x0 / 2 + 150,
        y0 / 2 - 150,
        f"r_scale = {r_scale:.0f} px",
        color="0.4",
        va="top",
    )

    ax.set_aspect("equal")
    ax.set_xlabel("x (px)")
    ax.set_ylabel("y (px)")
    ax.set_xlim(-300, 4500)
    ax.set_ylim(-300, 3300)
    ax.legend(loc="lower right")
    plt.show()
