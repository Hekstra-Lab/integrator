"""What the per-reflection pose of `streak_kmix_pose_profile` does to one profile, drawn by the class itself.

One reflection at detector position (3500, 900) px, the class at its starting widths
(no checkpoint), K = 3, on a 25 x 25 window. Panels, each the profile at a pose z:

  z = 0                     the geometry (T0) profile: centred on the predicted centroid,
                            axis along the analytic radial direction phi
  z_u = 2, z_v = 1          centre moved pose_sd_u z_u px along and pose_sd_v z_v px across
  z_psi = 3                 axis turned by pose_sd_psi z_psi degrees about the centre
  all three                 both at once

Marks: + the predicted centroid, o the profile centre, dashed line phi, solid line the
profile's axis phi + pose_sd_psi z_psi.

    uv run --with-editable /Users/luis/master/software/figtex \\
        python scripts/figures/fig_pose_profile_schematic.py
"""

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402

import figstyle  # noqa: E402
from integrator.registry import REGISTRY  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "figures" / "sim" / "pose"
SIDE = 25
BEAM = (2074.5, 2181.5)
XY = (3500.0, 900.0)
SD = dict(pose_sd_u=1.0, pose_sd_v=1.0, pose_sd_psi_deg=3.0)
POSES = (("geometry profile, $z = 0$", (0.0, 0.0, 0.0)),
         ("centre moved, $z_u = 2,\\ z_v = 1$", (2.0, 1.0, 0.0)),
         ("axis turned, $z_\\psi = 3$", (0.0, 0.0, 3.0)),
         ("both", (2.0, 1.0, 3.0)))


def main() -> None:
    qp = REGISTRY["surrogates"]["streak_kmix_pose_profile"](
        input_dim=32, output_dim=SIDE * SIDE, beam_center=BEAM, profile_shape=(1, SIDE, SIDE),
        lambda_min=1.01, lambda_max=1.19, n_components=3, **SD)
    x, y = (torch.tensor([v]) for v in XY)
    md = {"xyzcal.px.0": x, "xyzcal.px.1": y, "bbox.0": torch.floor(x) - SIDE // 2,
          "bbox.2": torch.floor(y) - SIDE // 2, "d": torch.tensor([2.0]), "wavelength": torch.tensor([1.1])}
    phi = math.atan2(XY[1] - BEAM[1], XY[0] - BEAM[0])
    # predicted centroid in pixel-index coordinates of the window
    cx0 = float(x - md["bbox.0"]) - 0.5
    cy0 = float(y - md["bbox.2"]) - 0.5

    figstyle.use()
    cm = figstyle.cmap()
    roles = figstyle.roles()
    fig, axes = plt.subplots(1, len(POSES), figsize=figstyle.figsize("full", aspect=0.3), layout="constrained")
    for ax, (title, z) in zip(axes, POSES):
        with torch.no_grad():
            p = qp.profile_at(md, None, torch.tensor([z]), torch.zeros(1, 32))[0].reshape(SIDE, SIDE).numpy()
        du, dv, dpsi = z[0] * SD["pose_sd_u"], z[1] * SD["pose_sd_v"], math.radians(z[2] * SD["pose_sd_psi_deg"])
        cx = cx0 + math.cos(phi) * du - math.sin(phi) * dv
        cy = cy0 + math.sin(phi) * du + math.cos(phi) * dv
        ax.imshow(p, cmap=cm, interpolation="none", vmin=0, vmax=p.max())
        L = SIDE * 0.45
        ax.plot([cx0 - L * math.cos(phi), cx0 + L * math.cos(phi)], [cy0 - L * math.sin(phi), cy0 + L * math.sin(phi)],
                ls="--", lw=0.7, color=roles["muted"])
        a = phi + dpsi
        ax.plot([cx - L * math.cos(a), cx + L * math.cos(a)], [cy - L * math.sin(a), cy + L * math.sin(a)],
                lw=0.7, color=roles["ink"])
        ax.plot(cx0, cy0, "+", color=roles["ink"], ms=6, mew=0.9)
        ax.plot(cx, cy, "o", mfc="none", color=roles["ink"], ms=4, mew=0.8)
        ax.set_xlim(-0.5, SIDE - 0.5)
        ax.set_ylim(SIDE - 0.5, -0.5)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(title, fontsize=6)
    OUT.mkdir(parents=True, exist_ok=True)
    for f in figstyle.save(fig, OUT / "pose_profile_schematic"):
        print(f)
    plt.close(fig)


if __name__ == "__main__":
    main()
