"""How asymmetric are the true spot profiles of the datsimx mosaic series along and across the streak?

Every `streak_kmix` profile is a sum of Gaussians with one centre and one
orientation, so it is even under u -> -u and under v -> -v (u along the radial
streak, v across it). This measures what such a family cannot represent, on the
true profiles of `profile_compare_<dataset>.npz` (`dump_profile_compare.py`:
`sim_image` on the pixels whose true (h, k, l) is the reflection's, a sample over
log I_true with wavelength in [1.035, 1.165] A). Per profile p, about its own
centroid and in the frame of the analytic azimuth phi:

    skew_u     sum p u^3 / (sum p u^2)^(3/2); positive is a tail pointing away
               from the beam centre
    skew_v     the same across the streak
    ceiling    |P p|^2 / |p|^2 with P the projection onto profiles even in u and
               in v (p resampled on the streak-frame grid, bilinear): the
               largest cos^2(q, p) any such q reaches, so 1 - ceiling is the
               part of p a symmetric family cannot represent
    odd_u      the energy fraction of the part odd in u, |p - p(-u, v)|^2 / 4|p|^2

Each is also computed after a Gaussian blur of sd 1 px, which removes the
pixel-scale speckle of nanoBragg's discrete mosaic domains and keeps a comet's
low-order asymmetry. The true mean wavelength of each reflection comes from
`sim_truth_joined_<tag>_pc.csv.gz`, matched on (I_true, d); reflections with no
unique match are left out of the wavelength panel only.

    edge       the profile's mass in the outer 2-px frame of the window, which marks a
               streak the window cuts off; statistics are also printed for edge <= --max-edge

With --set LABEL=NPZ (a dump_profile_truth_examples.py --sample npz carrying
`lam_mean` and `phi`, e.g. the 41 x 41 windows over the whole spectrum) those
sets are drawn in place of the 25 x 25 ones.

Figure `sim_profile_asymmetry`: rows are the four mosaic spreads; columns the
distribution of skew_u and skew_v (blurred), the median and quartiles of skew_u
against wavelength, the distribution of the ceiling raw and blurred, and the six
true profiles with the largest |skew_u| (blurred).

    uv run --with-editable /Users/luis/master/software/figtex \\
        python scripts/figures/fig_sim_profile_asymmetry.py
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
from scipy.ndimage import gaussian_filter, map_coordinates  # noqa: E402

import figstyle  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "docs" / "figures" / "data"
OUT = ROOT / "docs" / "figures" / "sim"
SETS = (("mosaic 0.05°", "mos005_pc_m0_default", "mos005"), ("mosaic 0.10°", "mos010_pc_default", "mos010_default"),
        ("mosaic 0.25°", "mos025_pc_m0_default", "mos025"), ("mosaic 0.50°", "mos050_pc_m0_default", "mos050"))


def measure(p: np.ndarray, phi: float) -> dict:
    p = np.clip(np.asarray(p, float), 0, None)
    p = p / p.sum()
    n = p.shape[0]
    yy, xx = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    mx, my = float((p * xx).sum()), float((p * yy).sum())
    cs, sn = math.cos(phi), math.sin(phi)
    u = (xx - mx) * cs + (yy - my) * sn
    v = -(xx - mx) * sn + (yy - my) * cs
    out = {}
    for ax, c in (("u", u), ("v", v)):
        var = float((p * c ** 2).sum())
        out[f"skew_{ax}"] = float((p * c ** 3).sum()) / max(var, 1e-12) ** 1.5
    g = np.arange(-(n // 2), n // 2 + 1, dtype=float)
    U, V = np.meshgrid(g, g, indexing="xy")  # rows v, columns u
    X = mx + U * cs - V * sn
    Y = my + U * sn + V * cs
    Q = map_coordinates(p, [Y, X], order=1, cval=0.0)
    Qu, Qv = Q[:, ::-1], Q[::-1, :]
    E = float((Q ** 2).sum())
    ee = (Q + Qu + Qv + Q[::-1, ::-1]) / 4
    out["ceiling"] = float((ee ** 2).sum()) / E
    out["odd_u"] = float(((Q - Qu) ** 2).sum()) / (4 * E)
    inner = np.zeros_like(p, dtype=bool)
    inner[2:-2, 2:-2] = True
    out["edge"] = float(p[~inner].sum())
    return out


def table(npz: Path, joined: Path | None) -> tuple[pl.DataFrame, np.ndarray]:
    z = np.load(npz, allow_pickle=True)
    rows = []
    for p, phi, it, d in zip(z["true_profile"], z["phi"], z["i_true"], z["d"]):
        raw = measure(p, float(phi))
        blur = measure(gaussian_filter(np.asarray(p, float), 1.0), float(phi))
        rows.append({"i_true": float(it), "d": float(d), **raw, **{f"{k}_blur": v for k, v in blur.items()}})
    t = pl.DataFrame(rows).with_columns(it=pl.col("i_true").round(4), dd=pl.col("d").round(4))
    f = joined
    if "lam_mean" in z.files:  # the dumper's own true wavelengths, for every pick
        t = t.with_columns(lam_mean=pl.Series(np.asarray(z["lam_mean"], float)))
    elif f is not None and f.is_file():
        j = pl.read_csv(f, infer_schema_length=None, columns=["method", "i_true", "d", "lam_mean"])
        j = (j.filter(pl.col("method") == j["method"][0])
             .select(pl.col("i_true").round(4).alias("it"), pl.col("d").round(4).alias("dd"), "lam_mean")
             .unique(["it", "dd"], keep="none"))
        t = t.join(j, on=["it", "dd"], how="left")
    else:
        t = t.with_columns(lam_mean=pl.lit(None, dtype=pl.Float64))
    return t, np.asarray(z["true_profile"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, default=DATA)
    ap.add_argument("--out", default="sim_profile_asymmetry")
    ap.add_argument("--set", action="append", default=None,
                    help="LABEL=NPZ (true_profile, phi, i_true, d, optionally lam_mean); default the 25x25 profile_compare sets")
    ap.add_argument("--max-edge", type=float, default=0.01,
                    help="also report the profiles with at most this mass fraction in the outer 2-px frame")
    a = ap.parse_args()
    figstyle.use()
    cm = figstyle.cmap()
    col = figstyle.categorical(4)
    ink = figstyle.roles()["ink"]
    if a.set:
        sets = [(lab, *table(Path(path), None)) for lab, path in (x.split("=", 1) for x in a.set)]
    else:
        sets = [(lab, *table(a.data / f"profile_compare_{ds}.npz", a.data / f"sim_truth_joined_{tag}_pc.csv.gz"))
                for lab, ds, tag in SETS if (a.data / f"profile_compare_{ds}.npz").is_file()]
    fig = plt.figure(figsize=figstyle.figsize("full", aspect=0.32 * len(sets) + 0.1), layout="constrained")
    sub = fig.subfigures(len(sets), 1)
    for (lab, t, prof), sf in zip(sets, np.atleast_1d(sub)):
        ax = sf.subplots(1, 4, gridspec_kw=dict(width_ratios=[1, 1, 1, 1.6]))
        print(f"{lab}: n {t.height}; median |skew_u| raw {t['skew_u'].abs().median():.3f} blurred "
              f"{t['skew_u_blur'].abs().median():.3f}; median |skew_v| blurred {t['skew_v_blur'].abs().median():.3f}; "
              f"skew_u_blur > 0 in {(t['skew_u_blur'] > 0).mean():.2f}; ceiling median raw {t['ceiling'].median():.3f}, "
              f"blurred {t['ceiling_blur'].median():.3f}, 10th pct blurred {t['ceiling_blur'].quantile(0.1):.3f}; "
              f"odd_u median blurred {t['odd_u_blur'].median():.4f}")
        c = t.filter(pl.col("edge") <= a.max_edge)
        print(f"    edge mass <= {a.max_edge}: n {c.height} ({c.height / t.height:.2f}); median |skew_u| blurred "
              f"{c['skew_u_blur'].abs().median():.3f}; ceiling median raw {c['ceiling'].median():.3f}, blurred "
              f"{c['ceiling_blur'].median():.3f}, 10th pct blurred {c['ceiling_blur'].quantile(0.1):.3f}")
        bins = np.linspace(-1.5, 1.5, 41)
        ax[0].hist(t["skew_u_blur"].to_numpy(), bins=bins, color=col[0], alpha=0.6, label="along u")
        ax[0].hist(t["skew_v_blur"].to_numpy(), bins=bins, color=col[1], alpha=0.6, label="across v")
        ax[0].axvline(0, color="0.6", lw=0.5)
        ax[0].set_xlabel("skewness (blurred)", fontsize=5)
        ax[0].legend(fontsize=4, frameon=False)
        w = t.filter(pl.col("lam_mean").is_not_null())
        if w.height:
            edges = np.quantile(w["lam_mean"].to_numpy(), np.linspace(0, 1, 9))
            k = np.clip(np.digitize(w["lam_mean"].to_numpy(), edges) - 1, 0, 7)
            g = (w.with_columns(b=pl.Series(k)).group_by("b")
                 .agg(lam=pl.col("lam_mean").median(), q1=pl.col("skew_u_blur").quantile(0.25),
                      q2=pl.col("skew_u_blur").median(), q3=pl.col("skew_u_blur").quantile(0.75)).sort("b"))
            ax[1].fill_between(g["lam"], g["q1"], g["q3"], color=col[0], alpha=0.25, lw=0)
            ax[1].plot(g["lam"], g["q2"], color=col[0], marker="o", ms=2, lw=1)
            ax[1].axhline(0, color="0.6", lw=0.5)
            ax[1].text(0.02, 0.95, f"n = {w.height}", transform=ax[1].transAxes, fontsize=4, va="top")
        ax[1].set_xlabel("true mean wavelength (Å)", fontsize=5)
        ax[1].set_ylabel("skew_u (blurred)", fontsize=5)
        cb = np.linspace(0.5, 1.0, 41)
        ax[2].hist(t["ceiling"].to_numpy(), bins=cb, color="0.6", alpha=0.6, label="raw")
        ax[2].hist(t["ceiling_blur"].to_numpy(), bins=cb, color=col[2], alpha=0.6, label="blurred 1 px")
        ax[2].set_xlabel("symmetric ceiling on cos²", fontsize=5)
        ax[2].legend(fontsize=4, frameon=False)
        for x in ax[:3]:
            x.tick_params(labelsize=4)
        ax[0].set_ylabel(lab, fontsize=6)
        top = np.argsort(-t["skew_u_blur"].abs().to_numpy())[:6]
        ax[3].axis("off")
        inner = ax[3].inset_axes([0, 0, 1, 1])
        inner.axis("off")
        n = prof.shape[-1]
        strip = np.concatenate([np.pad(prof[i] / prof[i].max(), ((0, 0), (0, 2)), constant_values=np.nan) for i in top], 1)
        inner.imshow(strip, cmap=cm, interpolation="nearest", vmin=0, vmax=1)
        for j, i in enumerate(top):
            inner.text(j * (n + 2) + 1, 1, f"{t['skew_u_blur'][int(i)]:+.2f}", fontsize=3.8, color=ink, va="top")
        inner.set_title("largest |skew_u| (blurred), each on its own scale", fontsize=5)
    for p in figstyle.save(fig, OUT / a.out):
        print(p)
    plt.close(fig)


if __name__ == "__main__":
    main()
