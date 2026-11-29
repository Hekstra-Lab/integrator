"""Step-by-step construction of one reflection's `streak_kmix_profile` profile, one panel per line of the code.

Rebuilds the profile of one example reflection at one checkpoint from the
unpacked shape parameters in `kmix_training_<dataset>.npz`
(`scripts/sim_truth/dump_kmix_training.py`): along and across sds a_k, c_k
(px), weights w_k and the centre shift, with the reflection's centroid, window
corner, mask and the beam centre. The rebuild repeats `StreakKMixProfileSurrogate.base`
and the softmax of `forward` in numpy, and is checked against the profile the
model itself produced (dumped beside them) before anything is drawn.

Rows:
  1. geometry: the spot's azimuth phi about the beam centre; the window with
     the predicted centroid, the shifted centre and the streak axes; the
     along-streak coordinate u and across-streak coordinate v of every pixel.
  2. each component G_k, normalised over the valid pixels, and the mixture
     g = sum_k w_k G_k.
  3. the profile p = softmax over valid pixels of log(g + floor), the true
     profile and the counts, and each image summed onto the u axis in 1-px bins.
  4. why a_k^2 + 1/12: a pixel records the integral of the spot over its area;
     for a Gaussian of sd s that is close to the Gaussian of variance
     s^2 + 1/12 sampled at the pixel centre, 1/12 being the variance of a
     uniform distribution one pixel wide. Drawn across the streak for this
     reflection's narrowest and widest across sd.

    uv run --with-editable /Users/luis/master/software/figtex \\
        python scripts/figures/fig_sim_kmix_construction.py --dataset mos025_pc_m0_default
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import figstyle  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "docs" / "figures" / "data"
OUT = ROOT / "docs" / "figures" / "sim"
erf = np.vectorize(math.erf)


def rebuild(k, run: str, e: int, r: int, base: bool = False) -> dict:
    """Every intermediate of the profile of reflection r at checkpoint index e, as the model computes it.

    base: use theta0 alone (f(m) = 0) in place of theta0 + f(m), at the same reflection's geometry."""
    side = k["mask"].shape[-1]
    if base:
        a, c, w, sh = (np.asarray(k[f"{run}_theta0_{n}"][e], float) for n in ("a", "c", "w", "shift"))
    else:
        a, c, w, sh = (np.asarray(k[f"{run}_{n}"][e, r], float) for n in ("a", "c", "w", "shift"))
    x0, y0 = (float(v) for v in k[f"{run}_beam_center"])
    X, Y = (float(v) for v in k["xyzcal"][r])
    phi = math.atan2(Y - y0, X - x0)
    # predicted centroid relative to the window centre, pixel-index units
    fx = X - float(k["bbox_x0"][r]) - 0.5 - (side - 1) / 2
    fy = Y - float(k["bbox_y0"][r]) - 0.5 - (side - 1) / 2
    cs, sn = math.cos(phi), math.sin(phi)
    # centre in the streak frame, plus the learned shift
    cu, cv = cs * fx + sn * fy + sh[0], -sn * fx + cs * fy + sh[1]
    yy, xx = np.meshgrid(np.arange(side) - (side - 1) / 2, np.arange(side) - (side - 1) / 2, indexing="ij")
    u = cs * xx + sn * yy - cu
    v = -sn * xx + cs * yy - cv
    m = np.asarray(k["mask"][r], float)
    G = np.exp(-0.5 * (u[..., None] ** 2 / (a ** 2 + 1 / 12) + v[..., None] ** 2 / (c ** 2 + 1 / 12))) * m[..., None]
    G = G / np.maximum(G.sum((0, 1), keepdims=True), 1e-30)
    g = (G * w).sum(-1)
    q = (g + float(k[f"{run}_floor"])) * m
    p = q / q.sum()
    return dict(a=a, c=c, w=w, shift=sh, phi=phi, X=X, Y=Y, x0=x0, y0=y0, fx=fx, fy=fy, cu=cu, cv=cv,
                cs=cs, sn=sn, u=u, v=v, mask=m, G=G, g=g, p=p, side=side)


def bare(ax) -> None:
    ax.set_xticks([])
    ax.set_yticks([])


def onto_u(img, u, edges):
    return np.histogram(u.ravel(), bins=edges, weights=np.asarray(img, float).ravel())[0]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--data", type=Path, default=DATA)
    ap.add_argument("--run", default="T0")
    ap.add_argument("--epoch", type=int, default=59, help="checkpoint epoch; -1 the initialisation")
    ap.add_argument("--i-true", type=float, default=1000.0, help="draw the example reflection nearest this I_true")
    a = ap.parse_args()
    k = np.load(a.data / f"kmix_training_{a.dataset}.npz", allow_pickle=True)
    ex = np.load(a.data / f"profile_truth_examples_{a.dataset}.npz", allow_pickle=True)
    if not np.array_equal(k["refl_ids"], ex["refl_ids"]):
        raise SystemExit("kmix_training and profile_truth_examples hold different reflections")
    r = int(np.argmin(np.abs(np.log(np.maximum(ex["i_true"], 1e-3) / a.i_true))))
    e = list(k[f"{a.run}_epochs"]).index(a.epoch)
    b = rebuild(k, a.run, e, r)
    model = np.asarray(k[f"{a.run}_profile"][e, r], float)
    err = float(np.abs(b["p"] - model).max())
    if err > 1e-5 * model.max():
        raise SystemExit(f"rebuild differs from the model's profile by {err:.2e}")
    print(f"reflection {int(ex['refl_ids'][r])}: rebuild matches the model to {err:.1e}")

    figstyle.use()
    cm = figstyle.cmap()
    ink = figstyle.roles()["ink"]
    col = figstyle.categorical(4)
    K = len(b["w"])
    fig, axes = plt.subplots(5, 4, figsize=figstyle.figsize("full", aspect=1.4), layout="constrained")
    fs, ts = 5.5, 5
    S = b["side"]
    ctr = (S - 1) / 2

    # 1a: detector geometry
    ax = axes[0][0]
    ax.plot([b["x0"], b["X"]], [b["y0"], b["Y"]], color=ink, lw=0.8)
    ax.scatter([b["x0"]], [b["y0"]], color=ink, s=8, zorder=3)
    ax.scatter([b["X"]], [b["Y"]], color=col[3], s=8, zorder=3)
    rr = math.hypot(b["X"] - b["x0"], b["Y"] - b["y0"])
    ax.plot([b["x0"], b["x0"] + 0.5 * rr], [b["y0"], b["y0"]], color="0.6", lw=0.6)
    t = np.linspace(0, b["phi"], 60)
    ax.plot(b["x0"] + 0.25 * rr * np.cos(t), b["y0"] + 0.25 * rr * np.sin(t), color=col[1], lw=0.8)
    ax.text(b["x0"] + 0.3 * rr * math.cos(b["phi"] / 2), b["y0"] + 0.3 * rr * math.sin(b["phi"] / 2),
            f"$\\phi$ = {math.degrees(b['phi']):.0f}°", fontsize=ts, color=col[1])
    ax.set_aspect("equal")
    ax.invert_yaxis()
    ax.tick_params(labelsize=4)
    ax.set_title("phi = atan2(y - y0, x - x0)\n(detector px; beam centre black)", fontsize=fs)

    # 1b: window, centroid, shifted centre, streak axes
    ax = axes[0][1]
    ax.imshow(b["mask"], cmap="Greys", vmin=0, vmax=4, interpolation="nearest")
    cx, cy = b["fx"] + ctr, b["fy"] + ctr
    ccx = b["cs"] * b["cu"] - b["sn"] * b["cv"] + ctr
    ccy = b["sn"] * b["cu"] + b["cs"] * b["cv"] + ctr
    ax.scatter([cx], [cy], marker="x", color=ink, s=14, lw=0.8, zorder=3, label="laue-dials centroid")
    ax.scatter([ccx], [ccy], marker="o", color=col[3], s=10, zorder=3, label="centroid + shift")
    L = 6
    ax.annotate("", (ccx + L * b["cs"], ccy + L * b["sn"]), (ccx, ccy), arrowprops=dict(arrowstyle="->", color=col[0], lw=0.8))
    ax.annotate("", (ccx - L * b["sn"], ccy + L * b["cs"]), (ccx, ccy), arrowprops=dict(arrowstyle="->", color=col[1], lw=0.8))
    ax.text(ccx + L * b["cs"], ccy + L * b["sn"], " u", color=col[0], fontsize=ts)
    ax.text(ccx - L * b["sn"], ccy + L * b["cs"], " v", color=col[1], fontsize=ts)
    ax.legend(fontsize=3.8, loc="lower left", frameon=False)
    bare(ax)
    ax.set_title(f"centre = centroid + shift\nshift = ({b['shift'][0]:+.2f}, {b['shift'][1]:+.2f}) px (u, v)", fontsize=fs)

    # 1c, 1d: u and v of every pixel
    for ax, img, name in ((axes[0][2], b["u"], "u = cos(phi) x + sin(phi) y - c_u\n(px along the streak)"),
                          (axes[0][3], b["v"], "v = -sin(phi) x + cos(phi) y - c_v\n(px across the streak)")):
        lim = float(np.abs(img).max())
        ax.imshow(img, cmap=figstyle.diverging_cmap(), vmin=-lim, vmax=lim, interpolation="nearest")
        ax.contour(img, levels=[0], colors=[ink], linewidths=0.5)
        bare(ax)
        ax.set_title(name, fontsize=fs)

    # 2: components and mixture
    order = np.argsort(b["a"])
    for j, kk in enumerate(order[:3]):
        ax = axes[1][j]
        ax.imshow(b["G"][..., kk], cmap=cm, interpolation="nearest")
        bare(ax)
        ea, ec = math.sqrt(b["a"][kk] ** 2 + 1 / 12), math.sqrt(b["c"][kk] ** 2 + 1 / 12)
        ax.set_title(f"$G_{kk}$: $a$ = {b['a'][kk]:.2f}, $c$ = {b['c'][kk]:.2f} px\n"
                     f"sd with 1/12: {ea:.2f} along, {ec:.2f} across\nweight $w_{kk}$ = {b['w'][kk]:.2f}",
                     fontsize=fs, color=col[kk % 4])
    axes[1][0].set_ylabel("$G_k = \\exp(-u^2/2(a_k^2+1/12)$\n$- v^2/2(c_k^2+1/12))$ / sum", fontsize=5)
    ax = axes[1][3]
    ax.imshow(b["g"], cmap=cm, interpolation="nearest")
    bare(ax)
    ax.set_title("$g = \\sum_k w_k G_k$", fontsize=fs)

    # 3: profile, truth, counts, and the three Gaussians along the streak
    true = ex["true_profile"][r]
    hi = max(float(true.max()), float(b["p"].max()))
    for ax, img, name, lo, top in ((axes[2][0], b["p"], "p = softmax over valid px\nof log(g + floor)", 0, hi),
                                   (axes[2][1], true, "true profile", 0, hi),
                                   (axes[2][2], ex["counts"][r], f"counts ($I_\\mathrm{{true}}$ {ex['i_true'][r]:.0f})", None, None)):
        ax.imshow(img, cmap=cm, vmin=lo, vmax=top, interpolation="nearest")
        bare(ax)
        ax.set_title(name, fontsize=fs)
    c2 = float(np.dot(b["p"].ravel(), true.ravel()) ** 2 / (np.dot(b["p"].ravel(), b["p"].ravel()) * np.dot(true.ravel(), true.ravel())))
    axes[2][0].text(0.03, 0.97, f"$\\cos^2$ vs truth {c2:.2f}", transform=axes[2][0].transAxes, fontsize=4.5, va="top", color=ink)

    def gauss_panel(ax, width, axis):
        xs = np.linspace(-S / 2, S / 2, 500)
        tot = np.zeros_like(xs)
        for kk in range(K):
            var = width[kk] ** 2 + 1 / 12
            yk = b["w"][kk] * np.exp(-0.5 * xs ** 2 / var) / math.sqrt(2 * math.pi * var)
            tot += yk
            ax.plot(xs, yk, color=col[kk % 4], lw=0.9, label=f"$w_{kk}\\,N(0, {'a' if axis == 'u' else 'c'}_{kk}^2 + 1/12)$")
        ax.plot(xs, tot, color=ink, lw=1.1, label="sum")
        ax.set_xlim(-S / 2, S / 2)
        ax.set_ylim(0, 1.6 * float(tot.max()))
        ax.tick_params(labelsize=4)
        ax.set_xlabel(f"{axis} (px {'along' if axis == 'u' else 'across'} the streak)", fontsize=5)
        ax.legend(fontsize=3.6, frameon=False, loc="upper right")
        ax.set_title(f"the {K} Gaussians {'along' if axis == 'u' else 'across'} the streak\n(one-dimensional cut through the centre)", fontsize=fs)

    gauss_panel(axes[2][3], b["a"], "u")
    gauss_panel(axes[3][0], b["c"], "v")

    # 4: the pixel variance 1/12, for a spot 0.3 px off the pixel centre
    off = 0.3
    pix = np.arange(-15, 16)

    def versions(s):
        ex_ = 0.5 * (erf((pix + 0.5 - off) / (s * math.sqrt(2))) - erf((pix - 0.5 - off) / (s * math.sqrt(2))))
        no = np.exp(-0.5 * (pix - off) ** 2 / s ** 2)
        yes = np.exp(-0.5 * (pix - off) ** 2 / (s ** 2 + 1 / 12))
        return ex_ / ex_.sum(), no / no.sum(), yes / yes.sum()

    for ax, s in ((axes[3][1], 0.3), (axes[3][2], 1.0)):
        ex_, no, yes = versions(s)
        xs = np.linspace(-4, 4, 400)
        ax.plot(xs, np.exp(-0.5 * (xs - off) ** 2 / s ** 2) / (s * math.sqrt(2 * math.pi)), color="0.7", lw=0.6,
                label="spot before pixelation, sd s")
        ax.bar(pix, ex_, width=0.92, color=col[2], alpha=0.35, label="pixel integral (recorded)")
        ax.plot(pix, no, "x", color=col[3], ms=3, label="Gaussian at pixel centre, var s²")
        ax.plot(pix, yes, "o", color=ink, ms=2.2, mfc="none", mew=0.6, label="same, var s² + 1/12")
        ax.set_xlim(-3.5, 3.5)
        ax.set_ylim(0, 1.6 * max(ex_.max(), no.max(), yes.max()))
        ax.tick_params(labelsize=4)
        ax.set_xlabel("pixel (spot 0.3 px right of pixel 0)", fontsize=5)
        ax.set_title(f"why + 1/12: s = {s:.1f} px", fontsize=fs)
        ax.legend(fontsize=3.6, frameon=False, loc="upper left")
    tv = axes[3][3]
    tv.axis("off")
    lines = ["sum |pixel-centre value - pixel integral|,", "spot 0.3 px off centre:", "",
             "   s     var s²   var s²+1/12"]
    for s in (0.11, 0.3, 0.5, 1.0, 2.0):
        ex_, no, yes = versions(s)
        lines.append(f"{s:5.2f}   {np.abs(no - ex_).sum():6.3f}   {np.abs(yes - ex_).sum():6.3f}")
    lines += ["", "A pixel sums the spot over a", "unit square. Spreading a point", "uniformly over [-1/2, 1/2] adds",
              "variance 1/12, so the recorded", "spot has variance s² + 1/12", "(Sheppard's correction).",
              "Below s = 0.2 px neither form is", "exact: the spot is in one pixel."]
    tv.text(0, 1.0, "\n".join(lines), fontsize=4.4, va="top", family="monospace", color=ink, transform=tv.transAxes)

    # 5: theta0 alone (f(m) = 0) against theta0 + f(m)
    b_init = rebuild(k, a.run, 0, r, base=True)
    b_base = rebuild(k, a.run, e, r, base=True)
    hi5 = max(float(b_init["p"].max()), float(b_base["p"].max()), float(b["p"].max()))
    for ax, bb, name in ((axes[4][0], b_init, "theta0 alone, initialisation\n(f(m) = 0; window grid)"),
                         (axes[4][1], b_base, f"theta0 alone, {'init' if a.epoch < 0 else f'epoch {a.epoch + 1}'}\n(f(m) = 0)")):
        ax.imshow(bb["p"], cmap=cm, vmin=0, vmax=hi5, interpolation="nearest")
        bare(ax)
        ax.set_title(name, fontsize=fs)
    xk = np.arange(K)
    ax = axes[4][2]
    for vals, mk, lab in ((b_init, "s", "theta0, init"), (b_base, "o", "theta0, trained"), (b, "*", "theta0 + f(m), this reflection")):
        ax.plot(xk - 0.15, vals["a"], mk, color=col[0], ms=3, mfc="none" if mk == "o" else col[0], label=f"a: {lab}")
        ax.plot(xk + 0.15, vals["c"], mk, color=col[1], ms=3, mfc="none" if mk == "o" else col[1], label=f"c: {lab}")
    ax.set_xticks(xk, [f"k = {kk}" for kk in xk])
    ax.tick_params(labelsize=4)
    ax.set_ylabel("sd (px)", fontsize=5)
    ax.legend(fontsize=3.4, frameon=False)
    ax.set_title("widths: along a (blue), across c (green)", fontsize=fs)
    ax = axes[4][3]
    labels = [f"$w_{kk}$" for kk in range(K)] + ["shift u", "shift v"]
    xs = np.arange(K + 2)
    for vals, mk, lab in ((b_init, "s", "theta0, init"), (b_base, "o", "theta0, trained"), (b, "*", "theta0 + f(m)")):
        ax.plot(xs, np.concatenate([vals["w"], vals["shift"]]), mk, color=ink, ms=3,
                mfc="none" if mk == "o" else ink, label=lab)
    ax.axhline(0, color="0.7", lw=0.5)
    ax.set_xticks(xs, labels)
    ax.tick_params(labelsize=4)
    ax.set_ylabel("weight / px", fontsize=5)
    ax.legend(fontsize=3.6, frameon=False)
    ax.set_title("weights and shared shift", fontsize=fs)

    fig.suptitle(f"{a.run}, {'initialisation' if a.epoch < 0 else f'epoch {a.epoch + 1}'}: profile of reflection "
                 f"{int(ex['refl_ids'][r])} ($d$ {ex['d'][r]:.2f} \\AA), built line by line", fontsize=7)
    OUT.mkdir(parents=True, exist_ok=True)
    tag = "init" if a.epoch < 0 else f"e{a.epoch + 1}"
    for p in figstyle.save(fig, OUT / f"sim_kmix_construction_{a.dataset}_{a.run}_{tag}"):
        print(p)
    plt.close(fig)


if __name__ == "__main__":
    main()
