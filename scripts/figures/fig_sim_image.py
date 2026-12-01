"""Simulated Laue shots side by side: whole detector (block means) and a full-resolution crop.

Columns are the panels of `docs/figures/data/sim_image_view.npz` (written by
`scripts/sim_truth/dump_image_view.py`), typically the laue-dials paper's
hkl_data shot 1, the datsimx paper-matched noisy shot and its noiseless Bragg
image. Photons per pixel throughout. Noisy panels share one grey scale per row,
from the 50th to the 99.9th percentile of the paper panel; the noiseless panel
has its own scale.

    uv run --with-editable /Users/luis/master/software/figtex \\
        python scripts/figures/fig_sim_image.py [--src NPZ --out NAME --shared-noiseless]

--shared-noiseless puts every noiseless panel of a row on one scale, 0 to the
largest 99.9th percentile among them, so their brightness can be compared (two
runs that differ in one parameter); the default gives each its own. An npz with
`centre_xy` (dump_image_view.py --centre) labels the crop by that pixel.

--individual writes each panel's full-resolution crop to its own file,
docs/figures/sim/patches/<out>_<panel>, on the same scales as the combined
figure (noiseless panels shared with --shared-noiseless; noisy panels on the
first noisy panel's 50th to 99.9th percentile), so the files of one npz compare
directly. One npz per crop size gives the patches of each mosaic spread at
several sizes. Each panel also gets <out>_<panel>_native.png, one image pixel per
detector pixel on the same scale, for zooming into the large crops.

--generation NAME, on an npz with background, noiseless and noisy panels
(dump_image_view.py --background/--truth/--datsimx), writes to
docs/figures/sim/generation/: NAME_panels (background, noiseless Bragg, photon
counts, side by side) and NAME_<panel> each alone, on one shared scale (0 to the
99.9th percentile of the photon counts) so the counts read as a Poisson draw of
background plus Bragg (with --whole the Bragg panel has its own scale, since block
means dilute the spots); PNGs at 600 dpi, and NAME_<panel>_native.png at one
detector pixel per --native-scale image pixels. With --whole the pooled
whole-detector view is drawn instead of the crop.

--grid pc|truth writes <out>_grid_<kind>: the crops of that kind (photon counting
or noiseless Bragg) at the four mosaic spreads in a 2 x 2 grid, each titled by its
mosaic spread only, on one shared scale (as --individual) and one colour bar.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import figstyle  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "docs" / "figures" / "data" / "sim_image_view.npz"
OUT = ROOT / "docs" / "figures" / "sim"
LABELS = {
    "paper": "laue-dials paper sim\n(hkl_data shot 1, noisy)",
    "datsimx": "datsimx, paper-matched\n(noisy)",
    "truth": "datsimx\n(noiseless Bragg)",
    "datsimx_nodiv": "datsimx, paper-matched\nno divergence (noisy)",
    "datsimx_div": "datsimx, paper-matched\ndiv 0.1 mrad, 4 steps (noisy)",
    "mos005truth": "mosaic spread 0.05°\n(noiseless Bragg)",
    "mos050truth": "mosaic spread 0.50°\n(noiseless Bragg)",
    "mos005pc": "mosaic spread 0.05°\n(photon counting)",
    "mos050pc": "mosaic spread 0.50°\n(photon counting)",
    "mos010truth": "mosaic spread 0.10°\n(noiseless Bragg)",
    "mos025truth": "mosaic spread 0.25°\n(noiseless Bragg)",
    "mos010pc": "mosaic spread 0.10°\n(photon counting)",
    "mos025pc": "mosaic spread 0.25°\n(photon counting)",
}


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--src", default=str(SRC))
    ap.add_argument("--out", default="sim_image_paper_vs_datsimx")
    ap.add_argument("--shared-noiseless", action="store_true")
    ap.add_argument("--individual", action="store_true", help="also one file per panel crop, under sim/patches/")
    ap.add_argument("--generation", default=None, help="NAME: background / Bragg / counts figures under sim/generation/")
    ap.add_argument("--whole", action="store_true", help="with --generation: the pooled whole detector, not the crop")
    ap.add_argument("--native-scale", type=int, default=4, help="with --generation: native PNG upscale factor")
    ap.add_argument("--grid", action="append", choices=["pc", "truth"], default=[],
                    help="also a 2 x 2 grid of the mosaic-series crops of this kind, under sim/patches/")
    args = ap.parse_args()
    src = Path(args.src)
    if not src.exists():
        raise SystemExit(f"{src} is missing; run dump_image_view.py on the cluster and copy it here")
    z = np.load(src)
    names = [str(n) for n in z["names"]]
    if args.generation:
        figstyle.use()
        generation(z, names, args)
        return
    pool, crop = int(z["pool"]), int(z["crop"])
    ref = names[0]

    figstyle.use()
    fig, axes = plt.subplots(2, len(names), figsize=figstyle.figsize("full", aspect=2 / len(names) * 1.05),
                             layout="constrained", squeeze=False)
    for row, key in enumerate(("pooled", "crop")):
        r = z[f"{ref}_{key}"]
        lo, hi = np.percentile(r, 50), np.percentile(r, 99.9)
        nl = [z[f"{n}_{key}"] for n in names if str(z[f"{n}_kind"]) == "noiseless"]
        shared_hi = max([np.percentile(x, 99.9) for x in nl] + [1e-6])
        for j, n in enumerate(names):
            img = z[f"{n}_{key}"]
            noiseless = str(z[f"{n}_kind"]) == "noiseless"
            vmin, vmax = ((0.0, shared_hi if args.shared_noiseless else max(np.percentile(img, 99.9), 1e-6))
                          if noiseless else (lo, hi))
            a = axes[row, j]
            im = a.imshow(img, cmap="gray_r", vmin=vmin, vmax=vmax, interpolation="nearest")
            a.set_xticks([])
            a.set_yticks([])
            a.grid(visible=False)
            if row == 0:
                a.set_title(LABELS.get(n, LABELS.get(n.split("_")[0], n)), fontsize=6)
            fig.colorbar(im, ax=a, shrink=0.8, label="photons / px" if j == len(names) - 1 else None)
        where = (f"centred on ({z['centre_xy'][0]:.0f}, {z['centre_xy'][1]:.0f}) px" if "centre_xy" in z.files
                 else "beam centre + (500, 500) px")
        axes[row, 0].set_ylabel(f"whole detector\n{pool}x{pool} px means" if key == "pooled"
                                else f"{crop}x{crop} px crop\n{where}", fontsize=6)
    OUT.mkdir(parents=True, exist_ok=True)
    for p in figstyle.save(fig, OUT / args.out):
        print(p)
    plt.close(fig)
    if args.individual:
        individual(z, names, crop, args)
    for kind in args.grid:
        grid(z, names, kind, args)


GEN_TITLES = {"background": "simulated background\n", "noiseless": "noiseless Bragg spots\n",
              "noisy": "photon counts\nPoisson(background + Bragg)"}


def generation(z, names, args) -> None:
    """Background, noiseless Bragg and photon counts, as panels and each alone, on one scale."""
    key = "pooled" if args.whole else "crop"
    order = [k for k in ("background", "noiseless", "noisy")]
    byk = {str(z[f"{n}_kind"]): n for n in names}
    missing = [k for k in order if k not in byk]
    if missing:
        raise SystemExit(f"no {missing} panel; dump with --background, --truth and --datsimx")
    imgs = {k: z[f"{byk[k]}_{key}"] for k in order}
    vmax = float(np.percentile(imgs["noisy"], 99.9))
    # 8 x 8 block means dilute the spots below the counts' scale, so on the whole detector
    # the Bragg panel gets its own scale and every panel its own colour bar
    lim = {k: vmax for k in order}
    if args.whole:
        lim["noiseless"] = max(float(np.percentile(imgs["noiseless"], 99.95)), 1e-6)
    out = OUT / "generation"
    out.mkdir(parents=True, exist_ok=True)
    where = (f"{int(z['pool'])}x{int(z['pool'])} px means, whole detector" if args.whole
             else f"{int(z['crop'])} x {int(z['crop'])} px")
    fig, axes = plt.subplots(1, 3, figsize=figstyle.figsize("full", aspect=0.36), layout="constrained")
    for a, k in zip(axes, order):
        im = a.imshow(imgs[k], cmap="gray_r", vmin=0, vmax=lim[k], interpolation="none")
        a.set_xticks([])
        a.set_yticks([])
        a.grid(visible=False)
        a.set_title(GEN_TITLES[k], fontsize=7)
        if args.whole:
            fig.colorbar(im, ax=a, shrink=0.7, location="bottom", label="photons / px")
    if not args.whole:
        fig.colorbar(im, ax=axes, shrink=0.8, label="photons / px")
    save_hi(fig, out / f"{args.generation}_panels")
    for k in order:
        fig, a = plt.subplots(figsize=figstyle.figsize("full", aspect=0.9), layout="constrained")
        im = a.imshow(imgs[k], cmap="gray_r", vmin=0, vmax=lim[k], interpolation="none")
        a.set_xticks([])
        a.set_yticks([])
        a.grid(visible=False)
        a.set_title(GEN_TITLES[k].strip().replace("\n", ": "), fontsize=9)
        fig.colorbar(im, ax=a, shrink=0.8, label="photons / px")
        save_hi(fig, out / f"{args.generation}_{k}")
        f = max(1, args.native_scale)
        native = out / f"{args.generation}_{k}_native.png"
        plt.imsave(native, np.kron(imgs[k], np.ones((f, f), dtype=imgs[k].dtype)), cmap="gray_r", vmin=0, vmax=lim[k])
        print(native)
    print(f"{where}; shared scale 0 to {vmax:.1f} photons / px")


def save_hi(fig, path: Path, dpi: int = 600) -> None:
    """figstyle's PDF and PNG, then the PNG again rasterised from the PDF at `dpi` (pdftoppm),
    which keeps the document fonts that a direct Agg PNG at that resolution would lose."""
    import shutil
    import subprocess

    for p in figstyle.save(fig, path):
        print(p)
    plt.close(fig)
    pdf = path.with_suffix(".pdf")
    if shutil.which("pdftoppm") and pdf.is_file():
        subprocess.run(["pdftoppm", "-png", "-r", str(dpi), "-singlefile", str(pdf), str(path)], check=True)


def grid(z, names, kind, args) -> None:
    """The four mosaic spreads' crops of one kind in a 2 x 2 grid, titled by the spread alone."""
    sel = sorted(n for n in names if n.startswith("mos") and n.endswith(kind))
    imgs = [z[f"{n}_crop"] for n in sel]
    if kind == "truth":
        vmin, vmax = 0.0, max([np.percentile(x, 99.9) for x in imgs] + [1e-6])
    else:
        vmin, vmax = np.percentile(imgs[0], 50), np.percentile(imgs[0], 99.9)
    fig, axes = plt.subplots(2, 2, figsize=figstyle.figsize("full", aspect=0.95), layout="constrained")
    for a, n, img in zip(axes.flat, sel, imgs):
        im = a.imshow(img, cmap="gray_r", vmin=vmin, vmax=vmax, interpolation="nearest")
        a.set_xticks([])
        a.set_yticks([])
        a.grid(visible=False)
        a.set_title(f"{int(n[3:6]) / 100:.2f}°", fontsize=8)
    for a in axes.flat[len(sel):]:
        a.axis("off")
    fig.colorbar(im, ax=axes, shrink=0.8, label="photons / px")
    out = OUT / "patches"
    out.mkdir(parents=True, exist_ok=True)
    for p in figstyle.save(fig, out / f"{args.out}_grid_{kind}"):
        print(p)
    plt.close(fig)


def individual(z, names, crop, args) -> None:
    """Each panel's crop alone, on the scales of the combined figure."""
    noisy = [n for n in names if str(z[f"{n}_kind"]) != "noiseless"]
    if noisy:
        r = z[f"{noisy[0]}_crop"]
        lo, hi = np.percentile(r, 50), np.percentile(r, 99.9)
    nl = [z[f"{n}_crop"] for n in names if str(z[f"{n}_kind"]) == "noiseless"]
    shared_hi = max([np.percentile(x, 99.9) for x in nl] + [1e-6])
    where = (f"centred on ({z['centre_xy'][0]:.0f}, {z['centre_xy'][1]:.0f}) px" if "centre_xy" in z.files
             else "beam centre + (500, 500) px")
    out = OUT / "patches"
    out.mkdir(parents=True, exist_ok=True)
    for n in names:
        img = z[f"{n}_crop"]
        noiseless = str(z[f"{n}_kind"]) == "noiseless"
        vmin, vmax = ((0.0, shared_hi if args.shared_noiseless else max(np.percentile(img, 99.9), 1e-6))
                      if noiseless else (lo, hi))
        fig, a = plt.subplots(figsize=figstyle.figsize("full", aspect=0.9), layout="constrained")
        im = a.imshow(img, cmap="gray_r", vmin=vmin, vmax=vmax, interpolation="nearest")
        a.set_xticks([])
        a.set_yticks([])
        a.grid(visible=False)
        label = LABELS.get(n, LABELS.get(n.split("_")[0], n)).replace("\n", " ")
        a.set_title(f"{label}: {crop} x {crop} px, {where}", fontsize=7)
        fig.colorbar(im, ax=a, shrink=0.8, label="photons / px")
        for p in figstyle.save(fig, out / f"{args.out}_{n}"):
            print(p)
        plt.close(fig)
        # one image pixel per detector pixel, same scale, for zooming into large crops
        native = out / f"{args.out}_{n}_native.png"
        plt.imsave(native, img, cmap="gray_r", vmin=vmin, vmax=vmax)
        print(native)


if __name__ == "__main__":
    main()
