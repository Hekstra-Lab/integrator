"""Fit the Laue MLP scale to careless's per-observation Scale by least squares, to test whether it can represent it.

careless config4's Scale_i, merged with our J and our rb merge, gives R-free 0.1709 and a 13-site mean peak of
9.38 on hewl_1118, against 0.1773 and 7.06 for our own trained scale. This script asks whether the scale network
(the run's own `scale_fn` class, rebuilt from its `config_log.yaml`, optionally with another width or depth) can
represent careless's scale at all, separately from whether our training finds it.

The target is t_i = log Scale_i on the observations `anomalous_eda.py obs --write-matched` matched one-to-one.
Any factor common to all observations of a reflection is absorbed by its merged intensity, so the loss is the
within-reflection residual

    r_i = (f(x_i) - t_i) - mean_{j in h(i)} (f(x_j) - t_j),     h = asu_id (Friedel-separate),

minimised over the scale network's parameters by full-batch Adam. A random 10% of reflections is held out; the
per-image offsets those reflections share with training reflections are fitted on the training ones. Reported
for each variant, on training and held-out reflections:

    rms_within     sqrt(mean r_i^2)
    frac_explained 1 - mean r_i^2 / mean (t_i - mean_h t)^2

and, with --ckpt, the same two for the run's own trained scale, unfitted (variant `trained`).

For the FIRST fitted variant, --write-scale writes its scale on every matched observation (refl_ids, scale_fit),
which `anomalous_eda.py obs --extra-scale` merges our J with, and --save-state writes its state as a checkpoint
whose keys are `scale_fn.*`, which `init_from_checkpoint` loads into a run of the same config before training.

Usage (cluster, integrator-cuda-dev, one GPU):

    python scripts/poly/fit_scale_to_careless.py --run <run_dir> --matched matched.csv \\
        [--ckpt <run_dir>/files/checkpoints/epoch=0059.ckpt] [--variants run 64x5 32x10] --out fit.csv \\
        [--write-scale scale_fit.csv] [--save-state scale_fit.ckpt]
"""

import argparse
import copy
from pathlib import Path

import numpy as np
import polars as pl
import torch
import yaml

from integrator.utils.factory_utils import construct_integrator


def build_scale(cfg: dict, hidden: int | None, layers: int | None):
    cfg = copy.deepcopy(cfg)
    a = cfg["integrator"]["args"]
    if hidden is not None:
        a["scale_mlp_hidden"] = hidden
    if layers is not None:
        a["scale_mlp_layers"] = layers
    return construct_integrator(cfg).scale_fn


def within(v: torch.Tensor, g: torch.Tensor, n_g: int) -> torch.Tensor:
    """v minus its mean over each group g."""
    s = torch.zeros(n_g, device=v.device, dtype=v.dtype).index_add_(0, g, v)
    c = torch.zeros(n_g, device=v.device, dtype=v.dtype).index_add_(0, g, torch.ones_like(v))
    return v - (s / c)[g]


def log_scale(sf, cols, chunk: int = 400_000) -> torch.Tensor:
    out = []
    for i in range(0, cols[0].numel(), chunk):
        s = sf(*(c[i:i + chunk] for c in cols))
        out.append(torch.log(s.clamp_min(1e-30)))
    return torch.cat(out)


def score(f, t, g, n_g, m) -> dict:
    r = within(f[m] - t[m], g[m], n_g)
    tw = within(t[m], g[m], n_g)
    return {"rms_within": float(r.pow(2).mean().sqrt()), "frac_explained": float(1 - r.pow(2).mean() / tw.pow(2).mean())}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", type=Path, required=True, help="run dir holding config_log.yaml")
    ap.add_argument("--matched", type=Path, required=True, help="anomalous_eda.py obs --write-matched csv")
    ap.add_argument("--ckpt", type=Path, default=None, help="also score the run's trained scale from this checkpoint")
    ap.add_argument("--variants", nargs="+", default=["run", "64x5", "32x10"],
                    help="'run' (the run's own width and depth) or <hidden>x<layers>")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--holdout", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--write-scale", type=Path, default=None,
                    help="csv of the first fitted variant's scale on every matched observation: refl_ids, scale_fit")
    ap.add_argument("--save-state", type=Path, default=None,
                    help="the first fitted variant's state, keys scale_fn.*, for init_from_checkpoint")
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = yaml.safe_load(open(args.run / "config_log.yaml"))
    m = pl.read_csv(args.matched)
    ref = torch.load(Path(cfg["data_loader"]["args"]["data_dir"]) / "metadata_merge.pt", weights_only=False)
    idx = torch.as_tensor(m["refl_ids"].to_numpy(), dtype=torch.long)
    cols = [ref[k][idx].float().to(dev) for k in ("wavelength", "xyzcal.px.0", "xyzcal.px.1", "d", "image_num")]
    t = torch.as_tensor(np.log(m["Scale"].to_numpy()), dtype=torch.float32, device=dev)
    _, g_np = np.unique(m["asu_id"].to_numpy(), return_inverse=True)
    g = torch.as_tensor(g_np, dtype=torch.long, device=dev)
    n_g = int(g.max()) + 1
    rng = np.random.default_rng(args.seed)
    held_g = torch.as_tensor(rng.random(n_g) < args.holdout, device=dev)
    test = held_g[g]
    train = ~test
    print(f"{m.height} observations, {n_g} reflections, {int(test.sum())} observations held out; device {dev}")

    rows = []
    if args.ckpt is not None:
        sf = build_scale(cfg, None, None)
        state = torch.load(args.ckpt, map_location="cpu", weights_only=False)["state_dict"]
        print(sf.load_state_dict({k[len("scale_fn."):]: v for k, v in state.items() if k.startswith("scale_fn.")}))
        sf = sf.to(dev).eval()
        with torch.no_grad():
            f = log_scale(sf, cols)
        for split, mask in (("train", train), ("test", test)):
            rows.append({"variant": "trained", "split": split, "n_params": sum(p.numel() for p in sf.parameters()),
                         **score(f, t, g, n_g, mask)})
        print(rows[-2:])

    for vi, v in enumerate(args.variants):
        hidden, layers = (None, None) if v == "run" else map(int, v.split("x"))
        torch.manual_seed(args.seed)
        sf = build_scale(cfg, hidden, layers).to(dev).train()
        n_params = sum(p.numel() for p in sf.parameters() if p.requires_grad)
        opt = torch.optim.Adam([p for p in sf.parameters() if p.requires_grad], lr=args.lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps)
        ct = [c[train] for c in cols]
        tt, gt = t[train], g[train]
        for step in range(args.steps):
            opt.zero_grad()
            f = torch.log(sf(*ct).clamp_min(1e-30))
            loss = within(f - tt, gt, n_g).pow(2).mean()
            loss.backward()
            opt.step()
            sched.step()
            if step % 500 == 0 or step == args.steps - 1:
                print(f"{v} step {step} rms_within {float(loss.sqrt()):.4f}", flush=True)
        sf.eval()
        with torch.no_grad():
            f = log_scale(sf, cols)
        for split, mask in (("train", train), ("test", test)):
            rows.append({"variant": v, "split": split, "n_params": n_params, **score(f, t, g, n_g, mask)})
        print(rows[-2:], flush=True)
        if vi == 0 and args.write_scale is not None:
            pl.DataFrame({"refl_ids": m["refl_ids"], "scale_fit": torch.exp(f).cpu().numpy().astype(np.float64)}
                         ).write_csv(args.write_scale)
            print(f"wrote {args.write_scale}")
        if vi == 0 and args.save_state is not None:
            torch.save({"state_dict": {f"scale_fn.{k}": t_.detach().cpu() for k, t_ in sf.state_dict().items()}},
                       args.save_state)
            print(f"wrote {args.save_state}")

    out = pl.DataFrame(rows)
    out.write_csv(args.out)
    with pl.Config(tbl_rows=50, float_precision=4):
        print(out)


if __name__ == "__main__":
    main()
