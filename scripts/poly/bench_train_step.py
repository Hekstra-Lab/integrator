"""Seconds per training step of a config, split into data loading and GPU compute, at several mc_samples.

Builds the integrator and the data module with `integrator.cli.train`'s own setup (dataset defaults, resolved
config, priors, binning labels, TF32 matmuls), and for each value in
--mc-samples times, after --warmup steps:

    loader   iterating the train DataLoader and moving each batch to the GPU, no model
    compute  forward + backward + Adam step (gradient clipping as the config's trainer) on ONE batch held on the GPU
    full     both together, as a training loop runs them

each over --steps steps with torch.cuda.synchronize() around the timed region, plus the peak GPU memory of the
compute loop. One CSV row per (mc_samples, phase); `full` > `compute` means the loader is not hidden behind compute.
The model starts from initialisation, so the numbers describe the cost of a step, not of a trained model.

    python scripts/poly/bench_train_step.py --config configs/poly/<arm>.yaml --mc-samples 50 8 1 --out bench.csv
    [--compile] [--batch-size N]

Under nsys: nsys profile -t cuda,nvtx -o <out> python scripts/poly/bench_train_step.py ... --steps 30; each timed
phase is wrapped in an NVTX range named "<phase> mc=<n>".
"""

from __future__ import annotations

import argparse
import copy
import csv
import time
from pathlib import Path

import torch

from integrator.utils import (
    apply_dataset_defaults,
    construct_data_loader,
    construct_integrator,
    inject_binning_labels,
    load_config,
    prepare_bg_prior,
    prepare_global_priors,
    prepare_per_bin_priors,
    prepare_profile_basis,
    resolve_config,
)


def to_device(x, device):
    if torch.is_tensor(x):
        return x.to(device, non_blocking=True)
    if isinstance(x, dict):
        return {k: to_device(v, device) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(to_device(v, device) for v in x)
    return x


def timed(fn, n: int, label: str) -> float:
    torch.cuda.synchronize()
    torch.cuda.nvtx.range_push(label)
    t0 = time.perf_counter()
    for i in range(n):
        fn(i)
    torch.cuda.synchronize()
    torch.cuda.nvtx.range_pop()
    return (time.perf_counter() - t0) / n


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--mc-samples", type=int, nargs="+", default=[50])
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--compile", action="store_true", help="torch.compile the model's _step")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    torch.set_float32_matmul_precision("high")  # as integrator.cli.train
    dev = torch.device("cuda")
    base = resolve_config(apply_dataset_defaults(load_config(a.config)))
    if a.batch_size:
        base["data_loader"]["args"]["batch_size"] = a.batch_size
    prepare_profile_basis(base)
    prepare_bg_prior(base)
    prepare_per_bin_priors(base)
    prepare_global_priors(base)
    t0 = time.perf_counter()
    dm = construct_data_loader(base)
    dm.setup()
    inject_binning_labels(dm, base)
    print(f"data setup {time.perf_counter() - t0:.1f} s", flush=True)
    clip = (base.get("trainer") or {}).get("gradient_clip_val")

    def batches():
        while True:
            yield from dm.train_dataloader()

    rows = []
    it = batches()
    for _ in range(a.warmup):
        to_device(next(it), dev)
    t_load = timed(lambda i: to_device(next(it), dev), a.steps, "loader")
    rows.append(dict(mc_samples="", phase="loader", s_per_step=t_load, peak_gb=""))
    print(f"loader            {t_load * 1e3:8.1f} ms/step", flush=True)

    for mc in a.mc_samples:
        cfg = copy.deepcopy(base)
        cfg["integrator"]["args"]["mc_samples"] = mc
        torch.manual_seed(0)
        model = construct_integrator(cfg).to(dev).train()
        opt = model._build_optimizer()
        step_fn = torch.compile(model._step) if a.compile else model._step
        fixed = to_device(next(it), dev)

        def train_on(batch):
            opt.zero_grad(set_to_none=True)
            loss = step_fn(batch, "train")["loss"]
            loss.backward()
            if clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            opt.step()

        for _ in range(a.warmup):
            train_on(fixed)
        torch.cuda.reset_peak_memory_stats()
        t_comp = timed(lambda i: train_on(fixed), a.steps, f"compute mc={mc}")
        peak = torch.cuda.max_memory_allocated() / 2**30
        t_full = timed(lambda i: train_on(to_device(next(it), dev)), a.steps, f"full mc={mc}")
        for phase, t in (("compute", t_comp), ("full", t_full)):
            rows.append(dict(mc_samples=mc, phase=phase, s_per_step=t, peak_gb=f"{peak:.2f}" if phase == "compute" else ""))
        print(f"mc={mc:<3d} compute {t_comp * 1e3:8.1f} ms/step  full {t_full * 1e3:8.1f} ms/step  peak {peak:.1f} GB",
              flush=True)
        del model, opt
        torch.cuda.empty_cache()

    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["mc_samples", "phase", "s_per_step", "peak_gb"])
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
