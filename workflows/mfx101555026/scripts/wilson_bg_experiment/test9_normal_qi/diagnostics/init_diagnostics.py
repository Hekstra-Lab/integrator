#!/usr/bin/env python
"""TEST 9 -- initialization diagnostics for the Normal qi posterior. READ-ONLY.

Writes nothing except --out-json. Does not modify production code, configs,
chunks or run directories.

  D1  one real batch, Test 9 model at init (torch seed --seed):
        encoder features (spread across reflections), qi.loc / qi.mean /
        qi.scale, qbg mean, rate, prior mu, data scale
  D2  SAME weights loaded into the Test 8-Claude model (FoldedNormal qi),
        SAME batch, SAME rsample noise: FoldedNormal mean, rate
  D3  seed sweep: for --n-seeds fresh inits, sign / mean of qi.loc (is the
        "100 % negative" a random sign of a ~constant loc?)
  D4  short CPU training trajectories (manual loop that mirrors the Lightning
        step: same loss, Adam from configure_optimizers(), grad-norm clip 1.0)
        on real batches, Test 9 vs Test 8 from the SAME initial weights:
        steps until frac(qi.mean < 0) < 1 %, qi mean trajectory, loss
"""

from __future__ import annotations

import argparse
import json
import sys
from copy import deepcopy
from pathlib import Path

HERE = Path(__file__).resolve().parent
T9 = HERE.parent
T8 = T9.parent / "test8_photon_space"
for p in (T9, T8):
    sys.path.insert(0, str(p))

REF = Path(
    "/sdf/home/t/thaoh/s3df_practice/integrator/workflows/mfx101555026/configs/"
    "mfx_chunked_sqrt_squareplus_full_test8_claude_minvar1.yaml"
)


def stats(t):
    t = t.detach().double().flatten()
    return {"mean": float(t.mean()), "min": float(t.min()), "max": float(t.max()),
            "std": float(t.std())}


def fmt(name, s):
    print(f"  {name:<34} mean={s['mean']:+.4g}  min={s['min']:+.4g}  "
          f"max={s['max']:+.4g}  std={s['std']:.3g}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--chunk-dir-override", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-seeds", type=int, default=20)
    ap.add_argument("--train-steps", type=int, default=0)
    ap.add_argument("--n-chunks", type=int, default=3)
    ap.add_argument("--out-json", default=None)
    a = ap.parse_args()

    import torch
    import torch.nn.functional as F

    import run_test8
    import run_test9
    from integrator.data_loaders.chunked_data_module import ChunkedDataset
    from integrator.utils import (
        apply_dataset_defaults, construct_data_loader, construct_integrator,
        inject_binning_labels, load_config, prepare_per_bin_priors,
        resolve_config,
    )

    run_test9.inject_test9_into_registry()
    run_test8._inject_test8_loss_into_registry()
    torch.set_num_threads(max(1, torch.get_num_threads()))

    def cfg_of(path):
        c = load_config(str(path))
        if a.chunk_dir_override:
            c["data_loader"]["args"]["chunk_dir"] = a.chunk_dir_override
        return resolve_config(apply_dataset_defaults(c))

    cfg9, cfg8 = cfg_of(a.config), cfg_of(REF)
    prepare_per_bin_priors(cfg9)
    dl = construct_data_loader(cfg9)
    dl.setup()
    inject_binning_labels(dl, cfg9)
    inject_binning_labels(dl, cfg8)
    for c in (cfg9, cfg8):
        c["loss"]["args"]["n_images"] = dl.n_images

    picks = sorted(dl.chunk_dirs)
    picks = [picks[i * len(picks) // a.n_chunks] for i in range(a.n_chunks)]
    torch.manual_seed(1234)
    batches = []
    for p in picks:
        it = iter(ChunkedDataset(chunk_dirs=[p], numeric_columns=dl.numeric_columns,
                                 string_columns=[], filter_key="is_train",
                                 shuffle_chunks=True, shuffle_within=True,
                                 batch_size=dl.batch_size))
        batches += [next(it), next(it)]
    batch = batches[0]
    counts, shoebox, mask, meta = batch
    R = {"seed": a.seed, "batch_rows": int(counts.shape[0]), "chunks": [p.name for p in picks]}

    def build(cfg, seed):
        torch.manual_seed(seed)
        return construct_integrator(deepcopy(cfg))

    # ------------------------------------------------------------ D1
    print(f"\n=== D1 Test 9 model at init (seed {a.seed}), one real batch of {counts.shape[0]} ===")
    i9 = build(cfg9, a.seed)
    i9.eval()
    with torch.no_grad():
        sb = (shoebox * mask).reshape(shoebox.shape[0], 1, *i9.shoebox_shape)
        xk, xr = i9.encoders["k_i"](sb), i9.encoders["r_i"](sb)
        torch.manual_seed(99)
        o9 = i9(*batch)
    q9 = o9["qi"]
    rate9 = o9["forward_out"]["rates"]
    gain = 12.398419843320026 / meta["wavelength"]
    cph = counts / gain[:, None]
    d = meta["d"]
    tau = i9.loss._get_tau(meta, 1 / (4 * d.clamp(min=1e-6) ** 2), d.device)
    mu = 1 / tau.clamp(min=i9.loss.eps)
    W = i9.surrogates["qi"].linear_loc
    contrib_w = (xk @ W.weight.T).flatten()
    feat_cv = (xk.std(0) / xk.mean(0).abs().clamp(min=1e-12))
    print(f"  qi.linear_loc.bias = {float(W.bias):+.4f}   "
          f"|w| = {float(W.weight.norm()):.4f}")
    fmt("x_k_i (encoder feature) per-feature", stats(xk.mean(0)))
    print(f"  x_k_i: frac exact zeros (ReLU) = {float((xk == 0).float().mean()):.3f}; "
          f"median per-feature CV across reflections = {float(feat_cv.median()):.3f}")
    fmt("w . x_k_i (loc minus bias)", stats(contrib_w))
    fmt("qi.loc", stats(q9.loc))
    fmt("qi.mean (Normal) == loc", stats(q9.mean))
    fmt("qi.scale", stats(q9.scale))
    fmt("qbg.mean (photons/pixel)", stats(o9["qbg"].mean))
    fmt("rate samples (photons)", stats(rate9))
    fmt("prior mu = 1/tau (photons)", stats(mu))
    fmt("counts_ph per pixel", stats(cph))
    sig = (cph * mask.squeeze(-1)).sum(1) - o9["qbg"].mean * mask.squeeze(-1).sum(1)
    fmt("data: sum(counts_ph) - qbg*npix", stats(sig))
    fmt("intensity.sum.value (DIALS, photons)", stats(meta["intensity.sum.value"]))
    frac_loc_neg = float((q9.loc < 0).float().mean())
    frac_rate_neg = float((rate9 < 0).float().mean())
    zI = q9.rsample([200])
    print(f"  frac qi.loc<0 = {frac_loc_neg:.4f}   frac rate<0 = {frac_rate_neg:.4f}   "
          f"frac qi samples<0 = {float((zI < 0).float().mean()):.4f}")
    R["D1"] = {k: stats(v) for k, v in {
        "qi_loc": q9.loc, "qi_mean": q9.mean, "qi_scale": q9.scale,
        "qbg_mean": o9["qbg"].mean, "rate": rate9, "prior_mu": mu,
        "w_dot_x": contrib_w, "data_signal_ph": sig}.items()}
    R["D1"].update(bias=float(W.bias), frac_loc_neg=frac_loc_neg,
                   frac_rate_neg=frac_rate_neg)

    # ------------------------------------------------------------ D2
    print("\n=== D2 SAME weights in the Test 8 FoldedNormal model, SAME batch + noise ===")
    i8 = build(cfg8, a.seed + 10_000)
    missing = i8.load_state_dict(i9.state_dict(), strict=True)
    i8.eval()
    with torch.no_grad():
        torch.manual_seed(99)
        o8 = i8(*batch)
    q8 = o8["qi"]
    rate8 = o8["forward_out"]["rates"]
    print(f"  load_state_dict strict: {missing}")
    print(f"  type(qi): Test 9 {type(q9).__name__}, Test 8 {type(q8).__name__}")
    print(f"  identical loc/scale: {torch.equal(q8.loc, q9.loc) and torch.equal(q8.scale, q9.scale)}")
    fmt("Test 8 FoldedNormal qi.mean", stats(q8.mean))
    fmt("Test 9 Normal qi.mean", stats(q9.mean))
    fmt("Test 8 rate", stats(rate8))
    fmt("Test 9 rate", stats(rate9))
    print(f"  qbg identical: {torch.equal(o8['qbg'].mean, o9['qbg'].mean)}; "
          f"rate9 - rate8 mean = {float((rate9 - rate8).mean()):+.4g}")
    R["D2"] = {"fn_qi_mean": stats(q8.mean), "n_qi_mean": stats(q9.mean),
               "fn_rate": stats(rate8), "n_rate": stats(rate9),
               "same_loc_scale": bool(torch.equal(q8.loc, q9.loc))}

    # ------------------------------------------------------------ D3
    print(f"\n=== D3 seed sweep ({a.n_seeds} fresh inits, same batch) ===")
    sweep = []
    for s in range(a.n_seeds):
        m = build(cfg9, s)
        m.eval()
        with torch.no_grad():
            q = m(*batch)["qi"]
        fnm = (q.scale * (2 / torch.pi) ** 0.5 * torch.exp(-(q.loc / (2**0.5 * q.scale)) ** 2)
               + q.loc * torch.erf(q.loc / (2**0.5 * q.scale)))
        r = {"seed": s, "frac_neg": float((q.loc < 0).float().mean()),
             "loc_mean": float(q.loc.mean()), "loc_std": float(q.loc.std()),
             "bias": float(m.surrogates["qi"].linear_loc.bias),
             "scale_mean": float(q.scale.mean()), "folded_mean": float(fnm.mean())}
        sweep.append(r)
        print(f"  seed {s:2d}: frac loc<0={r['frac_neg']:.3f}  loc mean={r['loc_mean']:+.3f} "
              f"std={r['loc_std']:.3f}  bias={r['bias']:+.3f}  scale={r['scale_mean']:.3f}  "
              f"FoldedNormal mean={r['folded_mean']:.3f}")
    fr = [r["frac_neg"] for r in sweep]
    print(f"  seeds with >99% negative: {sum(f > 0.99 for f in fr)}/{len(fr)}; "
          f"with <1% negative: {sum(f < 0.01 for f in fr)}/{len(fr)}; mixed: "
          f"{sum(0.01 <= f <= 0.99 for f in fr)}")
    R["D3"] = sweep

    # ------------------------------------------------------------ D4
    if a.train_steps > 0:
        print(f"\n=== D4 short CPU training from the SAME init (seed {a.seed}), "
              f"{a.train_steps} steps, {len(batches)} real batches cycled ===")

        def run(model, label):
            model.train()
            opt = model.configure_optimizers()
            opt = opt["optimizer"] if isinstance(opt, dict) else opt
            traj = []
            for t in range(a.train_steps + 1):
                b = batches[t % len(batches)]
                o = model(*b)
                fo = o["forward_out"]
                ld = model.loss(rate=fo["rates"], counts=fo["counts"], qp=o["qp"],
                                qi=o["qi"], qbg=o["qbg"], mask=fo["mask"],
                                group_labels=b[3]["group_label"].long(), metadata=b[3])
                qm = o["qi"].mean.detach()
                rec = {"step": t, "loss": float(ld["loss"]), "nll": float(ld["neg_ll_mean"]),
                       "kl_i": float(ld["kl_i_mean"]), "qi_mean": float(qm.mean()),
                       "frac_qi_mean_neg": float((qm < 0).float().mean()),
                       "frac_rate_neg": float((fo["rates"] < 0).float().mean()),
                       "finite": bool(torch.isfinite(ld["loss"]))}
                traj.append(rec)
                if t % max(1, a.train_steps // 10) == 0 or t == a.train_steps:
                    print(f"  [{label}] step {t:4d}: loss={rec['loss']:.1f} nll={rec['nll']:.1f} "
                          f"kl_i={rec['kl_i']:.3f} qi_mean={rec['qi_mean']:+.3f} "
                          f"frac qi_mean<0={rec['frac_qi_mean_neg']:.3f} "
                          f"frac rate<0={rec['frac_rate_neg']:.4f}")
                if t == a.train_steps:
                    break
                opt.zero_grad()
                ld["loss"].backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            first = next((r["step"] for r in traj if r["frac_qi_mean_neg"] < 0.01), None)
            print(f"  [{label}] first step with frac qi_mean<0 < 1%: {first}; "
                  f"all losses finite: {all(r['finite'] for r in traj)}")
            return {"traj": traj, "first_step_neg_lt_1pct": first}

        sd = deepcopy(i9.state_dict())
        m9 = build(cfg9, a.seed); m9.load_state_dict(sd)
        m8 = build(cfg8, a.seed); m8.load_state_dict(sd)
        R["D4"] = {"test9": run(m9, "T9 Normal"), "test8": run(m8, "T8 Folded")}

    if a.out_json:
        Path(a.out_json).write_text(json.dumps(R, indent=2))
        print(f"\nwrote {a.out_json}")


if __name__ == "__main__":
    main()
