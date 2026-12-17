#!/usr/bin/env python
"""TEST 9 -- Phase A: non-finite-gradient diagnosis of the failed full-data run
(job 43348975, NaN qbg concentration at true epoch 9, batch 6669). READ-ONLY.

Never trains, never calls optimizer.step(), never writes outside --out-dir.
Checkpoints / run dirs / chunks are only read. No production, Test 8 or Test 9
model/loss/config file is modified; models are rebuilt from the UNCHANGED
configs with the same runtime registry injection as run_test9.py / run_test8.py.

Parts (--parts, default all):
  ckpts   P1  every checkpoint of the Test 9 run and the Test 8-Claude run:
              stored epoch, global_step (== (epoch+1)*steps_per_epoch),
              all state_dict tensors finite, Adam state finite, frozen B/G
              finite and == cctbx artifact. Test 8 true epoch 8 chosen by
              STORED ck["epoch"].
  prior   P0  full-data scan of every TRAIN reflection's Wilson prior
              mu = 1/tau (float32, exactly as _get_tau + Test 9 prior), using
              the frozen B/G from the Test 9 epoch-8 checkpoint.
  batches P2/P3/P4  N real training batches (same batches for T9 and T8),
              weights frozen (no optimizer). Per batch: forward stats, per
              term (nll, kl_i, kl_bg, kl_prf, penalty, total) gradient
              finiteness + norms, per-module norms of the total gradient,
              the Lightning grad-norm clip outcome.
  stress  P5  batches built from the most extreme reflections seen in P2
              (smallest qi scale, largest qbg concentration, largest rate,
              smallest prior scale, ...), each re-run with many MC draws.
  synth   P5b synthetic float32 grids on the device: Normal-Normal KL vs mu,
              Gamma(k, r) rsample + KL gradients, photon Normal likelihood.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from copy import deepcopy
from pathlib import Path

HERE = Path(__file__).resolve().parent
T9 = HERE.parent
T8 = T9.parent / "test8_photon_space"
for p in (T9, T8):
    sys.path.insert(0, str(p))

REPO = Path("/sdf/home/t/thaoh/s3df_practice/integrator")
CFG_DIR = REPO / "workflows/mfx101555026/configs"
CFG9 = CFG_DIR / "mfx_chunked_sqrt_squareplus_full_test9_normal_qi.yaml"
CFG8 = CFG_DIR / "mfx_chunked_sqrt_squareplus_full_test8_claude_minvar1.yaml"
BASE = Path("/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx")
RUN9 = BASE / "runs/collision_train_predict_full_test9_normal_qi"
RUN8 = BASE / "runs/collision_train_predict_full_test8_claude_minvar1"
STEPS_PER_EPOCH = 46059
PLANCK = 12.398419843320026

T0 = time.time()


def install_shm_manager_shim() -> None:
    """Process-local workaround, NO file written: the integrator-cuda-dev env
    lost torch/bin/torch_shm_manager (and other unaccessed files) in a
    scratch deletion on 2026-11-05 13:04-13:06, so `import torch` raises in
    torch._manager_path(). That binary is only used for DataLoader worker
    shared memory, which this script does not use. Pretend it exists while
    torch is imported, then restore os.path.exists."""
    import os

    real = os.path.exists
    os.path.exists = lambda p: True if str(p).endswith("torch_shm_manager") else real(p)
    try:
        import torch  # noqa: F401
    finally:
        os.path.exists = real


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


def f(x):
    x = float(x)
    return x if math.isfinite(x) else str(x)


# ============================================================ P1 checkpoints
def ckpt_checks(run_dir: Path, art: dict, label: str) -> dict:
    import numpy as np
    import torch
    import torch.nn.functional as F

    ck_dir = run_dir / "files/checkpoints"
    out = {"dir": str(ck_dir), "files": {}}
    for p in sorted(ck_dir.glob("*.ckpt")):
        if p.is_symlink() or p.name == "last.ckpt":
            out.setdefault("symlinks", {})[p.name] = str(p.resolve().name)
            continue
        ck = torch.load(p, map_location="cpu", weights_only=False)
        ep, gs = int(ck["epoch"]), int(ck["global_step"])
        sd = ck["state_dict"]
        bad = {k: int((~torch.isfinite(v)).sum()) for k, v in sd.items()
               if torch.is_floating_point(v) and not torch.isfinite(v).all()}
        maxabs = max(float(v.abs().max()) for v in sd.values()
                     if torch.is_floating_point(v) and v.numel())
        opt_bad, opt_max_v, opt_max_m = 0, 0.0, 0.0
        for o in ck.get("optimizer_states", []):
            for st in o["state"].values():
                for kk in ("exp_avg", "exp_avg_sq"):
                    if kk in st:
                        t = st[kk]
                        opt_bad += int((~torch.isfinite(t)).sum())
                        if kk == "exp_avg_sq":
                            opt_max_v = max(opt_max_v, float(t.abs().max()))
                        else:
                            opt_max_m = max(opt_max_m, float(t.abs().max()))
        kB = [k for k in sd if k.endswith("raw_B_by_image.weight")]
        kG = [k for k in sd if k.endswith("raw_G_by_image.weight")]
        bg = {}
        if kB and kG:
            B = F.softplus(sd[kB[0]].squeeze(-1).double()).numpy()
            G = F.softplus(sd[kG[0]].squeeze(-1).double()).numpy()
            bg = {"finite": bool(np.isfinite(B).all() and np.isfinite(G).all()),
                  "max_abs_dB": float(np.abs(B - art["B_array"]).max()),
                  "max_abs_dG": float(np.abs(G - art["G_array"]).max()),
                  "n": int(len(B))}
        rec = {"stored_epoch": ep, "global_step": gs,
               "expected_global_step": (ep + 1) * STEPS_PER_EPOCH,
               "global_step_ok": gs == (ep + 1) * STEPS_PER_EPOCH,
               "name_matches_stored_epoch": p.name == f"epoch={ep:04d}.ckpt",
               "n_nonfinite_state_tensors": len(bad), "nonfinite_state": bad,
               "max_abs_state_value": maxabs,
               "optimizer_nonfinite_entries": opt_bad,
               "adam_max_exp_avg_sq": opt_max_v, "adam_max_abs_exp_avg": opt_max_m,
               "bg": bg}
        out["files"][p.name] = rec
        log(f"  [{label}] {p.name}: epoch={ep} gs={gs} ok={rec['global_step_ok']} "
            f"nonfinite_state={len(bad)} opt_nonfinite={opt_bad} maxabs={maxabs:.3g} "
            f"dB={bg.get('max_abs_dB', float('nan')):.2e} dG={bg.get('max_abs_dG', float('nan')):.2e}")
        del ck
    by_ep = {}
    for name, r in out["files"].items():
        by_ep.setdefault(r["stored_epoch"], []).append(name)
    out["by_stored_epoch"] = {str(k): v for k, v in sorted(by_ep.items())}
    return out


def ckpt_for_stored_epoch(ck_info: dict, epoch: int) -> Path:
    names = ck_info["by_stored_epoch"].get(str(epoch), [])
    if len(names) != 1:
        raise SystemExit(f"stored epoch {epoch}: {names} in {ck_info['dir']}")
    return Path(ck_info["dir"]) / names[0]


# ============================================================ model / data
def build_env(device):
    import torch

    import run_test8
    import run_test9
    from integrator.utils import (
        apply_dataset_defaults, construct_data_loader, inject_binning_labels,
        load_config, prepare_per_bin_priors, resolve_config,
    )

    run_test9.inject_test9_into_registry()
    run_test8._inject_test8_loss_into_registry()

    def cfg_of(path):
        return resolve_config(apply_dataset_defaults(load_config(str(path))))

    cfg9, cfg8 = cfg_of(CFG9), cfg_of(CFG8)
    prepare_per_bin_priors(cfg9)  # no-op for these loss keys (no writes)
    dl = construct_data_loader(cfg9)
    dl.setup()
    inject_binning_labels(dl, cfg9)
    inject_binning_labels(dl, cfg8)
    for c in (cfg9, cfg8):
        c["loss"]["args"]["n_images"] = dl.n_images
    return cfg9, cfg8, dl


def load_model(cfg, ckpt: Path, device):
    import torch

    from integrator.utils import construct_integrator

    m = construct_integrator(deepcopy(cfg))
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    res = m.load_state_dict(ck["state_dict"], strict=True)
    m.to(device)
    m.train()  # no dropout / batchnorm; mirrors the training step
    return m, {"ckpt": str(ckpt), "stored_epoch": int(ck["epoch"]),
               "global_step": int(ck["global_step"]), "load": str(res)}


def to_dev(batch, device):
    counts, shoebox, mask, meta = batch
    return (counts.to(device), shoebox.to(device), mask.to(device),
            {k: (v.to(device) if hasattr(v, "to") else v) for k, v in meta.items()})


def load_batches(dl, n_batches, per_chunk, seed):
    import random

    import torch

    from integrator.data_loaders.chunked_data_module import ChunkedDataset

    rng = random.Random(seed)
    chunks = sorted(dl.chunk_dirs)
    rng.shuffle(chunks)
    torch.manual_seed(seed)
    # ChunkedDataset shuffles rows with the GLOBAL numpy RNG
    # (np.random.permutation); seed it so cached batches are reproducible
    # (added 2026-11-07; phaseA / phaseA2 batches were NOT reproducible).
    import numpy as np
    np.random.seed(seed % 2**32)
    out, src = [], []
    for c in chunks:
        it = iter(ChunkedDataset(chunk_dirs=[c], numeric_columns=dl.numeric_columns,
                                 string_columns=[], filter_key="is_train",
                                 shuffle_chunks=True, shuffle_within=True,
                                 batch_size=dl.batch_size))
        for _ in range(per_chunk):
            try:
                b = next(it)
            except StopIteration:
                break
            if b[0].shape[0] != dl.batch_size:
                continue
            out.append(b)
            src.append(c.name)
            if len(out) >= n_batches:
                return out, src
    return out, src


# ============================================================ one diag step
TERMS = ("nll", "kl_i", "kl_bg", "kl_prf", "penalty", "total")


def module_group(name):
    parts = name.split(".")
    if parts[0] in ("encoders", "surrogates"):
        return ".".join(parts[:2])
    return parts[0]


def diag_step(model, batch, kind, want_refl=True):
    """Forward + per-term autograd.grad (no .grad accumulation, no step)."""
    import torch
    from torch.distributions import Normal, kl_divergence

    from integrator.model.loss.wilson_loss import _kl_divergence_with_mc_fallback

    counts, shoebox, mask, meta = batch
    out = model(counts, shoebox, mask, meta)
    fo = out["forward_out"]
    qi, qbg, qp = out["qi"], out["qbg"], out["qp"]
    L = model.loss
    ld = L(rate=fo["rates"], counts=fo["counts"], qp=qp, qi=qi, qbg=qbg,
           mask=fo["mask"], group_labels=meta["group_label"].long(), metadata=meta)
    penalty, _ = model._profile_basis_penalty()
    terms = {"nll": ld["neg_ll_mean"], "kl_i": ld["kl_i_mean"],
             "kl_bg": ld["kl_bg_mean"], "kl_prf": ld["kl_prf_mean"],
             "penalty": penalty, "total": ld["loss"] + penalty}

    names, params = zip(*[(n, p) for n, p in model.named_parameters() if p.requires_grad])
    rec = {f"{t}_value": f(v.detach()) for t, v in terms.items()}
    grads_total = None
    for t in TERMS:
        v = terms[t]
        if not v.requires_grad:
            rec[f"{t}_grad_finite"] = True
            rec[f"{t}_grad_norm"] = 0.0
            continue
        gs = torch.autograd.grad(v, params, retain_graph=True, allow_unused=True)
        gs = [torch.zeros_like(p) if g is None else g for g, p in zip(gs, params)]
        nonf = [n for n, g in zip(names, gs) if not torch.isfinite(g).all()]
        norm = torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(g) for g in gs]))
        rec[f"{t}_grad_finite"] = not nonf
        rec[f"{t}_grad_norm"] = f(norm)
        rec[f"{t}_grad_maxabs"] = f(max(float(g.abs().max()) for g in gs))
        if nonf:
            rec[f"{t}_nonfinite_params"] = nonf[:20]
        if t == "total":
            grads_total = gs
    # per-module norms of the total gradient
    grp = {}
    for n, g in zip(names, grads_total):
        grp.setdefault(module_group(n), []).append(torch.linalg.vector_norm(g))
    for k, v in grp.items():
        rec[f"gnorm[{k}]"] = f(torch.linalg.vector_norm(torch.stack(v)))
    # Lightning clip_grad_norm_(1.0) outcome on the total gradient
    tn = torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(g) for g in grads_total]))
    coef = torch.clamp(1.0 / (tn + 1e-6), max=1.0)
    rec["clip_coef"] = f(coef)
    rec["clipped_grad_finite"] = bool(all(torch.isfinite(g * coef).all() for g in grads_total))

    # forward quantities
    with torch.no_grad():
        msk = fo["mask"].squeeze(-1).bool() if fo["mask"].dim() == 3 else fo["mask"].bool()
        gain = L.get_gain(meta, counts.shape[0], fo["rates"])
        cph = fo["counts"] / gain[:, None]
        rate = fo["rates"]  # (B, S, P)
        absres = (rate - cph[:, None, :]).abs()
        absres = torch.where(msk[:, None, :], absres, torch.zeros_like(absres))
        d = meta["d"]
        s_sq = 1.0 / (4.0 * d.clamp(min=1e-6).pow(2))
        tau = L._get_tau(meta, s_sq, d.device)
        mu = 1.0 / tau.clamp(min=L.eps)
        k, r = qbg.concentration, qbg.rate
        fano = 1.0 / r
        loc = qi.loc
        scale = qi.scale
        smin = model.surrogates["qi"].scale_min + model.surrogates["qi"].eps
        # per-reflection replicas (diagnostic only)
        ll = L.observation_model(rate, cph)
        nll_r = -(ll.mean(1) * fo["mask"].squeeze(-1)).sum(1)
        if kind.startswith("t9"):
            kli_r = kl_divergence(qi, Normal(loc=mu, scale=mu)) * L.intensity_kl_weight
        else:
            from torch.distributions import Gamma
            kli_r = _kl_divergence_with_mc_fallback(
                qi, Gamma(torch.ones_like(tau), tau.clamp(min=L.eps)), eps=L.eps
            ) * L.intensity_kl_weight
        qi_mean = qi.mean
        fwd = {"qi_loc": loc, "qi_scale": scale, "qi_mean": qi_mean,
               "qbg_k": k, "qbg_r": r, "qbg_fano": fano, "qbg_mean": qbg.mean,
               "rate": rate, "prior_mu": mu, "tau": tau}
        for nme, t in fwd.items():
            rec[f"{nme}_min"] = f(t.min())
            rec[f"{nme}_max"] = f(t.max())
            rec[f"{nme}_mean"] = f(t.double().mean())
        rec["qi_scale_frac_near_min"] = f((scale < 2.0 * smin).float().mean())
        rec["qi_scale_frac_lt_1e-2"] = f((scale < 1e-2).float().mean())
        rec["qi_loc_frac_neg"] = f((loc < 0).float().mean())
        rec["rate_frac_neg"] = f((rate < 0).float().mean())
        rec["max_abs_rate_minus_counts_ph"] = f(absres.max())
        rec["counts_ph_max"] = f(torch.where(msk, cph, torch.zeros_like(cph)).max())
        rec["nll_refl_max"] = f(nll_r.max())
        rec["kl_i_refl_max"] = f(kli_r.max())
        allq = [loc, scale, k, r, rate, mu] + ([fo["zbg"]] if "zbg" in fo else []) + [v.detach() for v in terms.values()]
        rec["forward_all_finite"] = bool(all(torch.isfinite(t).all() for t in allq))
        refl = None
        if want_refl:
            refl = {
                "qi_scale": scale.float().cpu(),
                "qbg_k": k.float().cpu(),
                "rate_absmax": rate.abs().amax(dim=(1, 2)).float().cpu(),
                "prior_mu": mu.float().cpu(),
                "absres_max": absres.amax(dim=(1, 2)).float().cpu(),
                "qbg_fano": fano.float().cpu(),
                "kl_i": kli_r.float().cpu(),
                "nll": nll_r.float().cpu(),
                "qi_loc_abs": loc.abs().float().cpu(),
                "qi_loc": loc.float().cpu(),
                "qi_mean": qi_mean.float().cpu(),
                "qbg_mean": qbg.mean.float().cpu(),
                "qbg_k_raw": k.float().cpu(),
                "counts_ph_max": torch.where(msk, cph, torch.zeros_like(cph)).amax(1).float().cpu(),
                "counts_ph_min": torch.where(msk, cph, torch.zeros_like(cph)).amin(1).float().cpu(),
                "counts_ph_sum": torch.where(msk, cph, torch.zeros_like(cph)).sum(1).float().cpu(),
                "n_mask": msk.sum(1).float().cpu(),
                "shoebox_max": torch.where(msk, shoebox, torch.zeros_like(shoebox)).amax(1).float().cpu(),
                "dials_I": meta["intensity.sum.value"].float().cpu() / gain.float().cpu()
                if "intensity.sum.value" in meta else torch.full_like(loc, float("nan")).cpu(),
                "d": meta["d"].float().cpu(),
                "image_id": meta["image_id"].float().cpu(),
            }
    return rec, refl


def first_bad_term(rec):
    for t in TERMS[:-1]:
        if not rec.get(f"{t}_grad_finite", True):
            return t
    return None if rec.get("total_grad_finite", True) else "total"


# ============================================================ P2-P4
def run_batches(model, batches, device, kind, seed):
    import torch

    recs, refl = [], {}
    for i, b in enumerate(batches):
        torch.manual_seed(seed + i)
        rec, rf = diag_step(model, to_dev(b, device), kind)
        rec["batch"] = i
        recs.append(rec)
        for k, v in rf.items():
            refl.setdefault(k, []).append(v)
        if i % 50 == 0 or not rec["total_grad_finite"] or not rec["forward_all_finite"]:
            log(f"  [{kind}] batch {i}: loss={rec['total_value']} gnorm={rec['total_grad_norm']} "
                f"finite fwd={rec['forward_all_finite']} grad={rec['total_grad_finite']} "
                f"qi_scale_min={rec['qi_scale_min']:.3g} k_max={rec['qbg_k_max']:.3g} "
                f"mu_min={rec['prior_mu_min']:.3g} rate_max={rec['rate_max']:.3g}")
    refl = {k: torch.cat(v) for k, v in refl.items()}
    return recs, refl


def summarize(recs):
    import numpy as np

    def col(k):
        return np.array([r[k] if isinstance(r[k], (int, float)) else np.nan for r in recs], float)

    S = {"n_batches": len(recs)}
    for t in TERMS:
        S[f"n_nonfinite_grad_{t}"] = int(sum(not r[f"{t}_grad_finite"] for r in recs))
        g = col(f"{t}_grad_norm")
        S[f"{t}_grad_norm_median"] = float(np.nanmedian(g))
        S[f"{t}_grad_norm_max"] = float(np.nanmax(g))
        v = col(f"{t}_value")
        S[f"{t}_value_mean"] = float(np.nanmean(v))
        S[f"{t}_value_max"] = float(np.nanmax(v))
    S["n_forward_nonfinite"] = int(sum(not r["forward_all_finite"] for r in recs))
    S["n_clipped_grad_nonfinite"] = int(sum(not r["clipped_grad_finite"] for r in recs))
    S["first_bad_terms"] = [first_bad_term(r) for r in recs if first_bad_term(r)]
    for k in ("qi_loc", "qi_scale", "qi_mean", "qbg_k", "qbg_r", "qbg_fano", "rate", "prior_mu", "tau"):
        S[f"{k}_min"] = float(np.nanmin(col(f"{k}_min")))
        S[f"{k}_max"] = float(np.nanmax(col(f"{k}_max")))
    for k in ("qi_scale_frac_near_min", "qi_scale_frac_lt_1e-2", "qi_loc_frac_neg", "rate_frac_neg"):
        S[f"{k}_mean"] = float(np.nanmean(col(k)))
        S[f"{k}_max"] = float(np.nanmax(col(k)))
    for k in ("max_abs_rate_minus_counts_ph", "counts_ph_max", "nll_refl_max", "kl_i_refl_max"):
        S[k] = float(np.nanmax(col(k)))
    gk = sorted({k for r in recs for k in r if k.startswith("gnorm[")})
    S["module_grad_norm_median"] = {k: float(np.nanmedian(col(k))) for k in gk}
    S["module_grad_norm_max"] = {k: float(np.nanmax(col(k))) for k in gk}
    S["frac_batches_clipped"] = float(np.mean(col("clip_coef") < 1.0))
    return S


# ============================================================ P6 sweep
def sweep(model, dl, device, kind, n_max, seed, out_dir):
    """Stream the real (shuffled, multi-worker) train loader; forward + ONE
    total-loss autograd.grad per batch (no step). Rare-event search: on the
    first non-finite loss/grad, save the batch and run the per-term diag on
    it with the SAME MC seed."""
    import numpy as np
    import torch

    names, params = zip(*[(n, p) for n, p in model.named_parameters() if p.requires_grad])
    keep = {k: [] for k in ("loss", "gnorm", "qi_scale_min", "qi_loc_absmax", "qbg_k_max",
                            "qbg_fano_min", "rate_absmax", "prior_mu_min", "kl_i_max_refl")}
    bad = []
    t0 = time.time()
    for i, b in enumerate(dl.train_dataloader()):
        if i >= n_max:
            break
        b = to_dev(b, device)
        torch.manual_seed(seed + 7_000_000 + i)
        counts, shoebox, mask, meta = b
        out = model(counts, shoebox, mask, meta)
        fo = out["forward_out"]
        L = model.loss
        ld = L(rate=fo["rates"], counts=fo["counts"], qp=out["qp"], qi=out["qi"], qbg=out["qbg"],
               mask=fo["mask"], group_labels=meta["group_label"].long(), metadata=meta)
        pen, _ = model._profile_basis_penalty()
        tot = ld["loss"] + pen
        gs = torch.autograd.grad(tot, params, allow_unused=True)
        gn = torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(g) for g in gs if g is not None]))
        with torch.no_grad():
            d = meta["d"]
            tau = L._get_tau(meta, 1.0 / (4.0 * d.clamp(min=1e-6).pow(2)), d.device)
            mu = 1.0 / tau.clamp(min=L.eps)
            qi = out["qi"]
            vals = {"loss": tot, "gnorm": gn, "qi_scale_min": qi.scale.min(),
                    "qi_loc_absmax": qi.loc.abs().max(), "qbg_k_max": out["qbg"].concentration.max(),
                    "qbg_fano_min": (1.0 / out["qbg"].rate).min(), "rate_absmax": fo["rates"].abs().max(),
                    "prior_mu_min": mu.min()}
            if kind == "t9":
                from torch.distributions import Normal, kl_divergence
                vals["kl_i_max_refl"] = kl_divergence(qi, Normal(mu, mu)).max()
            else:
                vals["kl_i_max_refl"] = torch.tensor(float("nan"))
            for k, v in vals.items():
                keep[k].append(float(v))
        if not (math.isfinite(keep["loss"][-1]) and math.isfinite(keep["gnorm"][-1])):
            log(f"  [{kind} sweep] NON-FINITE at batch {i}: loss={keep['loss'][-1]} gnorm={keep['gnorm'][-1]}")
            cpu = [t.cpu() for t in b[:3]]
            np.savez(out_dir / f"sweep_{kind}_bad_batch_{i}.npz", counts=cpu[0].numpy(),
                     shoebox=cpu[1].numpy(), mask=cpu[2].numpy(),
                     **{f"meta_{k}": v.cpu().numpy() for k, v in meta.items() if hasattr(v, "cpu")})
            torch.manual_seed(seed + 7_000_000 + i)
            rec, _ = diag_step(model, b, kind, want_refl=False)
            rec["batch"] = i
            bad.append(rec)
            if len(bad) >= 3:
                break
        if i % 2000 == 0:
            log(f"  [{kind} sweep] batch {i}  {i / max(time.time() - t0, 1e-9):.1f} it/s  "
                f"gnorm max so far={np.nanmax(keep['gnorm']):.3g}  kl_i refl max={np.nanmax(keep['kl_i_max_refl']) if kind == 't9' else float('nan'):.3g}")
    arr = {k: np.array(v, float) for k, v in keep.items()}
    S = {"n_batches": int(len(arr["loss"])), "n_nonfinite": len(bad), "bad": bad,
         "elapsed_s": time.time() - t0}
    for k, v in arr.items():
        fin = v[np.isfinite(v)]
        S[k] = {"min": float(fin.min()) if fin.size else None, "max": float(fin.max()) if fin.size else None,
                "median": float(np.median(fin)) if fin.size else None,
                "p99.9": float(np.quantile(fin, 0.999)) if fin.size else None}
    import polars as pl
    pl.DataFrame(arr).write_csv(out_dir / f"p6_sweep_{kind}.csv")
    return S


# ============================================================ P5 stress
CRITERIA = {  # name: (refl key, largest?)
    "smallest_qi_scale": ("qi_scale", False),
    "largest_qbg_k": ("qbg_k", True),
    "smallest_qbg_fano": ("qbg_fano", False),
    "largest_rate": ("rate_absmax", True),
    "smallest_prior_mu": ("prior_mu", False),
    "largest_abs_residual": ("absres_max", True),
    "largest_kl_i": ("kl_i", True),
    "largest_nll": ("nll", True),
    "largest_abs_qi_loc": ("qi_loc_abs", True),
    "most_negative_qi_mean": ("qi_mean", False),
}

EXTREME_COLS = ("qi_loc", "qi_mean", "qi_scale", "qbg_mean", "qbg_k_raw", "qbg_fano", "prior_mu",
                "kl_i", "nll", "rate_absmax", "absres_max", "counts_ph_max", "counts_ph_min",
                "counts_ph_sum", "n_mask", "shoebox_max", "dials_I", "d", "image_id")


def extremes_table(refls, top, out_dir):
    """Top reflections per criterion (selected on each model), with BOTH
    models' outputs for the same reflection (same cached batches)."""
    import polars as pl
    import torch

    rows = []
    for sel in ("t9", "t8"):
        for name, (key, largest) in CRITERIA.items():
            v = refls[sel][key]
            order = torch.argsort(v, descending=largest)[:top]
            for rank, i in enumerate(order.tolist()):
                r = {"selected_on": sel, "criterion": name, "rank": rank, "flat_index": i}
                for kind in ("t9", "t8"):
                    for c in EXTREME_COLS:
                        r[f"{kind}_{c}"] = float(refls[kind][c][i])
                rows.append(r)
    df = pl.DataFrame(rows)
    df.write_csv(out_dir / "p5_extreme_reflections.csv")
    # population reference (all cached reflections)
    pop = {}
    for kind in ("t9", "t8"):
        for c in ("qi_mean", "qi_scale", "counts_ph_max", "counts_ph_sum", "dials_I", "kl_i", "nll"):
            t = refls[kind][c].double()
            pop[f"{kind}_{c}"] = {"median": float(t.median()), "p99": float(t.quantile(0.99)) if t.numel() < 16_000_000 else None,
                                  "min": float(t.min()), "max": float(t.max())}
    t9m = refls["t9"]["qi_mean"]
    pop["t9_frac_qi_mean_lt"] = {str(x): float((t9m < x).double().mean()) for x in (0, -10, -100, -1000)}
    pop["t9_n_qi_mean_lt_-1000"] = int((t9m < -1000).sum())
    return pop


def gather(batches, idx, bs):
    import torch

    rows = [(int(i) // bs, int(i) % bs) for i in idx]
    c = torch.stack([batches[b][0][r] for b, r in rows])
    s = torch.stack([batches[b][1][r] for b, r in rows])
    m = torch.stack([batches[b][2][r] for b, r in rows])
    meta = {k: torch.stack([batches[b][3][k][r] for b, r in rows])
            for k in batches[0][3] if hasattr(batches[0][3][k], "shape")}
    return c, s, m, meta


def stress(model, batches, refl, device, kind, n_rep, bs, seed):
    import torch

    res = {}
    union = []
    for name, (key, largest) in CRITERIA.items():
        v = refl[key]
        order = torch.argsort(v, descending=largest)
        idx = order[:bs]
        union.append(order[: bs // len(CRITERIA) + 1])
        res[name] = _stress_one(model, gather(batches, idx, bs), device, kind, n_rep, seed,
                                extreme=(float(v[order[0]]), float(v[order[bs - 1]])))
        log(f"  [{kind}] stress {name}: extreme={res[name]['extreme']} "
            f"nonfinite grad {res[name]['n_nonfinite_total']}/{n_rep} "
            f"fwd {res[name]['n_nonfinite_forward']}/{n_rep} "
            f"max gnorm={res[name]['max_total_grad_norm']:.3g} first_bad={res[name]['first_bad_terms'][:5]}")
    u = torch.unique(torch.cat(union))[:bs]
    if len(u) < bs:
        u = torch.cat([u, u[: bs - len(u)]])
    res["union_extremes"] = _stress_one(model, gather(batches, u, bs), device, kind, n_rep, seed)
    log(f"  [{kind}] stress union: nonfinite grad {res['union_extremes']['n_nonfinite_total']}/{n_rep}")
    return res


def _stress_one(model, batch, device, kind, n_rep, seed, extreme=None):
    import numpy as np
    import torch

    b = to_dev(batch, device)
    recs = []
    for j in range(n_rep):
        torch.manual_seed(seed + 100_000 + j)
        rec, _ = diag_step(model, b, kind, want_refl=False)
        recs.append(rec)
    g = np.array([r["total_grad_norm"] if isinstance(r["total_grad_norm"], float) else np.inf for r in recs])
    out = {"n_rep": n_rep, "extreme": extreme,
           "n_nonfinite_total": int(sum(not r["total_grad_finite"] for r in recs)),
           "n_nonfinite_forward": int(sum(not r["forward_all_finite"] for r in recs)),
           "n_nonfinite_by_term": {t: int(sum(not r[f"{t}_grad_finite"] for r in recs)) for t in TERMS},
           "first_bad_terms": [first_bad_term(r) for r in recs if first_bad_term(r)],
           "max_total_grad_norm": float(np.max(g)),
           "median_total_grad_norm": float(np.median(g)),
           "max_term_grad_norm": {t: max((r[f"{t}_grad_norm"] if isinstance(r[f"{t}_grad_norm"], float) else float("inf")) for r in recs) for t in TERMS},
           "rate_max": max(r["rate_max"] if isinstance(r["rate_max"], float) else float("inf") for r in recs),
           "qbg_k_max": recs[0]["qbg_k_max"], "qi_scale_min": recs[0]["qi_scale_min"],
           "prior_mu_min": recs[0]["prior_mu_min"]}
    bad = [r for r in recs if not r["total_grad_finite"] or not r["forward_all_finite"]]
    if bad:
        out["example_bad"] = {k: v for k, v in bad[0].items() if "nonfinite" in k or "finite" in k}
    return out


# ============================================================ P5b synthetic
def synthetic(device, bg_conc, bg_rate, obs):
    import torch
    from torch.distributions import Gamma, Normal, kl_divergence

    R = {}
    # a. Normal-Normal KL vs prior mu (float32)
    mus = torch.logspace(-40, 3, 87, device=device)
    rows = []
    for loc0 in (-50.0, 0.0, 1.0, 30.0, 1000.0):
        for sc0 in (1.01e-4, 0.1, 10.0):
            loc = torch.full_like(mus, loc0, requires_grad=True)
            sc = torch.full_like(mus, sc0, requires_grad=True)
            mu = mus.clone()
            try:
                kl = kl_divergence(Normal(loc, sc), Normal(mu, mu, validate_args=False))
                gl, gs = torch.autograd.grad(kl.sum(), [loc, sc])
                okv = torch.isfinite(kl) & torch.isfinite(gl) & torch.isfinite(gs)
            except Exception as e:  # noqa: BLE001
                rows.append({"loc": loc0, "scale": sc0, "error": repr(e)})
                continue
            bad = mus[~okv]
            rows.append({"loc": loc0, "scale": sc0,
                         "largest_mu_nonfinite": f(bad.max()) if bad.numel() else None})
    R["normal_kl_vs_mu"] = rows
    # mu -> 0 exactly: Normal(scale=0) validation
    try:
        Normal(torch.tensor([1.0], device=device), torch.tensor([0.0], device=device))
        R["normal_scale0_raises"] = False
    except ValueError:
        R["normal_scale0_raises"] = True

    # b. Gamma(k, r): rsample(20) and KL-to-bg-prior gradients
    ks = torch.logspace(-2, 9, 45, device=device)
    rs = torch.logspace(-3, 8, 45, device=device)
    K, Rr = torch.meshgrid(ks, rs, indexing="ij")
    n_rep = 64
    k = K.flatten().repeat(n_rep).clone().requires_grad_(True)
    r = Rr.flatten().repeat(n_rep).clone().requires_grad_(True)
    torch.manual_seed(7)
    q = Gamma(k, r, validate_args=False)
    z = q.rsample([20])
    gk, gr = torch.autograd.grad(z.sum(), [k, r], retain_graph=True)
    p = Gamma(torch.full_like(k, float(bg_conc)), torch.full_like(k, float(bg_rate)), validate_args=False)
    kl = kl_divergence(q, p)
    gk2, gr2 = torch.autograd.grad(kl.sum(), [k, r])
    zbad = (~torch.isfinite(z)).any(0) | ~torch.isfinite(gk) | ~torch.isfinite(gr)
    kbad = ~torch.isfinite(kl) | ~torch.isfinite(gk2) | ~torch.isfinite(gr2)
    zero = (z == 0).any(0)
    shape = (n_rep, len(ks), len(rs))
    zb = zbad.view(shape).any(0)
    kb = kbad.view(shape).any(0)
    zz = zero.view(shape).any(0)
    R["gamma_rsample_nonfinite_cells"] = [(f(ks[i]), f(rs[j])) for i, j in zb.nonzero().tolist()][:200]
    R["gamma_kl_nonfinite_cells"] = [(f(ks[i]), f(rs[j])) for i, j in kb.nonzero().tolist()][:200]
    R["gamma_sample_exact_zero_cells"] = [(f(ks[i]), f(rs[j])) for i, j in zz.nonzero().tolist()][:200]
    R["gamma_grid"] = {"k": [ks.min().item(), ks.max().item()], "r": [rs.min().item(), rs.max().item()],
                       "n_rep": n_rep, "bg_prior": [float(bg_conc), float(bg_rate)]}
    # fine scan at small k (k_min = 0.01 region), many draws
    ks2 = torch.tensor([0.01, 0.0101, 0.011, 0.02, 0.05, 0.1], device=device)
    out2 = {}
    for kv in ks2.tolist():
        k = torch.full((200_000,), kv, device=device, requires_grad=True)
        r = torch.full((200_000,), 1.0, device=device, requires_grad=True)
        z = Gamma(k, r, validate_args=False).rsample([20])
        gk, gr = torch.autograd.grad(z.sum(), [k, r])
        out2[str(kv)] = {"frac_z_zero": f((z == 0).float().mean()),
                         "frac_z_lt_1e-30": f((z < 1e-30).float().mean()),
                         "n_grad_k_nonfinite": int((~torch.isfinite(gk)).sum()),
                         "n_grad_r_nonfinite": int((~torch.isfinite(gr)).sum()),
                         "max_abs_grad_k": f(gk[torch.isfinite(gk)].abs().max())}
    R["gamma_small_k_many_draws"] = out2

    # c. photon Normal likelihood vs rate
    rates = torch.logspace(0, 30, 61, device=device).requires_grad_(True)
    y = torch.full_like(rates, 10.0)
    ll = obs(rates[:, None, None], y[:, None])
    g, = torch.autograd.grad(ll.sum(), [rates])
    bad = rates[~(torch.isfinite(ll.flatten()) & torch.isfinite(g))]
    R["photon_ll_smallest_rate_nonfinite"] = f(bad.min()) if bad.numel() else None
    return R


# ============================================================ P0 prior scan
def _scan_chunk(args):
    import numpy as np

    # numpy float32 only (no torch in forked workers); same formula as
    # MonochromaticWilsonLoss._get_tau + moment_matched_normal_prior.
    path, B, G, eps = args
    f32 = np.float32
    with np.load(Path(path) / "metadata.npz", allow_pickle=False) as m:
        d = m["d"].astype(f32)
        img = m["image_id"].astype(np.int64)
        tr = m["is_train"].astype(bool)
    d, img = d[tr], img[tr]
    if not len(d):
        return None
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        s_sq = f32(1.0) / (f32(4.0) * np.maximum(d, f32(1e-6)) ** 2)
        tau = (f32(1.0) / np.maximum(G[img], f32(eps))) * np.exp(f32(2.0) * B[img] * s_sq)
        mu = f32(1.0) / np.maximum(tau, f32(eps))
        mu_sq = mu * mu
        hist = np.histogram(np.log10(np.clip(mu, 1e-45, None)), bins=np.arange(-45, 5))[0]
    th = [1e-1, 1e-2, 1e-3, 1e-6, 1e-10, 1e-18, 1e-23]
    return {"n": len(d), "d_min": float(d.min()), "d_max": float(d.max()),
            "d_nonfinite": int((~np.isfinite(d)).sum()),
            "tau_max": float(tau.max()), "tau_nonfinite": int((~np.isfinite(tau)).sum()),
            "mu_min": float(mu.min()), "mu_max": float(mu.max()),
            "mu_sq_zero": int((mu_sq == 0).sum()),
            "counts_below": [int((mu < t).sum()) for t in th], "thresholds": th,
            "hist": hist.tolist()}


def prior_scan(dl, ckpt9, nproc, b_min, eps):
    import multiprocessing as mp

    import numpy as np
    import torch
    import torch.nn.functional as F

    ck = torch.load(ckpt9, map_location="cpu", weights_only=False)
    sd = ck["state_dict"]
    kB = [k for k in sd if k.endswith("raw_B_by_image.weight")][0]
    kG = [k for k in sd if k.endswith("raw_G_by_image.weight")][0]
    hp = ck.get("hyper_parameters", {}) or {}
    B = (F.softplus(sd[kB].squeeze(-1).float()) + b_min).numpy()
    G = F.softplus(sd[kG].squeeze(-1).float()).numpy()
    jobs = [(str(c), B, G, eps) for c in sorted(dl.chunk_dirs)]
    with mp.get_context("spawn").Pool(nproc) as p:
        res = [r for r in p.map(_scan_chunk, jobs, chunksize=8) if r]
    th = res[0]["thresholds"]
    out = {"n_train": sum(r["n"] for r in res), "d_min": min(r["d_min"] for r in res),
           "d_max": max(r["d_max"] for r in res), "d_nonfinite": sum(r["d_nonfinite"] for r in res),
           "tau_max": max(r["tau_max"] for r in res), "tau_nonfinite": sum(r["tau_nonfinite"] for r in res),
           "mu_min": min(r["mu_min"] for r in res), "mu_max": max(r["mu_max"] for r in res),
           "mu_sq_zero": sum(r["mu_sq_zero"] for r in res),
           "mu_below": {str(t): sum(r["counts_below"][i] for r in res) for i, t in enumerate(th)},
           "log10_mu_hist_edges": list(range(-45, 5)),
           "log10_mu_hist": np.sum([r["hist"] for r in res], axis=0).tolist(),
           "B_range": [float(B.min()), float(B.max())], "G_range": [float(G.min()), float(G.max())],
           "eps": eps, "b_min_assumed": b_min, "hyper_parameters_keys": list(hp)[:20]}
    return out


# ============================================================ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--parts", default="ckpts,prior,batches,stress,synth")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--n-batches", type=int, default=400)
    ap.add_argument("--per-chunk", type=int, default=4)
    ap.add_argument("--n-rep", type=int, default=100)
    ap.add_argument("--seed", type=int, default=20261106)
    ap.add_argument("--nproc", type=int, default=16)
    ap.add_argument("--sweep-batches", type=int, default=0)
    ap.add_argument("--top", type=int, default=30)
    ap.add_argument("--epoch-batches", type=int, default=300)
    ap.add_argument("--sweep-models", default="t9,t8")
    a = ap.parse_args()

    out_dir = Path(a.out_dir)
    if not str(out_dir.resolve()).startswith(str(BASE / "smoke/test9_nan_diag")):
        raise SystemExit("out-dir must be under $BASE/smoke/test9_nan_diag")
    out_dir.mkdir(parents=True, exist_ok=True)
    parts = set(a.parts.split(","))

    install_shm_manager_shim()
    import numpy as np
    import torch

    device = torch.device(a.device if (a.device != "cuda" or torch.cuda.is_available()) else "cpu")
    log(f"device={device} torch={torch.__version__} "
        f"{torch.cuda.get_device_name(0) if device.type == 'cuda' else ''}")
    R = {"args": vars(a), "device": str(device)}

    def dump(name, obj):
        (out_dir / name).write_text(json.dumps(obj, indent=1, default=str))
        log(f"wrote {out_dir / name}")

    cfg9, cfg8, dl = build_env(device)
    art_path = Path(cfg9["data_loader"]["args"]["chunk_dir"]) / "wilson_bg_running_sums.npy"
    art = np.load(art_path, allow_pickle=True).item()

    log("=== P1 checkpoints ===")
    ck9 = ckpt_checks(RUN9, art, "T9")
    ck8 = ckpt_checks(RUN8, art, "T8")
    dump("p1_ckpts.json", {"test9": ck9, "test8": ck8})
    c9 = ckpt_for_stored_epoch(ck9, 8)
    c8 = ckpt_for_stored_epoch(ck8, 8)
    log(f"Test 9 true epoch 8 -> {c9.name};  Test 8 true epoch 8 -> {c8.name}")
    R["ckpt9"], R["ckpt8"] = str(c9), str(c8)

    m9, i9 = load_model(cfg9, c9, device)
    m8, i8 = load_model(cfg8, c8, device)
    R["model9"], R["model8"] = i9, i8
    log(f"loaded T9 {i9}\nloaded T8 {i8}")
    log(f"T9 qi {type(m9.surrogates['qi']).__name__} scale_min={m9.surrogates['qi'].scale_min}  "
        f"T8 qi {type(m8.surrogates['qi']).__name__}")

    if "prior" in parts:
        log("=== P0 full-data prior scan ===")
        P0 = prior_scan(dl, c9, a.nproc, float(m9.loss.b_min), float(m9.loss.eps))
        dump("p0_prior_scan.json", P0)
        log(f"  n_train={P0['n_train']:,} d=[{P0['d_min']:.3f},{P0['d_max']:.3f}] "
            f"mu=[{P0['mu_min']:.3g},{P0['mu_max']:.3g}] tau_max={P0['tau_max']:.3g} "
            f"mu<1e-3: {P0['mu_below']['0.001']}  mu^2==0: {P0['mu_sq_zero']}")

    if parts & {"batches", "stress"}:
        log(f"=== loading {a.n_batches} real train batches ===")
        batches, src = load_batches(dl, a.n_batches, a.per_chunk, a.seed)
        log(f"  {len(batches)} batches from {len(set(src))} chunks")
        R["batch_chunks"] = sorted(set(src))
        import hashlib
        R["batch_row_id_sha256"] = [hashlib.sha256(b[3]["row_id"].numpy().tobytes()).hexdigest()[:16]
                                    for b in batches]
        bs = dl.batch_size
        S = {}
        refls = {}
        for kind, m in (("t9", m9), ("t8", m8)):
            log(f"=== P2-P4 {kind}: {len(batches)} batches, no optimizer ===")
            recs, refl = run_batches(m, batches, device, kind, a.seed)
            refls[kind] = refl
            S[kind] = summarize(recs)
            import polars as pl
            pl.DataFrame([{k: (v if isinstance(v, (int, float, bool)) else None)
                           for k, v in r.items() if not isinstance(v, list)} for r in recs]
                         ).write_csv(out_dir / f"p2_batches_{kind}.csv")
            log(f"  {kind} summary: " + json.dumps({k: S[kind][k] for k in (
                "n_nonfinite_grad_total", "n_forward_nonfinite", "qi_scale_min",
                "qbg_k_max", "qbg_fano_min", "rate_max", "prior_mu_min",
                "total_grad_norm_max", "frac_batches_clipped")}))
        dump("p2_summary.json", S)
        R["batches"] = S
        if "epochs" in parts:
            log(f"=== P2e per-epoch trend: first {a.epoch_batches} cached batches, every stored epoch ===")
            EP = {}
            for kind, info, cfg in (("t9", ck9, cfg9), ("t8", ck8, cfg8)):
                for e_str in info["by_stored_epoch"]:
                    e = int(e_str)
                    if e > 8:
                        continue
                    me, _ = load_model(cfg, ckpt_for_stored_epoch(info, e), device)
                    recs, rf = run_batches(me, batches[: a.epoch_batches], device, f"{kind}e{e}", a.seed)
                    s = summarize(recs)
                    s["qi_mean_refl_min"] = float(rf["qi_mean"].min())
                    s["n_refl_qi_mean_lt_-100"] = int((rf["qi_mean"] < -100).sum())
                    s["n_refl_qi_mean_lt_-1000"] = int((rf["qi_mean"] < -1000).sum())
                    s["kl_i_refl_max"] = float(rf["kl_i"].max())
                    EP[f"{kind}_e{e}"] = s
                    log(f"  {kind} e{e}: gnorm med={s['total_grad_norm_median']:.3g} max={s['total_grad_norm_max']:.3g} "
                        f"qi_mean min={s['qi_mean_refl_min']:.4g} n<-1000={s['n_refl_qi_mean_lt_-1000']} "
                        f"kl_i refl max={s['kl_i_refl_max']:.3g} nonfinite={s['n_nonfinite_grad_total']}")
                    del me
            dump("p2e_epoch_trend.json", EP)
            R["epoch_trend"] = EP
        if "extremes" in parts:
            log("=== P5a extreme reflections table ===")
            R["extremes_population"] = extremes_table(refls, a.top, out_dir)
            dump("p5a_extremes_population.json", R["extremes_population"])

        if "stress" in parts:
            ST = {}
            for kind, m in (("t9", m9), ("t8", m8)):
                log(f"=== P5 stress {kind}: {a.n_rep} MC repeats per extreme batch ===")
                ST[kind] = stress(m, batches, refls[kind], device, kind, a.n_rep, bs, a.seed)
            dump("p5_stress.json", ST)
            R["stress"] = ST

    if "synth" in parts:
        log("=== P5b synthetic grids ===")
        L = m9.loss
        bgc = L.bg_concentration.flatten()[0].item()
        bgr = L.bg_rate.flatten()[0].item()
        SY = synthetic(device, bgc, bgr, L.observation_model)
        dump("p5b_synthetic.json", SY)
        R["synthetic"] = SY

    if "sweep" in parts and a.sweep_batches > 0:
        SW = {}
        for kind, m in (("t9", m9), ("t8", m8)):
            if kind not in a.sweep_models.split(","):
                continue
            log(f"=== P6 sweep {kind}: up to {a.sweep_batches} streamed train batches ===")
            SW[kind] = sweep(m, dl, device, kind, a.sweep_batches, a.seed, out_dir)
            dump(f"p6_sweep_{kind}.json", SW[kind])
            log(f"  {kind} sweep: n={SW[kind]['n_batches']} nonfinite={SW[kind]['n_nonfinite']} "
                f"gnorm={SW[kind]['gnorm']} kl_i_refl={SW[kind]['kl_i_max_refl']}")
        R["sweep"] = {k: {kk: vv for kk, vv in v.items() if kk != "bad"} for k, v in SW.items()}

    dump("summary.json", R)
    log("DONE")


if __name__ == "__main__":
    main()
