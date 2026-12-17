#!/usr/bin/env python
"""TEST 9 -- NaN post-mortem. READ-ONLY (writes only --out-json).

Loads a Test 9 checkpoint (default: last finite one, epoch=0008.ckpt of job
43348975) into the Test 9 model and runs forward + backward (no optimizer
step) on N real training batches. Per batch it records the quantities that
can go non-finite or explode:

  qi   : loc min/max, scale min / quantiles, frac scale < 1e-3
  prior: mu = 1/tau min/max
  KL_i : per-reflection max, and its decomposition
         log(sp/sq), sq^2/(2sp^2), (mq-mp)^2/(2sp^2)
  qbg  : mu, fano, k (concentration), r (rate) min/max
  rate : min/max
  loss terms, total grad norm, per-surrogate grad norms, non-finite grads

Optionally (--ref-ckpt, --ref-config) the same batches through the Test 8
model at a comparable checkpoint, for qi.scale / qbg comparison.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from copy import deepcopy
from pathlib import Path

HERE = Path(__file__).resolve().parent
T9 = HERE.parent
T8 = T9.parent / "test8_photon_space"
for p in (T9, T8):
    sys.path.insert(0, str(p))


def q(t, qs=(0.0, 0.001, 0.01, 0.5, 0.99, 0.999, 1.0)):
    t = t.detach().double().flatten()
    t = t[~t.isnan()]
    if t.numel() == 0:
        return {}
    v = torch.quantile(t, torch.tensor(qs, dtype=t.dtype)) if t.numel() < 16_000_000 else None
    return {f"q{x:g}": float(y) for x, y in zip(qs, v)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--ref-config", default=None)
    ap.add_argument("--ref-ckpt", default=None)
    ap.add_argument("--n-batches", type=int, default=100)
    ap.add_argument("--n-chunks", type=int, default=50)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out-json", default=None)
    a = ap.parse_args()

    global torch
    import torch
    from torch.distributions import Normal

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
    dev = torch.device(a.device)

    def build(cfg_path, ckpt):
        c = resolve_config(apply_dataset_defaults(load_config(str(cfg_path))))
        prepare_per_bin_priors(c)
        dl = construct_data_loader(c)
        dl.setup()
        inject_binning_labels(dl, c)
        c["loss"]["args"]["n_images"] = dl.n_images
        m = construct_integrator(deepcopy(c))
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        m.load_state_dict(ck["state_dict"])
        print(f"loaded {ckpt}: stored epoch={ck['epoch']} global_step={ck['global_step']}")
        bad = [k for k, v in ck["state_dict"].items() if v.is_floating_point() and not torch.isfinite(v).all()]
        print(f"  non-finite tensors in state_dict: {bad}")
        os_ = ck.get("optimizer_states", [{}])[0].get("state", {})
        if os_:
            mx = max(float(s["exp_avg_sq"].max()) for s in os_.values() if "exp_avg_sq" in s)
            print(f"  Adam max exp_avg_sq = {mx:.3e}")
        return m.to(dev).train(), dl

    m9, dl = build(a.config, a.ckpt)
    m8 = None
    if a.ref_ckpt:
        m8, _ = build(a.ref_config, a.ref_ckpt)

    rng = random.Random(0)
    dirs = sorted(dl.chunk_dirs)
    picks = rng.sample(dirs, min(a.n_chunks, len(dirs)))
    per_chunk = max(1, math.ceil(a.n_batches / len(picks)))
    torch.manual_seed(0)

    rows = []
    ref_rows = []
    agg = {k: [] for k in ("qi_scale", "qi_loc", "qbg_k", "qbg_mu", "qbg_fano", "kl_i_refl", "mu")}
    agg8 = {k: [] for k in ("qi_scale", "qi_loc", "qbg_k", "qbg_mu", "qbg_fano")}
    nb = 0
    for p in picks:
        it = iter(ChunkedDataset(chunk_dirs=[p], numeric_columns=dl.numeric_columns,
                                 string_columns=[], filter_key="is_train",
                                 shuffle_chunks=True, shuffle_within=True,
                                 batch_size=dl.batch_size))
        for _ in range(per_chunk):
            try:
                b = next(it)
            except StopIteration:
                break
            counts, shoebox, mask, meta = b
            b = (counts.to(dev), shoebox.to(dev), mask.to(dev),
                 {k: v.to(dev) if torch.is_tensor(v) else v for k, v in meta.items()})
            meta = b[3]
            for model, tag in ((m9, "t9"), (m8, "t8")):
                if model is None:
                    continue
                model.zero_grad(set_to_none=True)
                o = model(*b)
                fo = o["forward_out"]
                ld = model.loss(rate=fo["rates"], counts=fo["counts"], qp=o["qp"], qi=o["qi"],
                                qbg=o["qbg"], mask=fo["mask"],
                                group_labels=meta["group_label"].long(), metadata=meta)
                ld["loss"].backward()
                g = [p_.grad for p_ in model.parameters() if p_.grad is not None]
                gn = float(torch.norm(torch.stack([x.norm() for x in g])))
                nonfin = sum(int(not torch.isfinite(x).all()) for x in g)
                qi, qbg = o["qi"], o["qbg"]
                k = qbg.concentration.detach()
                r = qbg.rate.detach()
                rec = {"batch": nb, "chunk": p.name,
                       "loss": float(ld["loss"]), "nll": float(ld["neg_ll_mean"]),
                       "kl_i": float(ld["kl_i_mean"]), "kl_bg": float(ld["kl_bg_mean"]),
                       "grad_norm": gn, "nonfinite_grads": nonfin,
                       "qi_loc_min": float(qi.loc.min()), "qi_loc_max": float(qi.loc.max()),
                       "qi_scale_min": float(qi.scale.min()),
                       "frac_qi_scale_lt_1e-3": float((qi.scale < 1e-3).float().mean()),
                       "frac_qi_loc_neg": float((qi.loc < 0).float().mean()),
                       "qbg_k_min": float(k.min()), "qbg_k_max": float(k.max()),
                       "qbg_r_min": float(r.min()), "qbg_r_max": float(r.max()),
                       "rate_min": float(fo["rates"].min()), "rate_max": float(fo["rates"].max())}
                for sname in ("qi", "qbg", "qp"):
                    gs = [p_.grad.norm() for p_ in model.surrogates[sname].parameters() if p_.grad is not None]
                    rec[f"grad_{sname}"] = float(torch.norm(torch.stack(gs))) if gs else 0.0
                if tag == "t9":
                    d = meta["d"]
                    tau = model.loss._get_tau(meta, 1 / (4 * d.clamp(min=1e-6) ** 2), d.device)
                    p_i = model.loss._build_intensity_prior(tau)
                    sq, mq, sp, mp = qi.scale.detach(), qi.loc.detach(), p_i.scale, p_i.loc
                    t_log = torch.log(sp / sq)
                    t_var = sq**2 / (2 * sp**2)
                    t_mean = (mq - mp) ** 2 / (2 * sp**2)
                    kl = t_log + t_var + t_mean - 0.5
                    j = int(kl.argmax())
                    rec.update(kl_i_refl_max=float(kl.max()), kl_argmax_terms={
                        "log_sp_over_sq": float(t_log[j]), "sq2_over_2sp2": float(t_var[j]),
                        "mean_term": float(t_mean[j]), "qi_loc": float(mq[j]), "qi_scale": float(sq[j]),
                        "mu": float(mp[j]), "d": float(d[j]),
                        "dials_I": float(meta["intensity.sum.value"][j])},
                        mu_min=float(mp.min()), mu_max=float(mp.max()))
                    rows.append(rec)
                    agg["qi_scale"].append(sq.cpu()); agg["qi_loc"].append(mq.cpu())
                    agg["kl_i_refl"].append(kl.cpu()); agg["mu"].append(mp.cpu())
                    A = agg
                else:
                    ref_rows.append(rec)
                    A = agg8
                    A["qi_scale"].append(qi.scale.detach().cpu()); A["qi_loc"].append(qi.loc.detach().cpu())
                A["qbg_k"].append(k.cpu()); A["qbg_mu"].append((k / r).cpu()); A["qbg_fano"].append((1 / r).cpu())
            r9 = rows[-1]
            print(f"  b{nb:3d} {p.name}: loss={r9['loss']:.0f} nll={r9['nll']:.0f} kl_i={r9['kl_i']:.2f} "
                  f"|g|={r9['grad_norm']:.3g} nonfin={r9['nonfinite_grads']} "
                  f"qi.scale min={r9['qi_scale_min']:.2e} loc[{r9['qi_loc_min']:.3g},{r9['qi_loc_max']:.3g}] "
                  f"klmax={r9['kl_i_refl_max']:.3g} qbg.k min={r9['qbg_k_min']:.3g} "
                  f"r[{r9['qbg_r_min']:.3g},{r9['qbg_r_max']:.3g}]"
                  + (f" | T8 |g|={ref_rows[-1]['grad_norm']:.3g} qi.scale min={ref_rows[-1]['qi_scale_min']:.2e}"
                     if m8 is not None else ""), flush=True)
            nb += 1
            if nb >= a.n_batches:
                break
        if nb >= a.n_batches:
            break

    def summ(A):
        return {k: q(torch.cat(v)) for k, v in A.items() if v}

    S = {"t9": summ(agg)}
    if m8 is not None:
        S["t8"] = summ(agg8)
    print("\n=== quantiles over all reflections ===")
    for tag, D in S.items():
        for k, v in D.items():
            print(f"  [{tag}] {k:<10} " + "  ".join(f"{a_}={b_:.3g}" for a_, b_ in v.items()))
    big = sorted(rows, key=lambda r: -r["grad_norm"])[:5]
    print("\n=== 5 largest-grad-norm batches (T9) ===")
    for r in big:
        print(f"  b{r['batch']} |g|={r['grad_norm']:.3g} g_qi={r['grad_qi']:.3g} g_qbg={r['grad_qbg']:.3g} "
              f"g_qp={r['grad_qp']:.3g} loss={r['loss']:.0f} kl_i={r['kl_i']:.2f} klmax={r['kl_i_refl_max']:.3g} "
              f"argmax={r['kl_argmax_terms']}")
    if a.out_json:
        Path(a.out_json).write_text(json.dumps({"rows": rows, "ref_rows": ref_rows, "quantiles": S}, indent=2))
        print(f"wrote {a.out_json}")


if __name__ == "__main__":
    main()
