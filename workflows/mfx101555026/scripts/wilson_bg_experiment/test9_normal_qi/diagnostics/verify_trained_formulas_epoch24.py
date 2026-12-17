#!/usr/bin/env python
"""READ-ONLY: verify the Test 9 posterior / prior / KL / NLL formulas on the
TRAINED epoch-24 checkpoint of the p13defect8 run (job 44530370).

Writes nothing. Loads the checkpoint, runs ONE real batch on CPU, and
recomputes every term by hand from independent inputs:

  V1  checkpoint: stored epoch 24, global_step 1,151,475, strict state_dict load
  V2  posterior : qi is torch Normal; loc/scale recomputed from the qi head
                  weights on its captured input features
                  (loc = W x + b, scale = softplus(W' x' + b') + 1e-4 + 1e-6)
  V3  tau       : recomputed from the cctbx artifact wilson_bg_running_sums.npy
                  (B, G per image_id; NOT through the model's embeddings):
                  tau = exp(2 B s^2) / G, s^2 = 1/(4 d^2)
  V4  prior     : Normal(loc = scale = 1/tau) == Gamma(1, tau) moments
  V5  KL        : hand closed form == loss kl_i (per batch mean) and
                  == torch kl_divergence per row; independent Monte-Carlo
                  estimate E_q[log q - log p] agrees within MC error
  V6  NLL       : hand photon-space Normal NLL (counts / (hc/lambda),
                  sigma = sqrt(max(y,1)) + 1e-6) == loss neg_ll
  V7  total     : loss == mean(neg_ll + kl_prf + kl_i + kl_bg)
  V8  writeback : qi_mean / qi_var from this checkpoint == the saved epoch-24
                  test predictions for the same refl_ids
"""

from __future__ import annotations

import sys
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.distributions import Gamma, Normal, kl_divergence

HERE = Path(__file__).resolve().parent
T9 = HERE.parent
T8 = T9.parent / "test8_photon_space"
for p in (T9, T8):
    sys.path.insert(0, str(p))

REPO = Path("/sdf/home/t/thaoh/s3df_practice/integrator")
CFG = REPO / "workflows/mfx101555026/configs/mfx_chunked_sqrt_squareplus_full_test9_normal_qi_p13defect8.yaml"
BASE = Path("/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx")
RUN = BASE / "runs/collision_train_predict_full_test9_normal_qi_p13defect8"
CKPT = RUN / "files/checkpoints_true_epoch/epoch=0024.ckpt"
PREDS = RUN / "predictions/ckpt_epoch_0024/test_preds_all.parquet"
HC_KEV_A = 6.62607015 * 2.99792458 / 1.602176634

FAILS: list[str] = []


def check(name, ok, info=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  -- {info}" if info else ""))
    if not ok:
        FAILS.append(name)


def relerr(a, b):
    return float(((a - b).abs() / b.abs().clamp(min=1e-12)).max())


def main():
    torch.set_grad_enabled(False)
    import run_test9
    from integrator.data_loaders.chunked_data_module import ChunkedDataset
    from integrator.utils import (
        apply_dataset_defaults, construct_data_loader, construct_integrator,
        inject_binning_labels, load_config, prepare_per_bin_priors, resolve_config,
    )

    run_test9.inject_test9_into_registry()

    print("== V1 checkpoint")
    ck = torch.load(CKPT.as_posix(), map_location="cpu", weights_only=False)
    check("stored epoch == 24", ck["epoch"] == 24, str(ck["epoch"]))
    check("global_step == 1,151,475", ck["global_step"] == 1_151_475, str(ck["global_step"]))

    cfg = resolve_config(apply_dataset_defaults(load_config(str(CFG))))
    prepare_per_bin_priors(cfg)
    dl = construct_data_loader(cfg)
    dl.setup()
    inject_binning_labels(dl, cfg)
    cfg["loss"]["args"]["n_images"] = dl.n_images
    integ = construct_integrator(deepcopy(cfg))
    res = integ.load_state_dict(ck["state_dict"], strict=True)
    check("state_dict loads strictly (no missing/unexpected keys)",
          not res.missing_keys and not res.unexpected_keys)
    integ.eval()
    loss = integ.loss
    print(f"  loss class: {type(loss).__name__}; qi surrogate: {type(integ.surrogates['qi']).__name__}")

    # capture the qi head's input features
    cap = {}
    h = integ.surrogates["qi"].register_forward_hook(
        lambda m, inp, out: cap.update(x=inp[0].detach(), x_=inp[1].detach()))

    chunk = sorted(dl.chunk_dirs)[0]
    torch.manual_seed(0)
    batch = next(iter(ChunkedDataset(
        chunk_dirs=[chunk], numeric_columns=dl.numeric_columns,
        string_columns=[], filter_key=None, batch_size=dl.batch_size)))
    counts, shoebox, mask, meta = batch
    out = integ(*batch)
    h.remove()
    fo, qi, qbg, qp = out["forward_out"], out["qi"], out["qbg"], out["qp"]
    n = counts.shape[0]
    print(f"  batch: {n} reflections from {Path(chunk).name}")

    print("== V2 posterior")
    sq = integ.surrogates["qi"]
    check("qi is exactly torch.distributions.Normal", type(qi) is Normal, type(qi).__name__)
    loc_h = F.linear(cap["x"], sq.linear_loc.weight, sq.linear_loc.bias).flatten()
    scale_h = (F.softplus(F.linear(cap["x_"], sq.linear_scale.weight, sq.linear_scale.bias))
               + sq.scale_min + sq.eps).flatten()
    check("scale_min == 1e-4 and eps == 1e-6 (config)", (sq.scale_min, sq.eps) == (1e-4, 1e-6),
          f"{sq.scale_min}, {sq.eps}")
    check("loc == W x + b (hand)", torch.allclose(qi.loc, loc_h, rtol=1e-5, atol=1e-5),
          f"max |diff| {float((qi.loc - loc_h).abs().max()):.2e}")
    check("scale == softplus(W' x' + b') + 1e-4 + 1e-6 (hand)",
          torch.allclose(qi.scale, scale_h, rtol=1e-5, atol=1e-7),
          f"max rel {relerr(qi.scale, scale_h):.2e}")
    check("qi.mean == loc, qi.variance == scale^2 (what writeback exports)",
          torch.equal(qi.mean, qi.loc) and torch.allclose(qi.variance, qi.scale ** 2))
    print(f"  trained qi: loc [{float(qi.loc.min()):.1f}, {float(qi.loc.max()):.1f}] ph, "
          f"frac loc<0 {float((qi.loc < 0).float().mean()):.4f}, "
          f"scale [{float(qi.scale.min()):.3g}, {float(qi.scale.max()):.3g}]")

    print("== V3 tau from the cctbx artifact (independent of the model embeddings)")
    w = np.load(Path(cfg["data_loader"]["args"]["chunk_dir"]) / "wilson_bg_running_sums.npy",
                allow_pickle=True).item()
    iid = meta["image_id"].long().numpy()
    B = torch.tensor(np.asarray(w["B_array"])[iid], dtype=torch.float64)
    G = torch.tensor(np.asarray(w["G_array"])[iid], dtype=torch.float64)
    d = meta["d"].double()
    s2 = 1.0 / (4.0 * d.clamp(min=1e-6) ** 2)
    tau_h = torch.exp(2.0 * B * s2) / G
    tau_m = loss._get_tau(meta, (1.0 / (4.0 * meta["d"].clamp(min=1e-6).pow(2))), counts.device)
    check("model tau == exp(2 B s^2)/G from cctbx artifact", relerr(tau_m.double(), tau_h) < 1e-4,
          f"max rel {relerr(tau_m.double(), tau_h):.2e}")

    print("== V4 prior")
    p_i = loss._build_intensity_prior(tau_m)
    mu_h = (1.0 / tau_h.clamp(min=loss.eps)).float()
    check("prior is exactly torch Normal", type(p_i) is Normal)
    check("prior loc == scale == 1/tau (hand)", torch.equal(p_i.loc, p_i.scale)
          and relerr(p_i.loc.double(), mu_h.double()) < 1e-4,
          f"max rel {relerr(p_i.loc.double(), mu_h.double()):.2e}")
    g = Gamma(torch.ones_like(tau_m), tau_m.clamp(min=loss.eps))
    check("prior mean/std == Gamma(1, tau) mean/std",
          relerr(p_i.mean, g.mean) < 1e-6 and relerr(p_i.stddev, g.stddev) < 1e-6)
    print(f"  prior mu range [{float(mu_h.min()):.2f}, {float(mu_h.max()):.2f}] ph")

    print("== V5 KL")
    kw = dict(rate=fo["rates"], counts=fo["counts"], qp=qp, qbg=qbg, mask=fo["mask"],
              group_labels=meta["group_label"].long(), metadata=meta)
    ld = loss(qi=qi, **kw)
    mq, sq_, mp, sp = qi.loc.double(), qi.scale.double(), mu_h.double(), mu_h.double()
    kl_h = torch.log(sp / sq_) + (sq_ ** 2 + (mq - mp) ** 2) / (2 * sp ** 2) - 0.5
    kl_t = kl_divergence(qi, p_i).double()
    check("kl_i weight == 1.0", loss.intensity_kl_weight == 1.0, str(loss.intensity_kl_weight))
    check("torch kl_divergence == hand closed form (per row)",
          torch.allclose(kl_t, kl_h, rtol=1e-4, atol=1e-5),
          f"max |diff| {float((kl_t - kl_h).abs().max()):.2e}")
    check("loss kl_i_mean == mean(hand closed form)",
          abs(float(ld["kl_i_mean"]) - float(kl_h.mean())) <= 1e-4 * abs(float(kl_h.mean())) + 1e-6,
          f"{float(ld['kl_i_mean']):.6g} vs {float(kl_h.mean()):.6g}")
    torch.manual_seed(1)
    S = 20000
    z = qi.sample((S,)).double()
    qd = Normal(qi.loc.double(), qi.scale.double())
    pd = Normal(mp, sp)
    lr = qd.log_prob(z) - pd.log_prob(z)
    kl_mc, se = lr.mean(0), lr.std(0) / S ** 0.5
    zsc = ((kl_mc - kl_h) / se.clamp(min=1e-12)).abs()
    check("independent MC KL (20k samples/row) agrees with closed form (|z| < 5 for 99.9% rows)",
          float((zsc < 5).float().mean()) >= 0.999,
          f"median |z| {float(zsc.median()):.2f}, batch mean MC {float(kl_mc.mean()):.5g} "
          f"vs CF {float(kl_h.mean()):.5g}")
    print(f"  kl_i per row: median {float(kl_h.median()):.3f}, p99 {float(kl_h.quantile(0.99)):.3f}, "
          f"max {float(kl_h.max()):.3f}")

    print("== V6 NLL (photon space)")
    wl = meta["wavelength"].double()
    gain = HC_KEV_A / wl
    y = (fo["counts"].double() / gain[:, None]).unsqueeze(1)          # (B,1,P)
    sig = torch.sqrt(y.clamp(min=1.0)) + 1e-6
    ll = Normal(fo["rates"].double(), sig).log_prob(y)                 # (B,S,P)
    nll_h = (-(ll.mean(1) * fo["mask"].double().squeeze(-1))).sum(1)
    check("gain range plausible", bool(((gain > 9.0) & (gain < 10.5)).all()),
          f"[{float(gain.min()):.4f}, {float(gain.max()):.4f}]")
    check("loss neg_ll_mean == hand photon-space NLL",
          abs(float(ld["neg_ll_mean"]) - float(nll_h.mean())) <= 1e-4 * abs(float(nll_h.mean())),
          f"{float(ld['neg_ll_mean']):.6g} vs {float(nll_h.mean()):.6g}")

    print("== V7 total loss")
    tot = float(ld["neg_ll_mean"] + ld["kl_prf_mean"] + ld["kl_i_mean"] + ld["kl_bg_mean"])
    check("loss == neg_ll + kl_prf + kl_i + kl_bg (batch means)",
          abs(float(ld["loss"]) - tot) <= 1e-5 * abs(tot), f"{float(ld['loss']):.6g} vs {tot:.6g}")
    check("all terms finite", all(bool(torch.isfinite(v)) for v in ld.values()))
    print("  " + ", ".join(f"{k}={float(v):.5g}" for k, v in ld.items()))

    print("== V8 saved epoch-24 predictions")
    try:
        import polars as pl
        cols = pl.scan_parquet(PREDS).collect_schema().names()
        idc = "refl_ids" if "refl_ids" in cols else None
        if idc is None or "refl_ids" not in meta:
            print(f"  [SKIP] no refl_ids to match (parquet cols: {cols[:12]}...)")
        else:
            ids = meta["refl_ids"].long().numpy()
            df = (pl.scan_parquet(PREDS).select([idc, "qi_mean", "qi_var"])
                  .filter(pl.col(idc).is_in(ids.tolist())).collect())
            if df.height == 0:
                print("  [SKIP] none of this batch's rows are test rows")
            else:
                pos = {int(r): i for i, r in enumerate(ids)}
                ix = torch.tensor([pos[int(r)] for r in df[idc].to_list()])
                qm = torch.tensor(df["qi_mean"].to_numpy(), dtype=torch.float64)
                qv = torch.tensor(df["qi_var"].to_numpy(), dtype=torch.float64)
                rm = relerr(qi.mean[ix].double(), qm)
                rv = relerr(qi.variance[ix].double(), qv)
                check(f"qi_mean/qi_var == saved predictions ({df.height} test rows)",
                      rm < 1e-4 and rv < 1e-4, f"max rel mean {rm:.2e}, var {rv:.2e}")
                a = qi.mean[ix].double()
                r = (a - qm).abs() / qm.abs().clamp(min=1e-12)
                print(f"  diag: rel err mean  median {float(r.median()):.2e} p90 "
                      f"{float(r.quantile(0.9)):.2e} max {float(r.max()):.2e}; max |abs| "
                      f"{float((a - qm).abs().max()):.3g} ph; worst row: ckpt {float(a[r.argmax()]):.4g} "
                      f"vs saved {float(qm[r.argmax()]):.4g}")
                print(f"  diag: Pearson r(qi_mean ckpt, saved) = "
                      f"{float(torch.corrcoef(torch.stack([a, qm]))[0, 1]):.8f}; "
                      f"mean ratio {float((a / qm).mean()):.6f}")
                # Same forward in float64 on CPU: if the float32 CPU result and the
                # float64 result differ by a similar amount, the gap is float
                # rounding (GPU TF32 at predict time), not a different model.
                integ64 = deepcopy(integ).double()
                b64 = [t.double() if torch.is_tensor(t) and t.is_floating_point() else t
                       for t in (counts, shoebox, mask)]
                m64 = {k: (v.double() if torch.is_tensor(v) and v.is_floating_point() else v)
                       for k, v in meta.items()}
                q64 = integ64(*b64, m64)["qi"]
                r32 = relerr(qi.mean[ix].double(), q64.mean[ix])
                rsv = relerr(qm, q64.mean[ix])
                print(f"  diag: max rel |cpu fp32 - cpu fp64| = {r32:.2e}; "
                      f"max rel |saved(GPU) - cpu fp64| = {rsv:.2e}")
                print(f"  diag: torch matmul precision here = "
                      f"{torch.get_float32_matmul_precision()} (predict.py uses 'high' -> TF32 on A100)")
    except Exception as e:  # informational only
        print(f"  [SKIP] could not compare predictions: {type(e).__name__}: {e}")

    print("== SUMMARY")
    print("  ALL CHECKS PASSED" if not FAILS else f"  {len(FAILS)} FAILED: {FAILS}")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
