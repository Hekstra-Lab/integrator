#!/usr/bin/env python
"""TEST 9 -- CPU unit checks on synthetic tensors (no data, no training).

  U1  NormalDistribution reuses FoldedNormal network: same params, same
      loc/scale for the same weights; returns exactly torch Normal
  U2  build_normal arg validation (accepts foldednormal args, rejects others)
  U3  moment-matched prior: loc == scale == 1/tau == Gamma(1,tau).mean/.stddev
  U4  KL path: Normal-Normal dispatches to _kl_normal_normal and matches the
      closed form; Normal-vs-Gamma is +inf (why both must change together)
  U5  Test 9 loss vs Test 8 loss on identical synthetic inputs:
      neg_ll / kl_prf / kl_bg identical; only kl_i differs; tau identical
  U6  guards: FoldedNormal qi rejected; MRO asserted
  U7  negative qi / negative rate: likelihood + loss finite, grads finite
  U8  registry injection: adds exactly 2 keys, refuses overwrite
  U9  NormalWilsonPriorMixin.forward is a verbatim copy of WilsonLoss.forward
      except the TEST 9 block
"""

from __future__ import annotations

import inspect
import re
import sys
from pathlib import Path

import torch
from torch.distributions import Gamma, Normal, kl_divergence
from torch.distributions.kl import _dispatch_kl

HERE = Path(__file__).resolve().parent
TEST8_DIR = HERE.parent / "test8_photon_space"
for p in (HERE, TEST8_DIR):
    sys.path.insert(0, str(p))

FAILS: list[str] = []


def check(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  -- {detail}" if detail else ""))
    if not ok:
        FAILS.append(name)


def main() -> None:
    torch.manual_seed(0)
    from integrator.model.distributions.folded_normal import (
        FoldedNormal,
        FoldedNormalDistribution,
    )
    from integrator.model.distributions.profile_surrogates import ProfileSurrogate
    from integrator.model.distributions.gamma import build_gamma
    from integrator.model.loss import wilson_loss

    import normal_prior_loss as npl
    import normal_qi_surrogate as nqs
    import run_test9
    from photon_space_likelihood import MonochromaticWilsonLossTest8

    print("\n=== U1 surrogate ===")
    fn = FoldedNormalDistribution(in_features=32, eps=1e-6, scale_min=1e-4)
    nn_ = nqs.build_normal(in_features=32, eps=1e-6, scale_min=1e-4)
    check("same state_dict keys/shapes as FoldedNormalDistribution",
          {k: v.shape for k, v in fn.state_dict().items()}
          == {k: v.shape for k, v in nn_.state_dict().items()},
          str(list(nn_.state_dict())))
    nn_.load_state_dict(fn.state_dict())
    x, x_ = torch.randn(64, 32), torch.randn(64, 32)
    qf, qn = fn(x, x_), nn_(x, x_)
    check("returns exactly torch.distributions.Normal", type(qn) is Normal)
    check("loc/scale identical to FoldedNormal's underlying Normal for same weights",
          torch.equal(qf.loc, qn.loc) and torch.equal(qf.scale, qn.scale))
    check("scale >= scale_min", bool((qn.scale >= 1e-4).all()))

    print("\n=== U2 args ===")
    check("arg_names == foldednormal args",
          nqs.build_normal.arg_names
          == {"in_features", "eps", "scale_min", "positive_constraint"})
    try:
        nqs.build_normal(in_features=32, k_min=0.1)
        rej = False
    except ValueError:
        rej = True
    check("unknown arg rejected", rej)

    print("\n=== U3 prior moments ===")
    tau = torch.tensor([1e-6, 1e-4, 1e-2, 0.5, 3.0, 1e-9])
    p = npl.moment_matched_normal_prior(tau, eps=1e-6)
    g = Gamma(torch.ones_like(tau), tau.clamp(min=1e-6))
    check("type Normal; loc == scale", type(p) is Normal and torch.equal(p.loc, p.scale))
    check("loc == Gamma(1,tau).mean, scale == Gamma(1,tau).stddev",
          torch.allclose(p.mean, g.mean, rtol=1e-6) and torch.allclose(p.stddev, g.stddev, rtol=1e-6),
          f"mu={p.loc.tolist()}")

    print("\n=== U4 KL path ===")
    check("KL(Normal,Normal) -> _kl_normal_normal",
          _dispatch_kl(Normal, Normal).__name__ == "_kl_normal_normal")
    q = Normal(torch.randn(6) * 100, torch.rand(6) * 50 + 1)
    cf = torch.log(p.scale / q.scale) + (q.scale**2 + (q.loc - p.loc) ** 2) / (2 * p.scale**2) - 0.5
    check("kl_divergence == closed form", torch.allclose(kl_divergence(q, p), cf, rtol=1e-6))
    kng = kl_divergence(q, g)
    check("KL(Normal || Gamma) is +inf in PyTorch (no error -> no MC fallback)",
          bool(torch.isinf(kng).all()), str(kng.tolist()[:2]))

    print("\n=== U5 Test 9 vs Test 8 loss on identical inputs ===")
    B, S, P, n_img = 16, 4, 625, 3
    common = dict(image_level_wilson=True, n_images=n_img, wilson_bg_trainable=False,
                  init_log_B=20.0, init_log_G=1000.0, observation_likelihood="normal",
                  init_obs_scale=10.0, n_bins=1, lp_correction=False,
                  bg_rate=0.1919, bg_concentration=1.4644,
                  photon_mode="claude_latent", gain_source="wavelength",
                  fixed_gain=None, obs_min_var=1.0)
    l8 = MonochromaticWilsonLossTest8(**common)
    l9 = npl.MonochromaticWilsonLossTest9NormalQi(**common)
    check("Test 9 loss is a MonochromaticWilsonLossTest8", isinstance(l9, MonochromaticWilsonLossTest8))
    check("Test 9 uses Test 8's forward", type(l9).forward is MonochromaticWilsonLossTest8.forward)
    meta = {"d": torch.rand(B) * 3 + 1.3,
            "image_id": torch.randint(0, n_img, (B,)),
            "wavelength": torch.full((B,), 1.2780) + torch.rand(B) * 1e-3,
            "group_label": torch.zeros(B)}
    prf = ProfileSurrogate(input_dim=32, output_dim=P, latent_dim=12, init_std=0.5, prior_scale=3.0)
    qp = prf(torch.randn(B, 32), mc_samples=S)
    qbg = build_gamma(reparameterization="mean_fano", eps=1e-6, k_min=0.01, in_features=32)(
        torch.randn(B, 32), torch.randn(B, 32))
    qi9 = nn_(torch.randn(B, 32), torch.randn(B, 32))
    qi8 = FoldedNormal(qi9.loc.detach(), qi9.scale.detach())
    zI = qi9.rsample([S]).unsqueeze(-1).permute(1, 0, 2)
    zbg = qbg.rsample([S]).unsqueeze(-1).permute(1, 0, 2)
    rate = zI * qp.zp.permute(1, 0, 2) + zbg
    counts = torch.randn(B, P) * 30 + 20
    mask = torch.ones(B, P, 1)
    kw = dict(rate=rate, counts=counts, qp=qp, qbg=qbg, mask=mask,
              group_labels=meta["group_label"].long(), metadata=meta)
    o9 = l9(qi=qi9, **kw)
    with torch.no_grad():
        o8 = l8(qi=qi8, **kw)
    for k in ("neg_ll_mean", "kl_prf_mean", "kl_bg_mean"):
        check(f"{k} identical", torch.equal(o9[k].detach(), o8[k].detach()),
              f"{float(o9[k]):.6g}")
    s_sq = 1 / (4 * meta["d"] ** 2)
    check("tau identical", torch.equal(l9._get_tau(meta, s_sq, "cpu"), l8._get_tau(meta, s_sq, "cpu")))
    tau9 = l9._get_tau(meta, s_sq, "cpu")
    p9 = l9._build_intensity_prior(tau9)
    check("kl_i == closed-form KL(qi || Normal(1/tau, 1/tau))",
          torch.allclose(o9["kl_i_mean"], kl_divergence(qi9, p9).mean(), rtol=1e-6),
          f"kl_i9={float(o9['kl_i_mean']):.4g}  kl_i8(MC)={float(o8['kl_i_mean']):.4g}")
    check("Test 9 total loss finite", bool(torch.isfinite(o9["loss"])))

    print("\n=== U6 guards ===")
    try:
        l9(qi=qi8, **kw)
        ok = False
    except TypeError:
        ok = True
    check("FoldedNormal qi rejected with TypeError", ok)
    npl.assert_mro()
    check("MRO assertion passes",
          [c.__name__ for c in type(l9).__mro__[:5]]
          == ["MonochromaticWilsonLossTest9NormalQi", "MonochromaticWilsonLossTest8",
              "MonochromaticWilsonLoss", "NormalWilsonPriorMixin", "WilsonLoss"])

    print("\n=== U7 negative qi / rate ===")
    qneg = Normal(torch.full((B,), -50.0, requires_grad=True), torch.full((B,), 5.0))
    zneg = qneg.rsample([S]).unsqueeze(-1).permute(1, 0, 2)
    rneg = zneg * qp.zp.permute(1, 0, 2) + zbg
    frac = float((rneg < 0).float().mean())
    on = l9(qi=qneg, **{**kw, "rate": rneg})
    on["loss"].backward()
    check("negative qi: loss finite, rate not clamped (some rate < 0)",
          bool(torch.isfinite(on["loss"])) and frac > 0, f"frac rate<0={frac:.3f}")
    check("negative qi: grad wrt qi.loc finite", bool(torch.isfinite(qneg.loc.grad).all()))

    print("\n=== U8 registry injection ===")
    from integrator.registry import REGISTRY
    before = {c: set(REGISTRY[c]) for c in REGISTRY}
    run_test9.inject_test9_into_registry()
    added = {c: set(REGISTRY[c]) - before[c] for c in REGISTRY}
    check("adds exactly surrogates.normal_test9 and loss.monochromatic_wilson_test9_normal_qi",
          {c: v for c, v in added.items() if v}
          == {"surrogates": {"normal_test9"}, "loss": {"monochromatic_wilson_test9_normal_qi"}})
    try:
        run_test9.inject_test9_into_registry()
        ok = False
    except RuntimeError:
        ok = True
    check("second injection refused (no silent overwrite)", ok)
    REGISTRY["surrogates"].pop("normal_test9")
    REGISTRY["surrogates"]["normal_test9"] = object()  # simulate a pre-existing key
    REGISTRY["loss"].pop("monochromatic_wilson_test9_normal_qi")
    try:
        run_test9.inject_test9_into_registry()
        ok = False
    except RuntimeError:
        ok = True
    check("pre-existing surrogate key refused, and loss key NOT added", ok
          and "monochromatic_wilson_test9_normal_qi" not in REGISTRY["loss"])
    REGISTRY["surrogates"].pop("normal_test9")
    check("production keys untouched", all(before[c] <= set(REGISTRY[c]) for c in REGISTRY))

    print("\n=== U9 forward is a verbatim copy except the TEST 9 block ===")
    def body(f):
        src = inspect.getsource(f)
        src = src.split('-> dict[str, Tensor]:', 1)[1]
        src = re.sub(r"#[^\n]*", "", src)
        return [ln.strip() for ln in src.splitlines() if ln.strip()]
    prod = body(wilson_loss.WilsonLoss.forward)
    t9 = body(npl.NormalWilsonPriorMixin.forward)
    i0 = prod.index("p_i = Gamma(")
    i1 = prod.index("kl = kl + kl_i")
    j0 = t9.index("p_i = self._build_intensity_prior(tau)")
    j1 = t9.index("kl = kl + kl_i")
    check("lines before intensity prior identical", prod[:i0] == t9[:j0], f"{i0} lines")
    check("lines after intensity KL identical", prod[i1:] == t9[j1:], f"{len(prod) - i1} lines")
    print("    production block:", prod[i0:i1])
    print("    Test 9 block:    ", t9[j0:j1])

    print()
    if FAILS:
        print(f"VALIDATION FAILED ({len(FAILS)}):")
        for f in FAILS:
            print("  -", f)
        sys.exit(1)
    print("VALIDATION PASSED")


if __name__ == "__main__":
    main()
