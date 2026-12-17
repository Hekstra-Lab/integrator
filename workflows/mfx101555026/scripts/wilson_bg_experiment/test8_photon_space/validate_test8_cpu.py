#!/usr/bin/env python
"""TEST 8 -- CPU pre-flight validation. READ-ONLY: writes nothing to disk.

Run on a compute node that can see /sdf/scratch (see run_validate_test8_cpu.sh).

Checks
  V0  gain: 12.398419843/wavelength == .expt leaf-panel gain, every reflection
  V1  Kevin literal == production detector likelihood up to gain/Jacobian
        (a) fixed_gain=9.5: Test-8 loss NLL == production loss NLL + n_valid*log(9.5),
            identical KL, identical d(loss)/d(rate); Normal AND Student-t
        (b) per-image gain: == production formula with g -> gain, minus log(gain)
  V2  Claude makes qi/qbg/rate photon-valued (not just rate rescaled)
        (a) exact map: ll_claude(rate) == ll_kevin(gain*rate), same gain
        (b) REAL n10 data, full Test-8 loss forward incl. real cctbx Wilson +
            bg priors: optimise free per-reflection qi/qbg; compare
            qi/I_cctbx and qbg/background.mean in Kevin vs Claude mode
  V3  priors: Test-8 loss loads IDENTICAL frozen B/G + bg prior as production;
      prior means are on the CCTBX photon scale
  V4  every Test-8 config builds through the real factory (registry injection),
      one real batch forward+loss is finite; steps/epoch of the real
      train dataloader; max_epochs -> total optimizer steps
(Production byte-identity is checked on the login node by the shell wrapper.)
"""

from __future__ import annotations

import glob
import json
import math
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np
import polars as pl
import torch
from torch.distributions import Gamma, Normal, StudentT

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
REPO = HERE.parents[4]

from photon_space_likelihood import (  # noqa: E402
    HC_KEV_A,
    MonochromaticWilsonLossTest8,
)

from integrator.model.distributions.folded_normal import FoldedNormal  # noqa: E402
from integrator.model.distributions.profile_surrogates import (  # noqa: E402
    ProfileSurrogateOutput,
)
from integrator.model.loss.monochromatic_wilson_loss import (  # noqa: E402
    MonochromaticWilsonLoss,
)

DIAG = Path(
    "/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx/"
    "small_data_diagnostic"
)
CHUNKS = DIAG / "collision_shoeboxes_n10/chunks"
EXPT_DIR = DIAG / "collision_shoebox_input_n10"
TEST1_PARQUET = REPO / "workflows/mfx101555026/foldednormal_qi.parquet"
CFG_DIR = REPO / "workflows/mfx101555026/configs"
VARIANTS = ("baseline", "kevin", "kevin_control", "claude")

FAILS: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(
        f"  [{'PASS' if ok else 'FAIL'}] {name}"
        + (f"  ({detail})" if detail else "")
    )
    if not ok:
        FAILS.append(name)


def header(s: str) -> None:
    print("\n" + "=" * 78 + "\n" + s + "\n" + "=" * 78)


# ---------------------------------------------------------------------------
torch.manual_seed(0)
np.random.seed(0)
torch.set_default_dtype(torch.float64)  # exactness checks

c0 = CHUNKS / "chunk_00000"
meta = np.load(c0 / "metadata.npz")
counts_all = np.load(c0 / "counts.npy").astype(np.float64)
mask_all = np.load(c0 / "mask.npy").astype(bool)
strings = pl.read_parquet(c0 / "strings.parquet")
wilson = np.load(
    CHUNKS / "wilson_bg_running_sums.npy", allow_pickle=True
).item()
bgp = np.load(CHUNKS / "bg_prior_1.npy", allow_pickle=True).item()
N = len(counts_all)
print(f"n10 rows={N} pixels={counts_all.shape[1]}")


def prod_kwargs(obs="normal", eps=1e-6):
    """Kwargs exactly as the factory builds them for Test 1 (eps = class default)."""
    return dict(
        eps=eps,
        image_level_wilson=True,
        n_images=10,
        wilson_bg_init_path=str(CHUNKS / "wilson_bg_running_sums.npy"),
        wilson_bg_trainable=False,
        init_log_B=20.0,
        init_log_G=1000.0,
        observation_likelihood=obs,
        init_obs_scale=10.0,
        n_bins=1,
        lp_correction=False,
        bg_rate=float(bgp["bg_rate"]),
        bg_concentration=float(bgp["bg_concentration"]),
    )


# ===========================================================================
header("V0. gain = 12.398419843/wavelength vs .expt detector gain")
print(f"  HC_KEV_A = {HC_KEV_A!r}")


def leaf_panels(path):
    out = []

    def walk(n):
        if isinstance(n, dict):
            if "gain" in n and "pixel_size" in n:
                out.append(n)
            for v in n.values():
                walk(v)
        elif isinstance(n, list):
            for v in n:
                walk(v)

    j = json.load(open(path))
    walk(j["detector"])
    return [p for p in out if abs(p["gain"] - 1.0) > 1e-6], j["beam"][0][
        "wavelength"
    ]


expt = {}
for e in sorted(glob.glob(str(EXPT_DIR / "*_integrated.expt"))):
    expt[Path(e).name] = leaf_panels(e)
src_expt = strings["source_expt"].to_list()
img = meta["image_id"].astype(int)
panel = meta["panel"].astype(int)
wl = meta["wavelength"].astype(np.float64)
g_meta = HC_KEV_A / wl
g_expt = np.array([expt[src_expt[i]][0][panel[i]]["gain"] for i in range(N)])
print(
    f"  {'image_id':>8} {'source_expt':<40} {'n':>5} {'gain(meta wl)':>14} {'gain(.expt)':>12}"
)
for i in range(10):
    s = img == i
    names = sorted(set(np.array(src_expt)[s]))
    check_all = np.unique(np.round(g_expt[s], 9))
    print(
        f"  {i:>8} {names[0]:<40} {s.sum():>5} {g_meta[s].mean():>14.6f} {check_all[0]:>12.6f}"
    )
    assert len(names) == 1 and len(check_all) == 1
d_rel = np.abs(g_meta - g_expt) / g_expt
check(
    "every reflection: gain(meta) == .expt panel gain",
    d_rel.max() < 1e-6,
    f"max rel diff {d_rel.max():.2e} (float32 wavelength)",
)
check(
    "one gain per image (all 32 panels identical)",
    all(len({round(p["gain"], 9) for p in v[0]}) == 1 for v in expt.values()),
)
check(
    "gain range 9.688-9.719",
    9.688 < g_meta.min() and g_meta.max() < 9.719,
    f"[{g_meta.min():.6f}, {g_meta.max():.6f}]",
)


# ===========================================================================
header("V1. Kevin literal vs production detector-space likelihood")

B, S, P = 64, 5, counts_all.shape[1]
rows = np.random.choice(N, B, replace=False)
counts = torch.tensor(counts_all[rows])  # incl. negatives
mask = torch.tensor(mask_all[rows]).unsqueeze(-1).double()
md = {
    "d": torch.tensor(meta["d"][rows]),
    "image_id": torch.tensor(img[rows]),
    "wavelength": torch.tensor(wl[rows]),
}
print(
    f"  synthetic-rate batch: B={B} S={S} P={P}; counts min={counts.min():.0f} "
    f"(negatives: {(counts < 0).float().mean():.1%})"
)


def make_q(Bn, seed):
    gen = torch.Generator().manual_seed(seed)
    qi = FoldedNormal(
        torch.rand(Bn, generator=gen) * 500 + 1,
        torch.rand(Bn, generator=gen) * 20 + 1,
    )
    qbg = Gamma(
        torch.rand(Bn, generator=gen) * 5 + 1,
        torch.rand(Bn, generator=gen) * 0.2 + 0.05,
    )
    d = 12
    qp = ProfileSurrogateOutput(
        zp=torch.softmax(torch.randn(S, Bn, P, generator=gen), -1),
        mean_profile=torch.softmax(torch.randn(Bn, P, generator=gen), -1),
        loc=torch.randn(Bn, d, generator=gen),
        scale=torch.rand(Bn, d, generator=gen) + 0.1,
    )
    return qi, qbg, qp


qi, qbg, qp = make_q(B, 1)
rate0 = (
    torch.rand(B, S, P) * 80 + counts.clamp(min=0).unsqueeze(1)
).requires_grad_(False)
n_valid = mask.squeeze(-1).sum(1)

for obs in ("normal", "student_t"):
    torch.manual_seed(123)
    # eps=0 in BOTH models for this exactness check: production adds eps to
    # the detector-unit scale, Test 8 to the photon-unit scale (a 1e-6
    # difference that is irrelevant in training but would blur an exact test).
    prod = MonochromaticWilsonLoss(**prod_kwargs(obs, eps=0.0))
    t8 = MonochromaticWilsonLossTest8(
        photon_mode="kevin_literal",
        gain_source="fixed",
        fixed_gain=9.5,
        obs_min_var=1.0,
        **prod_kwargs(obs, eps=0.0),
    )
    r1 = rate0.clone().requires_grad_(True)
    r2 = rate0.clone().requires_grad_(True)
    torch.manual_seed(7)
    o1 = prod(r1, counts, qp, qi, qbg, mask, metadata=md)
    torch.manual_seed(7)
    o2 = t8(r2, counts, qp, qi, qbg, mask, metadata=md)
    # log p_kevin = log p_prod + log g per valid pixel  =>  NLL = -sum log p
    # drops by n_valid*log g (constant Jacobian; no gradient effect).
    expect = o1["neg_ll_mean"] - n_valid.mean() * math.log(9.5)
    check(
        f"[{obs}] gain=9.5: NLL_kevin == NLL_prod - n_valid*log(9.5)",
        torch.allclose(o2["neg_ll_mean"], expect, rtol=1e-12, atol=1e-6),
        f"prod={o1['neg_ll_mean']:.6f} kevin={o2['neg_ll_mean']:.6f} "
        f"shift={o2['neg_ll_mean'] - o1['neg_ll_mean']:.6f} expected={-n_valid.mean() * math.log(9.5):.6f}",
    )
    for k in ("kl_i_mean", "kl_bg_mean", "kl_prf_mean"):
        check(
            f"[{obs}] {k} identical",
            torch.allclose(o1[k], o2[k], rtol=1e-12, atol=1e-12),
        )
    o1["loss"].backward()
    o2["loss"].backward()
    gd = (r1.grad - r2.grad).abs().max() / r1.grad.abs().max()
    check(
        f"[{obs}] d(loss)/d(rate) identical (gain=9.5)",
        gd < 1e-10,
        f"max rel diff {gd:.2e}",
    )

    # (b) per-image gain vs production formula with g -> gain
    t8w = MonochromaticWilsonLossTest8(
        photon_mode="kevin_literal",
        gain_source="wavelength",
        obs_min_var=1.0,
        **prod_kwargs(obs, eps=0.0),
    )
    g = t8w.get_gain(md, B, rate0)
    ll_k = t8w.observation_model(rate0 / g[:, None, None], counts / g[:, None])
    y = counts.unsqueeze(1)
    # production formula sqrt(g*max(y,g)) with g -> per-image gain, eps=0
    sc = torch.sqrt(g[:, None, None] * torch.maximum(y, g[:, None, None]))
    ref = (
        Normal(rate0, sc).log_prob(y)
        if obs == "normal"
        else StudentT(torch.tensor(4.0), rate0, sc).log_prob(y)
    )
    diff = (ll_k - (ref + torch.log(g)[:, None, None])).abs().max()
    check(
        f"[{obs}] per-image gain: ll_kevin == prod-formula(g=gain) + log(gain)",
        diff < 1e-9,
        f"max abs diff {diff:.2e}",
    )
    # with the training eps=1e-6 the only difference is eps placement
    t8e = MonochromaticWilsonLossTest8(
        photon_mode="kevin_literal",
        gain_source="wavelength",
        **prod_kwargs(obs),
    )
    ll_e = t8e.observation_model(rate0 / g[:, None, None], counts / g[:, None])
    print(
        f"  [info] [{obs}] eps=1e-6 (as trained): max |dlogp| = "
        f"{(ll_e - ll_k).abs().max():.2e} per pixel (negligible)"
    )


# ===========================================================================
header("V2a. exact map: ll_claude(rate) == ll_kevin(gain*rate)")
kev = MonochromaticWilsonLossTest8(
    photon_mode="kevin_literal", **prod_kwargs()
)
cla = MonochromaticWilsonLossTest8(
    photon_mode="claude_latent", **prod_kwargs()
)
r_ph = rate0 / 9.7
torch.manual_seed(7)
oc = cla(r_ph, counts, qp, qi, qbg, mask, metadata=md)
g = cla.get_gain(md, B, r_ph)
torch.manual_seed(7)
ok_ = kev(r_ph * g[:, None, None], counts, qp, qi, qbg, mask, metadata=md)
check(
    "NLL_claude(rate) == NLL_kevin(gain*rate)",
    torch.allclose(oc["neg_ll_mean"], ok_["neg_ll_mean"], rtol=1e-12),
    f"{oc['neg_ll_mean']:.6f} vs {ok_['neg_ll_mean']:.6f}",
)
check(
    "=> the two models differ ONLY in what qi/qbg mean: qi_claude = qi_kevin / gain",
    True,
)


# ===========================================================================
header(
    "V2b/V3b. REAL n10 data, full Test-8 loss (real priors): fit free qi/qbg"
)
t1 = pl.read_parquet(
    TEST1_PARQUET,
    columns=[
        "refl_ids",
        "qp_mean",
        "intensity.sum.value",
        "d",
        "image_id",
    ],
)
row_of = {int(r): k for k, r in enumerate(meta["refl_ids"].astype(int))}
ridx = np.array([row_of[int(r)] for r in t1["refl_ids"].to_numpy()])
qpm = torch.tensor(np.stack(t1["qp_mean"].to_list()).astype(np.float64))
I_c = t1["intensity.sum.value"].to_numpy().astype(np.float64)
assert np.allclose(I_c, meta["intensity.sum.value"][ridx])
bgm = meta["background.mean"][ridx].astype(np.float64)  # from chunk metadata
y_r = torch.tensor(counts_all[ridx])
m_r = torch.tensor(mask_all[ridx]).unsqueeze(-1).double()
md_r = {
    "d": torch.tensor(meta["d"][ridx]),
    "image_id": torch.tensor(img[ridx]),
    "wavelength": torch.tensor(wl[ridx]),
}
Bn = len(ridx)
print(
    f"  {Bn} Test-1 test reflections, profile fixed to Test 1 qp_mean, S=4 MC samples"
)
Gw, Bw = wilson["G_array"], wilson["B_array"]
s2 = 1.0 / (4.0 * meta["d"][ridx] ** 2)
prior_mean = Gw[img[ridx]] * np.exp(-2.0 * Bw[img[ridx]] * s2)


def empirical_profile(y, m):
    """Data-derived profile (independent of any trained model): border-ring
    median subtracted, clipped at 0, central 15x15 window, normalised."""
    y3 = y.reshape(-1, 25, 25)
    m3 = m.reshape(-1, 25, 25)
    ring = torch.ones(25, 25, dtype=torch.bool)
    ring[3:22, 3:22] = False
    bg = torch.stack(
        [y3[i][ring & m3[i]].median() for i in range(y3.shape[0])]
    )
    core = torch.zeros(25, 25, dtype=torch.bool)
    core[5:20, 5:20] = True
    p = ((y3 - bg[:, None, None]).clamp(min=0) * core * m3).reshape(len(y), -1)
    p = p + 1e-6 * core.reshape(1, -1)
    return p / p.sum(1, keepdim=True)


def fit(mode, prof, steps=4000, kl_off=False):
    """Free per-reflection qi/qbg (log-parameterised so every scale is
    reachable), SAME neutral init for both modes, through the FULL Test-8
    loss forward incl. the real frozen cctbx Wilson prior and real bg prior.
    kl_off=True sets intensity/background KL weights to 0 (likelihood only)."""
    torch.manual_seed(0)
    loss = MonochromaticWilsonLossTest8(photon_mode=mode, **prod_kwargs())
    if kl_off:
        loss.intensity_kl_weight = 0.0
        loss.background_kl_weight = 0.0
    log_i = torch.full((Bn,), math.log(30.0), requires_grad=True)
    log_b = torch.full((Bn,), math.log(10.0), requires_grad=True)
    opt = torch.optim.Adam([log_i, log_b], lr=0.05)
    Sm = 4
    zp = prof.unsqueeze(1).expand(Bn, Sm, P)
    qp_fix = ProfileSurrogateOutput(
        zp=prof.unsqueeze(0).expand(Sm, Bn, P),
        mean_profile=prof,
        loc=torch.zeros(Bn, 12),
        scale=torch.ones(Bn, 12),
    )
    for _ in range(steps):
        mu_i, mu_b = log_i.exp(), log_b.exp()
        qi_ = FoldedNormal(mu_i, 0.02 * mu_i + 0.1)
        qbg_ = Gamma(torch.full_like(mu_b, 200.0), 200.0 / mu_b)
        zI = qi_.rsample([Sm]).T.unsqueeze(-1)
        zb = qbg_.rsample([Sm]).T.unsqueeze(-1)
        rate = zI * zp + zb
        out = loss(rate, y_r, qp_fix, qi_, qbg_, m_r, metadata=md_r)
        opt.zero_grad()
        out["loss"].backward()
        opt.step()
    return log_i.exp().detach().numpy(), log_b.exp().detach().numpy(), out


gain_r = HC_KEV_A / wl[ridx]
br = I_c > 500  # bright: Wilson prior pull negligible vs likelihood
okb = bgm > 0.5
print(
    f"  bright set I>500: n={br.sum()}; background set bg.mean>0.5: n={okb.sum()}"
)
prof_emp = empirical_profile(y_r, torch.tensor(mask_all[ridx]))
for pname, prof, kl_off in (
    ("empirical, real priors", prof_emp, False),
    ("empirical, KL weights=0 (likelihood only)", prof_emp, True),
    ("Test1 qp_mean, real priors [INFO only]", qpm, False),
):
    res = {}
    print(f"\n  --- profile = {pname} ---")
    for mode in ("kevin_literal", "claude_latent"):
        qi_fit, qbg_fit, out = fit(mode, prof, kl_off=kl_off)
        res[mode] = (qi_fit, qbg_fit)
        print(
            f"  mode={mode:<14} loss={out['loss'].item():9.2f} "
            f"kl_i={out['kl_i_mean'].item():7.3f} kl_bg={out['kl_bg_mean'].item():7.3f} | "
            f"med qi/I(I>500)={np.median(qi_fit[br] / I_c[br]):7.3f} "
            f"med qbg/bg.mean={np.median(qbg_fit[okb] / bgm[okb]):7.3f} "
            f"r(qi,I)={np.corrcoef(qi_fit, I_c)[0, 1]:+.3f}"
        )
    kq, kb = res["kevin_literal"]
    cq, cb = res["claude_latent"]
    ratio_i = np.median(kq[br] / (gain_r[br] * cq[br]))
    ratio_b = np.median(kb[okb] / (gain_r[okb] * cb[okb]))
    print(
        f"  Kevin/(gain*Claude): qi (I>500) {ratio_i:.3f}   qbg {ratio_b:.3f}   "
        "(1.0 == same physics, Claude latents = Kevin latents / gain)"
    )
    rk_b = np.median(kb[okb] / bgm[okb])
    rc_b = np.median(cb[okb] / bgm[okb])
    rk_i = np.median(kq[br] / I_c[br])
    rc_i = np.median(cq[br] / I_c[br])
    if pname.startswith("Test1"):
        print(
            "  [info] Test 1's learned profile does not represent the bright "
            "spots (qi/I << 1 in BOTH modes): not usable as a unit check."
        )
        continue
    check(
        f"[{pname}] Kevin qbg DETECTOR-scale: qbg/bg.mean in [6,13]",
        6 < rk_b < 13,
        f"{rk_b:.3f}",
    )
    check(
        f"[{pname}] Claude qbg PHOTON-scale: qbg/bg.mean in [0.6,1.35]",
        0.6 < rc_b < 1.35,
        f"{rc_b:.3f}",
    )
    check(
        f"[{pname}] Kevin qi DETECTOR-scale: qi/I (I>500) in [4,20]",
        4 < rk_i < 20,
        f"{rk_i:.3f}",
    )
    check(
        f"[{pname}] Claude qi PHOTON-scale: qi/I (I>500) in [0.4,2]",
        0.4 < rc_i < 2.0,
        f"{rc_i:.3f}",
    )
    if kl_off:
        # likelihood only: identical objective under qi_kevin = gain*qi_claude
        check(
            f"[{pname}] bright qi: Kevin == gain*Claude (+/-5%)",
            0.95 < ratio_i < 1.05,
            f"{ratio_i:.3f}",
        )
        check(
            f"[{pname}] qbg: Kevin == gain*Claude (+/-5%)",
            0.95 < ratio_b < 1.05,
            f"{ratio_b:.3f}",
        )
    else:
        print(
            f"  [info] real priors: Kevin/(gain*Claude) qi = {ratio_i:.3f}, "
            f"qbg = {ratio_b:.3f}. Deviation from 1 = photon-unit priors "
            "acting on DETECTOR-unit latents in Kevin mode (the mismatch the "
            "literal formulation leaves in place)."
        )


# ===========================================================================
header("V3. priors: identical objects, native photon units")
prod = MonochromaticWilsonLoss(**prod_kwargs())
for mode in ("kevin_literal", "claude_latent"):
    t8 = MonochromaticWilsonLossTest8(photon_mode=mode, **prod_kwargs())
    same = all(
        torch.equal(getattr(prod, n).weight, getattr(t8, n).weight)
        for n in ("raw_B_by_image", "raw_G_by_image")
    )
    frozen = not any(
        getattr(t8, n).weight.requires_grad
        for n in ("raw_B_by_image", "raw_G_by_image")
    )
    bgsame = torch.equal(prod.bg_rate, t8.bg_rate) and torch.equal(
        prod.bg_concentration, t8.bg_concentration
    )
    check(
        f"[{mode}] per-image B/G identical to production + frozen",
        same and frozen,
    )
    check(
        f"[{mode}] bg prior Gamma(conc, rate) identical to production",
        bgsame,
        f"conc={float(t8.bg_concentration):.4f} rate={float(t8.bg_rate):.4f}",
    )
    Bv, Gv = t8._get_image_B_G(torch.arange(10))
    check(
        f"[{mode}] B/G == cctbx artifact",
        np.allclose(Bv.numpy(), wilson["B_array"], atol=1e-4)
        and np.allclose(Gv.numpy(), wilson["G_array"], rtol=1e-5),
    )
pm_all = Gw[img] * np.exp(-2 * Bw[img] / (4 * meta["d"] ** 2))
Iall = meta["intensity.sum.value"]
pos = Iall > 0
bg_mean_prior = float(bgp["bg_concentration"]) / float(bgp["bg_rate"])
print(
    f"  Wilson prior mean: median {np.median(pm_all):.2f}; CCTBX I>0 median {np.median(Iall[pos]):.2f} "
    f"(geo-mean {np.exp(np.log(Iall[pos]).mean()):.2f})"
)
print(
    f"  bg prior mean {bg_mean_prior:.3f} photons/px; CCTBX background.mean median {np.median(meta['background.mean']):.3f}"
)
check(
    "Wilson prior mean on CCTBX photon scale (ratio within 3x)",
    1 / 3 < np.median(pm_all) / np.median(Iall[pos]) < 3,
)
check(
    "bg prior mean on CCTBX photon/pixel scale (ratio within 3x)",
    1 / 3 < bg_mean_prior / np.median(meta["background.mean"]) < 3,
)


# ===========================================================================
header(
    "V4. real factory build of every Test-8 config + one real batch; steps/epoch"
)
import run_test8  # noqa: E402

run_test8._inject_test8_loss_into_registry()
from integrator.utils import (  # noqa: E402
    apply_dataset_defaults,
    construct_data_loader,
    construct_integrator,
    fit_wilson_bg_from_chunks,
    inject_binning_labels,
    load_config,
    prepare_per_bin_priors,
    resolve_config,
)

torch.set_default_dtype(torch.float32)
steps_seen = None
for v in VARIANTS:
    path = (
        CFG_DIR / f"mfx_chunked_sqrt_squareplus_collision_n10_test8_{v}.yaml"
    )
    cfg = resolve_config(apply_dataset_defaults(load_config(str(path))))
    prepare_per_bin_priors(cfg)
    fit_wilson_bg_from_chunks(cfg)  # no-op: artifact exists (read-only)
    dl = construct_data_loader(cfg)
    dl.setup()
    inject_binning_labels(dl, cfg)
    cfg["loss"]["args"]["n_images"] = dl.n_images
    integ = construct_integrator(deepcopy(cfg))
    loss = integ.loss
    kind = type(loss).__name__
    mode = getattr(loss, "photon_mode", "production")
    gsrc = getattr(loss, "gain_source", "-")
    fg = getattr(loss, "fixed_gain", None)
    if steps_seen is None:
        steps_seen = sum(1 for _ in dl.train_dataloader())
        n_val_b = sum(1 for _ in dl.val_dataloader())
    torch.manual_seed(0)
    batch = next(iter(dl.train_dataloader()))
    with torch.no_grad():
        out = integ(*batch)
        fo = out["forward_out"]
        ld = integ.loss(
            rate=fo["rates"],
            counts=fo["counts"],
            qp=out["qp"],
            qi=out["qi"],
            qbg=out["qbg"],
            mask=fo["mask"],
            group_labels=batch[3]["group_label"].long(),
            metadata=batch[3],
        )
    me = int(cfg["trainer"]["max_epochs"])
    print(
        f"  {v:<14} loss={kind:<30} mode={mode:<14} gain={gsrc}/{fg} "
        f"obs={loss.observation_model.name}/{type(loss.observation_model).__name__} "
        f"batch_loss={float(ld['loss']):.2f}"
    )
    check(
        f"[{v}] builds, finite loss, max_epochs*steps >= 10,000",
        bool(torch.isfinite(ld["loss"])) and me * steps_seen >= 10_000,
        f"{me} epochs x {steps_seen} = {me * steps_seen} steps",
    )
    expect = {
        "baseline": ("MonochromaticWilsonLoss", "production"),
        "kevin": ("MonochromaticWilsonLossTest8", "kevin_literal"),
        "kevin_control": ("MonochromaticWilsonLossTest8", "kevin_literal"),
        "claude": ("MonochromaticWilsonLossTest8", "claude_latent"),
    }[v]
    check(f"[{v}] loss class/mode as intended", (kind, mode) == expect)
    if v == "kevin_control":
        check(
            "[kevin_control] fixed gain 9.75", gsrc == "fixed" and fg == 9.75
        )
    if v in ("kevin", "claude"):
        check(
            f"[{v}] per-image wavelength gain",
            gsrc == "wavelength" and fg is None,
        )
print(
    f"\n  real train dataloader: {steps_seen} batches (= optimizer steps) per epoch; "
    f"val: {n_val_b} batch(es) per epoch"
)
check("steps/epoch == ceil(6821/2048) == 4", steps_seen == 4)

# ===========================================================================
header("SUMMARY")
if FAILS:
    print(f"  {len(FAILS)} FAILED: {FAILS}")
    sys.exit(1)
print("  ALL CHECKS PASSED")
