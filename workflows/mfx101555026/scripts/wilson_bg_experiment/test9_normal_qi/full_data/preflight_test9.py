#!/usr/bin/env python
"""Pre-flight for the FULL-DATA Test 9 run (Normal qi + moment-matched Normal
Wilson prior on the Photon-latent setup). READ-ONLY.

Writes nothing except the optional --out-json summary. Exits non-zero if ANY
check fails; prints every check.

Reuses the UNMODIFIED Test 8 pre-flight module
(test8_photon_space/full_data/preflight_full.py) for the data checks:
  C2  inputs (manifest, chunks, bg prior, wilson_bg_running_sums.npy)
  C3  --mfx per-file provenance
  C4  corrected image_id (1:1 image_id <-> source_refl, dense)
  C5  gain window for every wavelength
  C6  exact steps/epoch
  C8  run dir absent, free disk
  C9  production src/ byte-identical to snapshot; protected files == HEAD
and adds Test 9 checks:
  T1  config: Photon-latent settings preserved; structural diff vs the
      Test 8-Claude config is ONLY loss.name + surrogates.qi.name; Test
      8-Claude config itself unchanged (sha256)
  T7  real factory build via Test 9 runtime injection:
        loss class + MRO, photon_mode/gain/fixed_gain/obs_min_var,
        PhotonNoiseLikelihood(min_var=1), frozen B/G,
        qi surrogate = NormalDistribution, qp/qbg surrogates == Test 8,
        real batch: qi is torch Normal, p_i is torch Normal with
        loc == scale == 1/tau == Gamma(1,tau).mean == .stddev,
        kl_i == closed-form Normal-Normal KL, loss finite,
        neg_ll / kl_prf / kl_bg / tau IDENTICAL to the Test 8-Claude loss
        on the same inputs, backward gives finite grads,
        registry refuses a second injection.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from copy import deepcopy
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
TEST9_DIR = HERE.parent
WBG_DIR = TEST9_DIR.parent
TEST8_DIR = WBG_DIR / "test8_photon_space"
TEST8_FULL = TEST8_DIR / "full_data"
for p in (TEST9_DIR, TEST8_DIR, TEST8_FULL):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import preflight_full as pf8  # noqa: E402  (unmodified Test 8 pre-flight)

check, header, find_key = pf8.check, pf8.header, pf8.find_key
FAILS, SUMMARY = pf8.FAILS, pf8.SUMMARY

REPO = pf8.REPO
REF_CONFIG = (
    REPO
    / "workflows/mfx101555026/configs/mfx_chunked_sqrt_squareplus_full_test8_claude_minvar1.yaml"
)
# sha256 of the reference Photon-latent config, recorded before Test 9 setup
# (test9_normal_qi/reference_sha256_before.txt).
REF_CONFIG_SHA256 = (
    "14e7effd52fc297a153a0ba3eb5bfb4d28f286ef0067809a1d0ec005707a7ce9"
)
LOSS_KEY = "monochromatic_wilson_test9_normal_qi"
SURROGATE_KEY = "normal_test9"
CORRECTED_TAG = "_corrected_imageid"


# --------------------------------------------------------------------- T1
def check_config_t9(cfg_path: Path, expect_epochs: int) -> dict:
    header("T1 config (Test 9)")
    cfg = yaml.safe_load(cfg_path.read_text())
    ref_txt = REF_CONFIG.read_bytes()
    ref = yaml.safe_load(ref_txt)
    la = cfg["loss"]["args"]
    print(f"  config:    {cfg_path}")
    print(f"  reference: {REF_CONFIG}")
    sha = hashlib.sha256(ref_txt).hexdigest()
    check(
        "reference Test 8-Claude config unchanged (sha256)",
        sha == REF_CONFIG_SHA256,
        sha[:16],
    )
    check(f"loss.name == {LOSS_KEY}", cfg["loss"]["name"] == LOSS_KEY,
          cfg["loss"]["name"])
    check(f"surrogates.qi.name == {SURROGATE_KEY}",
          cfg["surrogates"]["qi"]["name"] == SURROGATE_KEY,
          cfg["surrogates"]["qi"]["name"])
    check("photon_mode == claude_latent",
          la.get("photon_mode") == "claude_latent", str(la.get("photon_mode")))
    check("gain_source == wavelength",
          la.get("gain_source") == "wavelength", str(la.get("gain_source")))
    check("fixed_gain is null",
          "fixed_gain" in la and la["fixed_gain"] is None,
          repr(la.get("fixed_gain")))
    mv = list(find_key(cfg, "obs_min_var"))
    check("exactly one obs_min_var == 1.0",
          len(mv) == 1 and float(mv[0]) == 1.0, str(mv))
    check(
        "B/G: image_level_wilson true, wilson_bg_init cctbx, "
        "wilson_bg_trainable false",
        la.get("image_level_wilson") is True
        and la.get("wilson_bg_init") == "cctbx"
        and la.get("wilson_bg_trainable") is False,
    )
    check("observation_likelihood normal (Poisson would clamp negative rates)",
          la.get("observation_likelihood") == "normal")
    check(f"trainer.max_epochs == {expect_epochs}",
          int(cfg["trainer"]["max_epochs"]) == expect_epochs,
          str(cfg["trainer"]["max_epochs"]))
    cd = cfg["data_loader"]["args"]["chunk_dir"]
    check("chunk_dir == Test 8-Claude chunk_dir (corrected image_id, sqrt_squareplus)",
          cd == ref["data_loader"]["args"]["chunk_dir"]
          and CORRECTED_TAG in cd and cd.rstrip("/").endswith("chunks_sqrt_squareplus"),
          cd)
    seeds = [k for k in ("seed", "random_seed", "seed_everything")
             if list(find_key(cfg, k))]
    check("no seed key in config (baseline sets none)", not seeds, str(seeds))

    a, b = deepcopy(ref), deepcopy(cfg)
    for d in (a, b):
        d["loss"]["name"] = "<allowed>"
        d["surrogates"]["qi"]["name"] = "<allowed>"
    diff_keys = sorted(
        k for k in set(a) | set(b) if a.get(k) != b.get(k)
    )
    check(
        "identical to Test 8-Claude except loss.name and surrogates.qi.name "
        "(qi args, loss args, data, optimizer, trainer, checkpoint, encoders, "
        "qp, qbg, predict_keys all equal)",
        a == b,
        f"differing top-level sections: {diff_keys}" if a != b else "",
    )
    check("surrogates.qi.args == Test 8-Claude foldednormal args",
          cfg["surrogates"]["qi"]["args"] == ref["surrogates"]["qi"]["args"],
          str(cfg["surrogates"]["qi"]["args"]))
    SUMMARY["config"] = str(cfg_path)
    SUMMARY["reference_config"] = str(REF_CONFIG)
    SUMMARY["max_epochs"] = int(cfg["trainer"]["max_epochs"])
    SUMMARY["batch_size"] = int(cfg["data_loader"]["args"]["batch_size"])
    return cfg


# --------------------------------------------------------------------- T7
def _build(cfg_path: Path, chunk_override: str | None):
    from integrator.utils import (
        apply_dataset_defaults,
        construct_data_loader,
        construct_integrator,
        inject_binning_labels,
        load_config,
        prepare_per_bin_priors,
        resolve_config,
    )

    cfg = load_config(str(cfg_path))
    if chunk_override:
        cfg["data_loader"]["args"]["chunk_dir"] = chunk_override
    cfg = resolve_config(apply_dataset_defaults(cfg))
    prepare_per_bin_priors(cfg)
    dl = construct_data_loader(cfg)
    dl.setup()
    inject_binning_labels(dl, cfg)
    cfg["loss"]["args"]["n_images"] = dl.n_images
    return cfg, dl, construct_integrator(deepcopy(cfg))


def check_build_t9(cfg_path: Path, chunk_override: str | None) -> None:
    header("T7 real factory build + real batch (Test 9 runtime injection)")
    import torch
    from torch.distributions import Gamma, Normal

    import run_test8  # unmodified
    import run_test9
    from normal_prior_loss import (
        MonochromaticWilsonLossTest9NormalQi,
        NormalWilsonPriorMixin,
    )
    from normal_qi_surrogate import NormalDistribution
    from photon_space_likelihood import MonochromaticWilsonLossTest8

    from integrator.data_loaders.chunked_data_module import ChunkedDataset
    from integrator.registry import REGISTRY

    pre = {c: set(REGISTRY[c]) for c in ("surrogates", "loss")}
    run_test9.inject_test9_into_registry()
    run_test8._inject_test8_loss_into_registry()  # for the Test 8 comparison
    check(
        "injection added only the Test 9 (+ Test 8 comparison) keys",
        set(REGISTRY["surrogates"]) - pre["surrogates"] == {SURROGATE_KEY}
        and set(REGISTRY["loss"]) - pre["loss"]
        == {LOSS_KEY, run_test8.REGISTRY_KEY},
    )
    try:
        run_test9.inject_test9_into_registry()
        refused = False
    except RuntimeError:
        refused = True
    check("second injection refuses to overwrite existing keys", refused)

    cfg9, dl, integ9 = _build(cfg_path, chunk_override)
    _, _, integ8 = _build(REF_CONFIG, chunk_override)
    loss9, loss8 = integ9.loss, integ8.loss
    om = loss9.observation_model

    check("loss class MonochromaticWilsonLossTest9NormalQi; MRO Test8 -> MWL -> NormalPrior -> WilsonLoss",
          type(loss9) is MonochromaticWilsonLossTest9NormalQi
          and [c.__name__ for c in type(loss9).__mro__[:5]]
          == ["MonochromaticWilsonLossTest9NormalQi", "MonochromaticWilsonLossTest8",
              "MonochromaticWilsonLoss", "NormalWilsonPriorMixin", "WilsonLoss"],
          str([c.__name__ for c in type(loss9).__mro__[:5]]))
    check("Test 8 forward runs first; WilsonLoss.forward replaced by NormalWilsonPriorMixin.forward",
          type(loss8) is MonochromaticWilsonLossTest8
          and type(loss9).forward is MonochromaticWilsonLossTest8.forward
          and super(type(loss8).__mro__[1], loss9).forward.__func__
          is NormalWilsonPriorMixin.forward)
    check("photon_mode claude_latent / gain wavelength / fixed_gain None (same as Test 8 build)",
          loss9.photon_mode == loss8.photon_mode == "claude_latent"
          and loss9.gain_source == loss8.gain_source == "wavelength"
          and loss9.fixed_gain is None and loss8.fixed_gain is None)
    check("observation_model PhotonNoiseLikelihood(normal), min_var 1.0",
          type(om).__name__ == "PhotonNoiseLikelihood"
          and om.name == "normal" and om.min_var == 1.0,
          f"{type(om).__name__}/{om.name}/{om.min_var}")
    check("B/G frozen, sized n_images, equal to Test 8 build",
          not loss9.raw_B_by_image.weight.requires_grad
          and not loss9.raw_G_by_image.weight.requires_grad
          and loss9.raw_B_by_image.num_embeddings == dl.n_images
          and torch.equal(loss9.raw_B_by_image.weight, loss8.raw_B_by_image.weight)
          and torch.equal(loss9.raw_G_by_image.weight, loss8.raw_G_by_image.weight),
          f"n_images={dl.n_images}")
    check("bg prior buffers + KL weights equal to Test 8",
          torch.equal(loss9.bg_rate, loss8.bg_rate)
          and torch.equal(loss9.bg_concentration, loss8.bg_concentration)
          and (loss9.profile_kl_weight, loss9.background_kl_weight, loss9.intensity_kl_weight)
          == (loss8.profile_kl_weight, loss8.background_kl_weight, loss8.intensity_kl_weight))
    s9, s8 = integ9.surrogates, integ8.surrogates
    check("qi surrogate NormalDistribution; Test 8 qi is FoldedNormalDistribution",
          type(s9["qi"]) is NormalDistribution
          and type(s8["qi"]).__name__ == "FoldedNormalDistribution")
    check("qi surrogate params identical in names/shapes to Test 8 FoldedNormal",
          {k: v.shape for k, v in s9["qi"].state_dict().items()}
          == {k: v.shape for k, v in s8["qi"].state_dict().items()})
    check("qp, qbg surrogates same classes as Test 8",
          type(s9["qp"]) is type(s8["qp"]) and type(s9["qbg"]) is type(s8["qbg"]),
          f"{type(s9['qp']).__name__}, {type(s9['qbg']).__name__}")
    n9 = sum(p.numel() for p in integ9.parameters())
    n8 = sum(p.numel() for p in integ8.parameters())
    check("total parameter count identical to Test 8", n9 == n8, f"{n9} vs {n8}")

    # real batch
    picks = sorted(dl.chunk_dirs)
    torch.manual_seed(0)
    batch = next(iter(ChunkedDataset(
        chunk_dirs=[picks[0]], numeric_columns=dl.numeric_columns,
        string_columns=[], filter_key="is_train", batch_size=dl.batch_size)))
    counts, shoebox, mask, meta = batch
    out = integ9(*batch)
    fo, qi = out["forward_out"], out["qi"]
    check("qi posterior is exactly torch.distributions.Normal",
          type(qi) is Normal, type(qi).__name__)

    d = meta["d"]
    s_sq = 1.0 / (4.0 * d.clamp(min=1e-6).pow(2))
    tau9 = loss9._get_tau(meta, s_sq, d.device)
    tau8 = loss8._get_tau(meta, s_sq, d.device)
    p_i = loss9._build_intensity_prior(tau9)
    g = Gamma(torch.ones_like(tau9), tau9.clamp(min=loss9.eps))
    rel_m = float(((p_i.mean - g.mean).abs() / g.mean).max())
    rel_s = float(((p_i.stddev - g.stddev).abs() / g.stddev).max())
    check("tau identical to Test 8 (per-reflection, frozen cctbx B/G)",
          torch.equal(tau9, tau8))
    check("qi prior is exactly torch.distributions.Normal, loc == scale == 1/tau",
          type(p_i) is Normal and torch.equal(p_i.loc, p_i.scale)
          and torch.allclose(p_i.loc, 1.0 / tau9.clamp(min=loss9.eps)))
    check("Normal prior mean/std == Gamma(1, tau) mean/std",
          rel_m < 1e-6 and rel_s < 1e-6, f"max rel err mean={rel_m:.1e} std={rel_s:.1e}")
    SUMMARY["prior_mu_range_photons"] = [float(p_i.loc.min()), float(p_i.loc.max())]

    kw = dict(rate=fo["rates"], counts=fo["counts"], qp=out["qp"], qbg=out["qbg"],
              mask=fo["mask"], group_labels=meta["group_label"].long(), metadata=meta)
    ld9 = loss9(qi=qi, **kw)
    with torch.no_grad():
        # Test 8 loss on the SAME rate/counts/qp/qbg; its qi-KL needs a
        # FoldedNormal/Gamma-compatible qi, so give it Test 8's own qi type.
        from integrator.model.distributions.folded_normal import FoldedNormal
        ld8 = loss8(qi=FoldedNormal(qi.loc.detach(), qi.scale.detach()), **kw)
    for k in ("neg_ll_mean", "kl_prf_mean", "kl_bg_mean"):
        check(f"{k} identical to Test 8-Claude loss (Photon-latent path unchanged)",
              torch.equal(ld9[k].detach(), ld8[k].detach()),
              f"{float(ld9[k]):.6g} vs {float(ld8[k]):.6g}")
    mq, sq, mp, sp = qi.loc, qi.scale, p_i.loc, p_i.scale
    kl_cf = (torch.log(sp / sq) + (sq**2 + (mq - mp) ** 2) / (2 * sp**2) - 0.5)
    kl_cf = (kl_cf * loss9.intensity_kl_weight).mean()
    check("kl_i == closed-form Normal-Normal KL (no MC)",
          torch.allclose(ld9["kl_i_mean"], kl_cf, rtol=1e-5),
          f"{float(ld9['kl_i_mean']):.6g} vs {float(kl_cf):.6g}")
    check("one real batch Test 9 loss finite", bool(torch.isfinite(ld9["loss"])),
          f"loss={float(ld9['loss']):.4g} nll={float(ld9['neg_ll_mean']):.4g} "
          f"kl_i={float(ld9['kl_i_mean']):.4g}")
    ld9["loss"].backward()
    grads = [p.grad for p in integ9.parameters() if p.grad is not None]
    check("backward: grads exist and are finite",
          len(grads) > 0 and all(bool(torch.isfinite(g_).all()) for g_ in grads),
          f"{len(grads)} tensors")
    check("frozen B/G received no grad",
          loss9.raw_B_by_image.weight.grad is None
          and loss9.raw_G_by_image.weight.grad is None)

    # wrong-type guards
    try:
        loss9(qi=FoldedNormal(qi.loc.detach(), qi.scale.detach()), **kw)
        guard = False
    except TypeError:
        guard = True
    check("FoldedNormal qi is rejected by the Test 9 loss (TypeError)", guard)

    with torch.no_grad():
        neg_loc = float((qi.loc < 0).float().mean())
        neg_rate = float((fo["rates"] < 0).float().mean())
    print(f"  init: frac qi.loc<0 = {neg_loc:.3f}; frac rate samples<0 = {neg_rate:.4f}")
    SUMMARY.update(
        batch_loss=float(ld9["loss"]), batch_nll=float(ld9["neg_ll_mean"]),
        batch_kl_i=float(ld9["kl_i_mean"]), init_frac_qi_loc_neg=neg_loc,
        init_frac_rate_neg=neg_rate,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--expect-epochs", type=int, default=25)
    ap.add_argument("--min-free-tb", type=float, default=2.0)
    ap.add_argument("--nproc", type=int, default=8)
    ap.add_argument("--chunk-dir-override", default=None,
                    help="SMOKE/DIAGNOSTIC ONLY: build T7 on a different chunk_dir")
    ap.add_argument("--skip-scan", action="store_true",
                    help="SMOKE ONLY: skip the full C3-C6 chunk scan")
    ap.add_argument("--out-json", default=None)
    a = ap.parse_args()

    # point the reused C9 src check at the Test 9 snapshot (same content as
    # Test 8's; recorded before Test 9 files were created)
    pf8.SRC_SNAPSHOT = TEST9_DIR / "src_sha256_before.txt"

    cfg_path = Path(a.config)
    cfg = check_config_t9(cfg_path, a.expect_epochs)
    chunk_dir = Path(a.chunk_dir_override or cfg["data_loader"]["args"]["chunk_dir"])
    if a.chunk_dir_override:
        print(f"\n  NOTE: --chunk-dir-override in effect (smoke only): {chunk_dir}")
        SUMMARY["chunk_dir_override"] = str(chunk_dir)
    m = pf8.check_inputs(chunk_dir)
    if m is not None:
        if not a.skip_scan:
            pf8.scan_chunks(chunk_dir, m,
                            int(cfg["data_loader"]["args"]["batch_size"]), a.nproc)
        else:
            print("  (C3-C6 full scan skipped: --skip-scan)")
            SUMMARY["scan_skipped"] = True
        try:
            check_build_t9(cfg_path, a.chunk_dir_override)
        except Exception as e:  # report, don't hide
            import traceback
            traceback.print_exc()
            check("T7 real factory build", False, f"{type(e).__name__}: {e}")
    else:
        print("  (C3-T7 skipped: inputs missing)")
    pf8.check_outputs_and_src(Path(a.run_dir), a.min_free_tb)

    if "steps_per_epoch" in SUMMARY:
        SUMMARY["total_optimizer_steps"] = SUMMARY["steps_per_epoch"] * SUMMARY["max_epochs"]
    SUMMARY.pop("_chunk_train_batches", None)
    SUMMARY["fails"] = FAILS
    header("SUMMARY")
    for k, v in SUMMARY.items():
        print(f"  {k}: {v}")
    if a.out_json:
        Path(a.out_json).write_text(json.dumps(SUMMARY, indent=2))
    if FAILS:
        print(f"\nPRE-FLIGHT FAILED ({len(FAILS)}):")
        for f in FAILS:
            print(f"  - {f}")
        sys.exit(1)
    print("\nPRE-FLIGHT PASSED")


if __name__ == "__main__":
    main()
