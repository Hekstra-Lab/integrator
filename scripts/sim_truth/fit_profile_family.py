"""How well the `streak_kmix_v2_profile` family can represent the TRUE spot profiles, per number of components K.

For reflections sampled by `dump_profile_truth_examples.py --sample N` (their
noise-free true profiles p, `bragg * own` normalised, on the shoebox window)
and each K in --ks, the family's shape vector eta (3K + 3 numbers: K along and
K across widths, K weight logits, a centre shift, a tilt) is fitted per
reflection, with no prior, by minimising the cross-entropy -sum_k p_k log q_k(eta)
(Adam, from the class's own initial grid and, for K = 3, also from a trained
checkpoint's metadata prior mean; the better fit is kept). Per reflection:

    KL     = sum p log(p / q)             what the family cannot represent (nats)
    neff   = n_eff(q) / n_eff(p)           n_eff = 1 / sum x^2; < 1 the best fit is narrower
    cos2   = (sum q p)^2 / (sum q^2 sum p^2)  the profile efficiency of q against p
    edge   = mass of p in the outer 2-px frame of the window (a streak the window cuts off)
    kappa  = sum q p / sum q^2             the expected ratio of a profile fit with profile q
                                           and the true background to the true intensity,
                                           when the counts follow p: the bias the family
                                           itself imposes on the intensity

With --offsets u (or uv) each K is also fitted with every component centred its own
offset from the shared centre along the streak (or along and across), bounded by
--max-offset, starting from the best symmetric fit at zero offset, so it can only
improve on it: the family a per-component comet term would add (rows `family` =
`offsets_u` / `offsets_uv` beside `symmetric`).

reported by bins of i_true and of d. A family that can represent the truth has
KL ~ 0, neff ~ 1, kappa ~ 1.

With --prior NAME=CKPT:CONFIG (repeatable) it also evaluates each trained model's
PRIOR profile on the same reflections, the mean over 16 draws eta ~ N(theta0 +
f(m), sigma^2) with no data: the n_eff ratio and kappa that a reflection too
faint to move its shape would get (profile_prior.csv). --ks "" skips the family fit.

usage: python fit_profile_family.py --npz PROFILES.npz --metadata metadata.npy --config CONFIG
           [--ckpt CKPT] [--ks 3,5,7] [--steps 400] [--prior NAME=CKPT:CONFIG ...] [--offsets u|uv] --out DIR
"""

from __future__ import annotations

import argparse
import copy
from pathlib import Path

import numpy as np
import polars as pl
import torch
import yaml


def offset_profile(qp, phi, fxy, eta, off, mask, max_off):
    """The family's profile with component k centred off_k px from the shared centre (along u, or (u, v)).

    off is (B, K) for offsets along the streak or (B, K, 2) along and across; each is bounded to
    +-max_off by a tanh. off = 0 gives `qp.profile_from_eta` exactly."""
    u, v = qp.frame(phi, eta[..., -1], eta[..., :-1], fxy)
    a, c, w, _ = qp.unpack(eta[..., :-1])
    o = max_off * torch.tanh(off / max_off)
    ou = o if o.dim() == 2 else o[..., 0]
    ov = torch.zeros_like(ou) if o.dim() == 2 else o[..., 1]
    e = torch.exp(-0.5 * ((u[..., None] - ou[:, None, :]) ** 2 / (a[:, None, :] ** 2 + 1 / 12)
                          + (v[..., None] - ov[:, None, :]) ** 2 / (c[:, None, :] ** 2 + 1 / 12)))
    e = e * mask[..., None]
    e = e / e.sum(-2, keepdim=True).clamp_min(1e-300)
    g = (e * w[:, None, :]).sum(-1)
    floor = qp.base_floor / qp.decoder.weight.shape[0]
    q = (g + floor) * mask
    return q / q.sum(-1, keepdim=True)


def fit_offsets(qp, md, mask, p_true, eta0, kind, steps, max_off, lr=0.05):
    """Per-component centre offsets fitted jointly with eta, from eta0 and zero offset."""
    phi, fxy, _ = qp.eta_prior(md, mask)
    eta = eta0.clone().requires_grad_(True)
    shape = (eta0.shape[0], qp.K) if kind == "u" else (eta0.shape[0], qp.K, 2)
    off = eta0.new_zeros(shape).requires_grad_(True)
    opt = torch.optim.Adam([eta, off], lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        q = offset_profile(qp, phi, fxy, eta, off, mask, max_off)
        (-(p_true * torch.log(q.clamp_min(1e-30))).sum(-1)).sum().backward()
        opt.step()
    with torch.no_grad():
        q = offset_profile(qp, phi, fxy, eta, off, mask, max_off)
        ce = -(p_true * torch.log(q.clamp_min(1e-30))).sum(-1)
    return q, ce


def fit(qp, md, mask, p_true, eta0, steps, lr=0.05):
    eta = eta0.clone().requires_grad_(True)
    phi, fxy, _ = qp.eta_prior(md, mask)
    opt = torch.optim.Adam([eta], lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        q = qp.profile_from_eta(phi, fxy, eta, mask)
        loss = -(p_true * torch.log(q.clamp_min(1e-30))).sum(-1)
        loss.sum().backward()
        opt.step()
    with torch.no_grad():
        q = qp.profile_from_eta(phi, fxy, eta, mask)
        ce = -(p_true * torch.log(q.clamp_min(1e-30))).sum(-1)
    return eta.detach(), q, ce


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--npz", type=Path, required=True)
    ap.add_argument("--metadata", type=Path, required=True)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--ckpt", type=Path, default=None)
    ap.add_argument("--ks", default="3,5,7")
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--prior", action="append", default=[], help="NAME=CKPT:CONFIG, a trained model's prior profile")
    ap.add_argument("--offsets", default="none", choices=("none", "u", "uv"),
                    help="also fit per-component centre offsets along u (or u and v), from the best symmetric fit")
    ap.add_argument("--max-offset", type=float, default=6.0, help="bound on each component offset (px)")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    from integrator.io import load_data
    from integrator.utils.factory_utils import construct_integrator

    z = np.load(a.npz, allow_pickle=True)
    meta = {k: np.asarray(v) for k, v in load_data(a.metadata).items()}
    row_of = {int(r): i for i, r in enumerate(meta["refl_ids"])}
    rows = np.array([row_of[int(r)] for r in z["refl_ids"]])
    md = {k: torch.as_tensor(v[rows].astype(np.float64)) for k, v in meta.items()}
    P = torch.as_tensor(z["true_profile"].reshape(len(rows), -1), dtype=torch.float64)
    mask = torch.ones_like(P)
    ent = -(P * torch.log(P.clamp_min(1e-300))).sum(-1)
    n_eff_p = 1 / (P**2).sum(-1)
    side = int(round(P.shape[1] ** 0.5))
    frame = torch.ones(side, side, dtype=torch.bool)
    frame[2:-2, 2:-2] = False
    edge = (P * frame.reshape(-1)).sum(-1).numpy()
    cfg0 = yaml.safe_load(a.config.read_text())
    rows_out = []
    prior_rows = []
    for spec in a.prior:
        name, rest = spec.split("=", 1)
        ckp, cfgp = rest.split(":", 1)
        pc = yaml.safe_load(Path(cfgp).read_text())
        pc["integrator"]["args"].pop("init_from_checkpoint", None)
        qpp = construct_integrator(pc).surrogates["qp"]
        sdp = torch.load(ckp, map_location="cpu", weights_only=False)["state_dict"]
        qpp.load_state_dict({k[len("surrogates.qp."):]: v for k, v in sdp.items() if k.startswith("surrogates.qp.")})
        qpp = qpp.double().eval()
        torch.manual_seed(0)
        with torch.no_grad():
            phi, fxy, em = qpp.eta_prior(md, mask)
            sig = qpp.eta_sd.double()
            qs = torch.stack([qpp.profile_from_eta(phi, fxy, em + sig * torch.randn_like(em), mask) for _ in range(16)]).mean(0)
        ne = (1 / (qs**2).sum(-1) / n_eff_p).numpy()
        kp = ((qs * P).sum(-1) / (qs**2).sum(-1)).numpy()
        for i in range(len(rows)):
            prior_rows.append(dict(prior=name, refl_ids=int(z["refl_ids"][i]), i_true=float(z["i_true"][i]),
                                   d=float(z["d"][i]), neff_ratio=float(ne[i]), kappa=float(kp[i])))
    if prior_rows:
        dfp = pl.DataFrame(prior_rows)
        dfp.write_csv(a.out / "profile_prior.csv")
        with pl.Config(tbl_rows=80, tbl_cols=10, float_precision=3):
            for b, col, edges in (("ibin", "i_true", [10, 30, 100, 300, 1000, 3000]), ("dbin", "d", [1.8, 2.0, 2.5, 3.0, 4.0])):
                print(dfp.with_columns(pl.col(col).cut(edges).alias(b)).group_by("prior", b).agg(
                    pl.len(), pl.col("neff_ratio").median(), pl.col("kappa").mean()).sort("prior", b))
    def emit(K, family, q, ce):
        kl = (ce - ent).numpy()
        neff = (1 / (q**2).sum(-1) / n_eff_p).numpy()
        kappa = ((q * P).sum(-1) / (q**2).sum(-1)).numpy()
        cos2 = ((q * P).sum(-1) ** 2 / ((q**2).sum(-1) * (P**2).sum(-1))).numpy()
        for i in range(len(rows)):
            rows_out.append(dict(K=K, family=family, refl_ids=int(z["refl_ids"][i]), i_true=float(z["i_true"][i]),
                                 d=float(z["d"][i]), kl=float(kl[i]), neff_ratio=float(neff[i]), kappa=float(kappa[i]),
                                 cos2=float(cos2[i]), edge=float(edge[i])))
        uncut = edge <= 0.01
        print(f"K={K} {family}: median KL {np.median(kl):.4f}, median neff ratio {np.median(neff):.3f}, "
              f"mean kappa {np.mean(kappa):.4f}, median cos2 {np.median(cos2):.3f}, median cos2 with edge <= 0.01 "
              f"{np.median(cos2[uncut]) if uncut.any() else float('nan'):.3f} (n {int(uncut.sum())})", flush=True)

    for K in (int(k) for k in a.ks.split(",") if k):
        cfg = copy.deepcopy(cfg0)
        cfg["surrogates"]["qp"]["args"]["n_components"] = K
        cfg["integrator"]["args"].pop("init_from_checkpoint", None)
        torch.manual_seed(0)
        qp = construct_integrator(cfg).surrogates["qp"].double().eval()
        for prm in qp.parameters():
            prm.requires_grad_(False)
        with torch.no_grad():
            _, _, eta_grid = qp.eta_prior(md, mask)
            eta_grid = qp.theta0.new_zeros(eta_grid.shape)
            eta_grid[:, :-1] = qp.theta0  # the class's initial grid, f(m) = 0
        starts = [eta_grid]
        if K == 3 and a.ckpt is not None:
            sd = torch.load(a.ckpt, map_location="cpu", weights_only=False)["state_dict"]
            q3 = copy.deepcopy(qp)
            q3.load_state_dict({k[len("surrogates.qp."):]: v for k, v in sd.items() if k.startswith("surrogates.qp.")})
            with torch.no_grad():
                starts.append(q3.double().eta_prior(md, mask)[2])
        best_ce, best_q, best_eta = None, None, None
        for s0 in starts:
            eta_f, q, ce = fit(qp, md, mask, P, s0, a.steps)
            if best_ce is None:
                best_ce, best_q, best_eta = ce, q, eta_f
            else:
                better = ce < best_ce
                best_ce = torch.where(better, ce, best_ce)
                best_q = torch.where(better[:, None], q, best_q)
                best_eta = torch.where(better[:, None], eta_f, best_eta)
        fits = [("symmetric", best_q, best_ce)]
        if a.offsets != "none":
            q_o, ce_o = fit_offsets(qp, md, mask, P, best_eta, a.offsets, a.steps, a.max_offset)
            fits.append((f"offsets_{a.offsets}", q_o, ce_o))
        for family, best_q, best_ce in fits:
            emit(K, family, best_q, best_ce)
    if not rows_out:
        return
    df = pl.DataFrame(rows_out)
    df.write_csv(a.out / "profile_family_fit.csv")
    with pl.Config(tbl_rows=60, tbl_cols=10, float_precision=4):
        b = df.with_columns(ibin=pl.col("i_true").cut([10, 30, 100, 300, 1000, 3000]))
        print(b.group_by("K", "family", "ibin").agg(pl.len(), pl.col("kl").median(), pl.col("neff_ratio").median(),
                                                    pl.col("kappa").mean()).sort("K", "family", "ibin"))
        b = df.with_columns(dbin=pl.col("d").cut([1.8, 2.0, 2.5, 3.0, 4.0]))
        print(b.group_by("K", "family", "dbin").agg(pl.len(), pl.col("kl").median(), pl.col("neff_ratio").median(),
                                                    pl.col("kappa").mean()).sort("K", "family", "dbin"))


if __name__ == "__main__":
    main()
