"""q(I) of trained runs against the exact posterior of (I, B) given the run's profile, by 2-D quadrature.

For one shoebox with counts c, mask m and the run's mean profile p, the model is

    c_i ~ Poisson(I p_i + B),  I ~ Gamma(a_I, b_I),  B ~ Gamma(a_B, b_B)

with the priors the run's loss holds. Given p the posterior of (I, B) is
two-dimensional, so it is computed on a grid without any approximation beyond
the grid, and its marginal mean and standard deviation of I are compared with
the run's q(I). What this measures is the error of the run's inference given
its own profile and priors; it says nothing about whether the profile is right.

Input is an npz written by `figures/dump_profile_maps.py` with `QI=1`, which
holds per arm `<arm>_batch_{counts,mask,profile,qi_conc,qi_rate,pi_conc,
pi_rate,pb_conc,pb_rate}`.

Besides the run's own q(I) (`q_model`), the same boxes are scored with
approximations computed here from the run's profile and priors, so that a
change of inference can be judged before anything is trained:

- `cavi_<init>_K<k>` -- mean-field q(I) q(B), both Gamma, after k sweeps of
  the Poisson-split update (responsibility from exp E log I, exp E log B);
  `<init>` is the starting (I, B): `median` (box-median B and profile
  least squares for I, the `gate: responsibility` start) or `lsq` (joint
  least squares for both). K1 from `median` is the base svae update with a
  posterior for B added.
- `cavi_schur` -- the converged mean-field mean with the variance
  `[(-H)^-1]_II` of the joint log posterior in (I, B) at that point: the
  background is integrated out by the Schur complement instead of being held
  independent, which is what mean-field cannot do (the linear-response
  correction of Giordano, Broderick & Jordan 2015, in its Hessian form).
- `collapsed` -- q(I) on a 1-D grid of 128 points in sqrt(I), with B
  marginalised at each grid point by a Laplace approximation in log B: the
  cost is 128 x pixels per box and it is differentiable, so it could sit in a
  forward pass where the 2-D quadrature could not.
- `laplace` -- Gaussian in (log I, log B) with full covariance at the mode.
- `rb_cond`, `rb` -- the run's Rao-Blackwellized export, with the conditional
  variance alone and with the profile term, where the npz carries it. It
  applies no prior, so it is scored against the exact posterior under a flat
  prior on I >= 0 (`exact_flat`), not against `exact`.

usage: uv run python scripts/exact_posterior_check.py NPZ [NPZ ...] [--out CSV] [--grid 240]
           [--sweeps 1,2,5,20,200] [--no-quadrature]
Writes one row per (arm, reflection, method) to --out and prints, per arm and
method, the median z = (mean - exact mean)/exact sd and the median sd ratio,
overall and by tercile of the exact posterior's I / sd(I).
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

KEYS = ("counts", "mask", "profile", "qi_conc", "qi_rate",
        "pi_conc", "pi_rate", "pb_conc", "pb_rate")
RB_KEYS = ("i_rb", "var_rb", "var_rb_cond")


def log_post(I, B, c, p, m, a_i, b_i, a_b, b_b):
    """Unnormalised log posterior on a (G_I, G_B) grid for one box."""
    nz = (c > 0) & m
    cz, pz = c[nz], p[nz]
    sp = (p * m).sum()
    n = m.sum()
    lam = I[:, None, None] * pz[None, None, :] + B[None, :, None]
    ll = (cz * torch.log(lam.clamp_min(1e-300))).sum(-1)
    ll = ll - I[:, None] * sp - B[None, :] * n
    lp = (a_i - 1) * torch.log(I.clamp_min(1e-300))[:, None] - b_i * I[:, None]
    lp = lp + (a_b - 1) * torch.log(B.clamp_min(1e-300))[None, :] - b_b * B[None, :]
    return ll + lp


def _sqrt_grid(hi, G):
    """Midpoints of G cells in u = sqrt(x) on [0, sqrt(hi)], with log dx/du = log 2u.

    In u the Jacobian 2u cancels the x^(a-1) singularity of a Gamma prior with
    a < 1 (the centric a = 1/2) and puts points where the mass near zero is.
    """
    h = hi ** 0.5 / G
    u = (torch.arange(G, dtype=torch.float64) + 0.5) * h
    return u * u, torch.log(2 * u)


def moments(c, p, m, a_i, b_i, a_b, b_b, G):
    """Exact posterior mean and sd of I and mean of B, on a grid refined around the mass."""
    tot = float((c * m).sum())
    n = float(m.sum())
    i_hi, b_hi = 1.5 * tot + 50.0, 3.0 * tot / max(n, 1.0) + 5.0
    mi = si = mb = float("nan")
    for _ in range(4):
        I, ji = _sqrt_grid(i_hi, G)
        B, jb = _sqrt_grid(b_hi, G)
        lp = log_post(I, B, c, p, m, a_i, b_i, a_b, b_b) + ji[:, None] + jb[None, :]
        w = torch.exp(lp - lp.max())
        w = w / w.sum()
        wi, wb = w.sum(1), w.sum(0)
        mi = float((wi * I).sum())
        si = float(((wi * (I - mi) ** 2).sum()).sqrt())
        mb = float((wb * B).sum())
        sb = float(((wb * (B - mb) ** 2).sum()).sqrt())
        i_edge, b_edge = wi[-3:].sum() > 1e-9, wb[-3:].sum() > 1e-9
        new_i, new_b = max(mi + 12 * si, 1e-3), max(mb + 12 * sb, 1e-3)
        if not (i_edge or b_edge) and new_i > 0.5 * i_hi and new_b > 0.5 * b_hi:
            break
        i_hi = 2 * i_hi if i_edge else new_i
        b_hi = 2 * b_hi if b_edge else new_b
    return mi, si, mb


def _starts(c, p, m):
    """(I0, B0) per box for the two starting points, shapes (N,)."""
    n = m.sum(-1).clamp_min(1.0)
    cm = c * m
    big = torch.finfo(c.dtype).max
    b_med = torch.where(m, c, torch.full_like(c, big)).sort(-1).values
    k = ((n - 1) / 2).long().unsqueeze(-1)
    b_med = b_med.gather(-1, k).squeeze(-1).clamp_min(0.05)
    s2 = (p * p * m).sum(-1).clamp_min(1e-12)
    i_med = ((p * (cm - b_med[:, None] * m)).sum(-1) / s2).clamp_min(1e-3)
    sp, spc, sc = (p * m).sum(-1), (p * cm).sum(-1), cm.sum(-1)
    det = (s2 * n - sp * sp).clamp_min(1e-12)
    i_ls = ((n * spc - sp * sc) / det).clamp_min(1e-3)
    b_ls = ((s2 * sc - sp * spc) / det).clamp_min(0.05)
    return {"median": (i_med, b_med), "lsq": (i_ls, b_ls)}


def cavi(c, p, m, a_i, b_i, a_b, b_b, i0, b0, sweeps):
    """Mean-field Gamma q(I), q(B) after each count in `sweeps`; returns {k: (mean, sd)} over boxes."""
    mf = m.to(c.dtype)
    cm = c * mf
    beta_i = b_i + (p * mf).sum(-1)
    beta_b = b_b + mf.sum(-1)
    logp = torch.log(p.clamp_min(1e-300))
    r = (i0[:, None] * p) / (i0[:, None] * p + b0[:, None])
    out = {}
    for k in range(1, max(sweeps) + 1):
        alpha_i = a_i + (r * cm).sum(-1)
        alpha_b = a_b + ((1 - r) * cm).sum(-1)
        if k in sweeps:
            out[k] = (alpha_i / beta_i, alpha_i.sqrt() / beta_i)
        eli = torch.digamma(alpha_i) - torch.log(beta_i)
        elb = torch.digamma(alpha_b) - torch.log(beta_b)
        r = torch.sigmoid(eli[:, None] + logp - elb[:, None]) * mf
    return out


def schur_sd(c, p, m, a_i, b_i, a_b, b_b, I, B):
    """sqrt([(-H)^-1]_II) of the log posterior in (I, B) at the point (I, B)."""
    mf = m.to(c.dtype)
    cm = c * mf
    I, B = I.clamp_min(1e-6), B.clamp_min(1e-6)
    lam = (I[:, None] * p + B[:, None]).clamp_min(1e-300)
    w2 = cm / lam.pow(2)
    A = (w2 * p * p).sum(-1) + (a_i - 1) / I.pow(2)
    D = w2.sum(-1) + (a_b - 1) / B.pow(2)
    C = (w2 * p).sum(-1)
    # Schur complement, floored at the likelihood-only information so a
    # shape below 1 cannot make the curvature vanish near I = 0
    schur = (A - C * C / D.clamp_min(1e-12))
    floor = (w2 * p * p).sum(-1) - C * C / w2.sum(-1).clamp_min(1e-12)
    return 1.0 / schur.clamp_min(floor.clamp_min(1e-12)).sqrt()


def collapsed(c, p, m, a_i, b_i, a_b, b_b, i_hi, G=128, newton=12, chunk=32):
    """Mean and sd of I under p(I | c) = int p(I, B | c) dB, B by Laplace in v = log B per grid point."""
    mf = m.to(c.dtype)
    cm = c * mf
    n = mf.sum(-1)
    sp = (p * mf).sum(-1)
    means, sds = [], []
    t = (torch.arange(G, dtype=c.dtype) + 0.5) / G
    for s0 in range(0, c.shape[0], chunk):
        sl = slice(s0, s0 + chunk)
        u = t[None, :] * i_hi[sl, None].sqrt()            # (n, G)
        I = u * u
        cc, pp = cm[sl, None, :], p[sl, None, :]
        ab, bb = a_b[sl, None], b_b[sl, None]
        # start B at the mean count left after I p, floored
        v = torch.log(((cc.sum(-1) - I * sp[sl, None]) / n[sl, None]).clamp_min(0.05))
        for _ in range(newton):
            B = v.exp()
            lam = (I[..., None] * pp + B[..., None]).clamp_min(1e-300)
            g = B * (cc / lam).sum(-1) - B * n[sl, None] + ab - bb * B
            h = g - ab + bb * B - B * B * (cc / lam.pow(2)).sum(-1) - bb * B
            v = v - (g / h.clamp_max(-1e-9)).clamp(-2, 2)
        B = v.exp()
        lam = (I[..., None] * pp + B[..., None]).clamp_min(1e-300)
        L = (cc * torch.log(lam)).sum(-1) - I * sp[sl, None] - B * n[sl, None]
        L = L + ab * v - bb * B
        h = B * (cc / lam).sum(-1) - B * n[sl, None] - bb * B - B * B * (cc / lam.pow(2)).sum(-1)
        L = L + 0.5 * torch.log(2 * torch.pi / (-h).clamp_min(1e-12))
        L = L + (a_i[sl, None] - 1) * torch.log(I) - b_i[sl, None] * I + torch.log(2 * u)
        w = torch.exp(L - L.max(-1, keepdim=True).values)
        w = w / w.sum(-1, keepdim=True)
        mu = (w * I).sum(-1)
        means.append(mu)
        sds.append((w * (I - mu[:, None]) ** 2).sum(-1).sqrt())
    return torch.cat(means), torch.cat(sds)


def laplace(c, p, m, a_i, b_i, a_b, b_b, i0, b0, steps=60):
    """Gaussian in (u, v) = (log I, log B) at the mode, full covariance; returns (mean, sd) of I."""
    mf = m.to(c.dtype)
    cm = c * mf
    sp, n = (p * mf).sum(-1), mf.sum(-1)
    u, v = torch.log(i0), torch.log(b0)
    for _ in range(steps):
        I, B = u.exp(), v.exp()
        lam = (I[:, None] * p + B[:, None]).clamp_min(1e-300)
        w = cm / lam
        # gradient of log density in (u, v): Jacobian adds +1 to each shape
        gu = I * (w * p).sum(-1) - I * sp + a_i - b_i * I
        gv = B * w.sum(-1) - B * n + a_b - b_b * B
        w2 = cm / lam.pow(2)
        huu = gu - a_i + b_i * I - I * I * (w2 * p * p).sum(-1) - b_i * I
        hvv = gv - a_b + b_b * B - B * B * w2.sum(-1) - b_b * B
        huv = -I * B * (w2 * p).sum(-1)
        # Newton on the negative Hessian, damped
        A, C, D = -huu, -huv, -hvv
        det = (A * D - C * C).clamp_min(1e-12)
        du = (D * gu - C * gv) / det
        dv = (A * gv - C * gu) / det
        u = u + du.clamp(-2, 2)
        v = v + dv.clamp(-2, 2)
    I, B = u.exp(), v.exp()
    lam = (I[:, None] * p + B[:, None]).clamp_min(1e-300)
    w2 = cm / lam.pow(2)
    w = cm / lam
    huu = I * (w * p).sum(-1) - I * sp - b_i * I - I * I * (w2 * p * p).sum(-1)
    hvv = B * w.sum(-1) - B * n - b_b * B - B * B * w2.sum(-1)
    huv = -I * B * (w2 * p).sum(-1)
    A, C, D = -huu, -huv, -hvv
    var_u = (D / (A * D - C * C).clamp_min(1e-12)).clamp_min(0.0)
    mean = torch.exp(u + var_u / 2)
    sd = torch.sqrt((torch.exp(var_u) - 1) * torch.exp(2 * u + var_u))
    return mean, sd


def check_arm(z, arm, G, sweeps, quadrature=True, cached=None):
    d = {k: z[f"{arm}_batch_{k}"] for k in KEYS}
    has_rb = all(f"{arm}_batch_{k}" in z.files for k in RB_KEYS)
    rid = z[f"{arm}_batch_refl_id"] if f"{arm}_batch_refl_id" in z.files else np.arange(len(d["counts"]))
    c = torch.as_tensor(d["counts"], dtype=torch.float64).clamp_min(0)
    m = torch.as_tensor(d["mask"] > 0)
    p = torch.as_tensor(d["profile"], dtype=torch.float64)
    pr = {k: torch.as_tensor(d[k], dtype=torch.float64) for k in ("pi_conc", "pi_rate", "pb_conc", "pb_rate")}
    N = c.shape[0]

    exact, flat = np.full((N, 2), np.nan), np.full((N, 2), np.nan)
    for j in range(N):
        key = (arm, int(rid[j]))
        if cached is not None and key in cached:
            exact[j], flat[j] = cached[key]
            continue
        if not quadrature:
            continue
        a = (float(pr["pi_conc"][j]), float(pr["pi_rate"][j]),
             float(pr["pb_conc"][j]), float(pr["pb_rate"][j]))
        mi, si, _ = moments(c[j], p[j], m[j], *a, G)
        exact[j] = (mi, si)
        if has_rb:
            mi, si, _ = moments(c[j], p[j], m[j], 1.0, 0.0, a[2], a[3], G)
            flat[j] = (mi, si)

    est = {}
    qa, qr = d["qi_conc"].astype(float), d["qi_rate"].astype(float)
    est["q_model"] = (qa / qr, np.sqrt(qa) / qr, "exact")
    args = (c, p, m, pr["pi_conc"], pr["pi_rate"], pr["pb_conc"], pr["pb_rate"])
    for name, (i0, b0) in _starts(c, p, m).items():
        for k, (mu, sd) in cavi(*args, i0, b0, sweeps).items():
            est[f"cavi_{name}_K{k}"] = (mu.numpy(), sd.numpy(), "exact")
    i0, b0 = _starts(c, p, m)["lsq"]
    kmax = max(sweeps)
    conv = cavi(*args, i0, b0, [kmax])[kmax][0]
    # the background mean at that point: profile least squares given I
    mf = m.to(c.dtype)
    b_conv = (((c - conv[:, None] * p) * mf).sum(-1) / mf.sum(-1).clamp_min(1.0)).clamp_min(0.05)
    sd_s = schur_sd(*args, conv, b_conv)
    est["cavi_schur"] = (conv.numpy(), sd_s.numpy(), "exact")
    i_hi = (conv + 12 * sd_s).clamp_min(1.0) * 1.5 + 5.0
    mu, sd = collapsed(*args, i_hi)
    est["collapsed"] = (mu.numpy(), sd.numpy(), "exact")
    i0, b0 = _starts(c, p, m)["lsq"]
    mu, sd = laplace(*args, i0, b0)
    est["laplace"] = (mu.numpy(), sd.numpy(), "exact")
    if has_rb:
        i_rb = z[f"{arm}_batch_i_rb"].astype(float)
        est["rb_cond"] = (i_rb, np.sqrt(z[f"{arm}_batch_var_rb_cond"].astype(float)), "exact_flat")
        est["rb"] = (i_rb, np.sqrt(z[f"{arm}_batch_var_rb"].astype(float)), "exact_flat")

    rows = []
    for meth, (mu, sd, ref) in est.items():
        R = exact if ref == "exact" else flat
        for j in range(N):
            em, es = R[j]
            rows.append({"arm": arm, "refl_id": int(rid[j]), "method": meth, "reference": ref,
                         "exact_mean": em, "exact_sd": es,
                         "exact_snr": exact[j, 0] / exact[j, 1] if exact[j, 1] > 0 else np.nan,
                         "mean": float(mu[j]), "sd": float(sd[j]),
                         "z": (mu[j] - em) / es if es > 0 else np.nan,
                         "sd_ratio": sd[j] / es if es > 0 else np.nan})
    return rows, {(arm, int(rid[j])): (exact[j], flat[j]) for j in range(N)}


def summarise(rows):
    import collections
    by = collections.defaultdict(list)
    for x in rows:
        by[x["method"]].append(x)
    snr = np.array([x["exact_snr"] for x in by["q_model"]])
    cuts = np.nanquantile(snr, [1 / 3, 2 / 3])
    lines = [f"  {'method':22s} {'z all':>7s} {'z weak':>7s} {'z mid':>7s} {'z str':>7s}   "
             f"{'sd all':>6s} {'sd weak':>7s} {'sd mid':>6s} {'sd str':>6s}   "
             f"(I/sd terciles at {cuts[0]:.1f}, {cuts[1]:.1f})"]
    for meth, xs in by.items():
        z = np.array([x["z"] for x in xs])
        r = np.array([x["sd_ratio"] for x in xs])
        s = np.array([x["exact_snr"] for x in xs])
        groups = [np.isfinite(s), s <= cuts[0], (s > cuts[0]) & (s <= cuts[1]), s > cuts[1]]
        zs = " ".join(f"{np.nanmedian(z[g]):+7.2f}" for g in groups)
        rs = " ".join(f"{np.nanmedian(r[g]):6.2f} " for g in groups)
        lines.append(f"  {meth:22s} {zs}   {rs}")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("npz", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--grid", type=int, default=240)
    ap.add_argument("--sweeps", default="1,2,5,20,200")
    ap.add_argument("--cache", type=Path, default=None,
                    help="CSV from an earlier --out; exact moments are reused for (arm, refl_id) found there")
    ap.add_argument("--no-quadrature", action="store_true",
                    help="skip boxes not in --cache instead of integrating them")
    a = ap.parse_args()
    sweeps = sorted({int(k) for k in a.sweeps.split(",")})
    cached = {}
    if a.cache and a.cache.exists():
        with open(a.cache) as fh:
            for x in csv.DictReader(fh):
                key = (x["arm"], int(x["refl_id"]))
                e, f = cached.get(key, (np.full(2, np.nan), np.full(2, np.nan)))
                pair = np.array([float(x["exact_mean"]), float(x["exact_sd"])])
                if x["reference"] == "exact":
                    e = pair
                else:
                    f = pair
                cached[key] = (e, f)
    allrows = []
    for f in a.npz:
        z = np.load(f, allow_pickle=True)
        arms = sorted({k[: -len("_batch_qi_conc")] for k in z.files if k.endswith("_batch_qi_conc")})
        for arm in arms:
            if not all(f"{arm}_batch_{k}" in z.files for k in KEYS):
                print(f"{arm}: missing keys, skipped")
                continue
            rows, _ = check_arm(z, arm, a.grid, sweeps, not a.no_quadrature, cached)
            for x in rows:
                x["file"] = f.name
            print(f"== {f.name} {arm}\n{summarise(rows)}", flush=True)
            allrows += rows
    if a.out and allrows:
        with open(a.out, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(allrows[0]))
            w.writeheader()
            w.writerows(allrows)


if __name__ == "__main__":
    main()
