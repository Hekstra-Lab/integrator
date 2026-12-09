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

usage: uv run python scripts/exact_posterior_check.py NPZ [NPZ ...] [--out CSV] [--grid 240]
Writes one row per (arm, reflection) to --out and prints a summary per arm,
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


def check_arm(z, arm, G):
    d = {k: z[f"{arm}_batch_{k}"] for k in KEYS}
    rows = []
    for j in range(d["counts"].shape[0]):
        c = torch.as_tensor(d["counts"][j], dtype=torch.float64).clamp_min(0)
        m = torch.as_tensor(d["mask"][j] > 0)
        p = torch.as_tensor(d["profile"][j], dtype=torch.float64)
        a_i, b_i = float(d["pi_conc"][j]), float(d["pi_rate"][j])
        a_b, b_b = float(d["pb_conc"][j]), float(d["pb_rate"][j])
        mi, si, mb = moments(c, p, m, a_i, b_i, a_b, b_b, G)
        qa, qr = float(d["qi_conc"][j]), float(d["qi_rate"][j])
        qm, qs = qa / qr, np.sqrt(qa) / qr
        rows.append({"arm": arm, "row": j, "exact_mean": mi, "exact_sd": si,
                     "exact_bg": mb, "q_mean": qm, "q_sd": qs,
                     "z": (qm - mi) / si if si > 0 else np.nan,
                     "sd_ratio": qs / si if si > 0 else np.nan})
    return rows


def summarise(rows):
    r = {k: np.array([x[k] for x in rows]) for k in rows[0] if k != "arm"}
    snr = r["exact_mean"] / r["exact_sd"]
    cuts = np.quantile(snr, [1 / 3, 2 / 3])
    groups = [("all", np.ones_like(snr, bool)), ("weak", snr <= cuts[0]),
              ("mid", (snr > cuts[0]) & (snr <= cuts[1])), ("strong", snr > cuts[1])]
    out = []
    for name, s in groups:
        rel = (r["q_mean"][s] - r["exact_mean"][s]) / np.maximum(r["exact_mean"][s], 1e-9)
        out.append(f"  {name:6s} n={s.sum():4d}  I/sd(exact) med {np.median(snr[s]):7.1f}"
                   f"  z med {np.median(r['z'][s]):+6.2f} (|z| med {np.median(np.abs(r['z'][s])):.2f})"
                   f"  rel. mean err med {np.median(rel):+.3f}"
                   f"  sd ratio q/exact med {np.median(r['sd_ratio'][s]):.2f}")
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("npz", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--grid", type=int, default=240)
    a = ap.parse_args()
    allrows = []
    for f in a.npz:
        z = np.load(f, allow_pickle=True)
        arms = sorted({k[: -len("_batch_qi_conc")] for k in z.files if k.endswith("_batch_qi_conc")})
        for arm in arms:
            if not all(f"{arm}_batch_{k}" in z.files for k in KEYS):
                print(f"{arm}: missing keys, skipped")
                continue
            rows = check_arm(z, arm, a.grid)
            for x in rows:
                x["file"] = f.name
            print(f"== {f.name} {arm}\n{summarise(rows)}")
            allrows += rows
    if a.out and allrows:
        with open(a.out, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(allrows[0]))
            w.writeheader()
            w.writerows(allrows)


if __name__ == "__main__":
    main()
