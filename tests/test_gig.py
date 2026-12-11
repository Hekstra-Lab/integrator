"""`integrator.model.distributions.gig` against mpmath, at the orders the merges reach.

E[1/I], Var[I], the log-partition and its order derivative are what training and export use;
`gig_moments`' E[I] goes through a recurrence that cancels at large |p| and is used for nothing here.
"""

import pytest
import torch

mp = pytest.importorskip("mpmath")

from integrator.model.distributions.gig import gig_intensity_elbo, gig_mean_var, gig_moments  # noqa: E402

CASES = [  # (p, a, b): p = alpha - nu N, a = 2 tau, b = 2 nu sum E[J]
    (1.0 - 50 * 3, 2e-3, 2 * 50 * 3 * 400.0),
    (1.0 - 200 * 12, 1e-4, 2 * 200 * 12 * 5000.0),
    (1.0 - 5 * 2, 0.02, 2 * 5 * 2 * 3.0),
    (1.0 - 50 * 40, 2e-3, 2 * 50 * 40 * 0.5),
    (0.5 - 50 * 1, 1e-3, 2 * 50 * 30.0),
    (1.0, 0.02, 1e-3),
]


def _reference(p, a, b):
    mp.mp.dps = 40
    p, a, b = mp.mpf(p), mp.mpf(a), mp.mpf(b)
    w = mp.sqrt(a * b)
    k = mp.besselk(p, w)
    m1 = mp.besselk(p + 1, w) / k * mp.sqrt(b / a)
    minv = mp.besselk(p - 1, w) / k * mp.sqrt(a / b)
    m2 = mp.besselk(p + 2, w) / k * (b / a)
    logz = mp.log(2 * k) - (p / 2) * mp.log(a / b)
    return float(minv), float(m1), float(m2 - m1 ** 2), float(logz)


@pytest.mark.parametrize("p,a,b", CASES)
def test_inverse_moment_variance_and_log_partition_match_mpmath(p, a, b):
    t = [torch.tensor(x, dtype=torch.float64) for x in (p, a, b)]
    minv_ref, mean_ref, var_ref, logz_ref = _reference(p, a, b)
    _, minv = gig_moments(*t)
    mean, var = gig_mean_var(*t)
    assert float(minv) == pytest.approx(minv_ref, rel=1e-6)
    assert float(mean) == pytest.approx(mean_ref, rel=1e-6)
    assert float(var) == pytest.approx(var_ref, rel=1e-5)
    # past scipy's kve overflow gig.py takes log K from the uniform asymptotic expansion, ~1e-7 relative
    assert float(gig_intensity_elbo(*t)) == pytest.approx(logz_ref, rel=1e-6, abs=1e-7)


@pytest.mark.parametrize("p,a,b", CASES[:4])
def test_log_partition_gradients_in_order_and_b_match_mpmath(p, a, b):
    pt = torch.tensor(p, dtype=torch.float64, requires_grad=True)
    at = torch.tensor(a, dtype=torch.float64)
    bt = torch.tensor(b, dtype=torch.float64, requires_grad=True)
    gig_intensity_elbo(pt, at, bt).backward()
    mp.mp.dps = 40

    def logz(pp, bb):
        return mp.log(2 * mp.besselk(pp, mp.sqrt(a * bb))) - (pp / 2) * mp.log(a / bb)

    dp = float(mp.diff(lambda x: logz(x, mp.mpf(b)), mp.mpf(p)))
    db = float(mp.diff(lambda x: logz(mp.mpf(p), x), mp.mpf(b)))
    assert float(pt.grad) == pytest.approx(dp, rel=1e-5)
    # d/db log Z = -E[1/I] / 2
    assert float(bt.grad) == pytest.approx(db, rel=1e-5)
