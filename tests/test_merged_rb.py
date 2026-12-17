"""The merged rb export on shoeboxes simulated from known I_h, s_i, p and b.

Checks the theory in `integrator.cli.utils.merged_rb`: the merge is unbiased at the
weak and the bright end, sigma is calibrated (the spread of z = (I - I_true) / sigma is
1), the relative scale error eta is recovered when the merge is handed a scale with a
known multiplicative error, and the joint (J, b) fit does not inherit an error in the
model's background.
"""

import numpy as np
import pytest
import torch

from integrator.cli.utils.merged_rb import estimate_eta, fit_observations, merge

SIDE = 15
P = SIDE * SIDE


def _simulate(n_hkl=500, n_obs=6, scale_noise=0.0, seed=0):
    g = np.random.default_rng(seed)
    I = g.exponential(150.0, n_hkl)  # Wilson-like: many weak, some bright
    yy, xx = np.meshgrid(np.arange(SIDE), np.arange(SIDE), indexing="ij")
    prof = np.exp(-((yy - 7) ** 2 + (xx - 7) ** 2) / (2 * 1.6**2)).ravel()
    prof /= prof.sum()
    asu = np.repeat(np.arange(n_hkl), n_obs)
    N = len(asu)
    s_true = np.exp(g.normal(0.0, 0.4, N))
    b = g.uniform(5.0, 20.0, N)
    rate = s_true[:, None] * I[asu][:, None] * prof[None, :] + b[:, None]
    counts = g.poisson(rate).astype(np.float32)
    s_model = s_true * np.exp(g.normal(0.0, scale_noise, N)) if scale_noise else s_true
    d = np.repeat(g.uniform(1.6, 6.0, n_hkl), n_obs)
    obs = {
        "counts": torch.as_tensor(counts),
        "mask": torch.ones(N, P),
        "profile": torch.as_tensor(np.tile(prof, (N, 1)), dtype=torch.float32),
        # the model's background, 10% high, as a gate that leaves signal in it would be;
        # it enters only the weights, the fit estimates b itself
        "background": torch.as_tensor(b * 1.1, dtype=torch.float32),
        "scale": torch.as_tensor(s_model, dtype=torch.float32),
        "d": torch.as_tensor(d, dtype=torch.float32),
        "asu_id": torch.as_tensor(asu),
    }
    return obs, I


def _bins(I_true):
    return [(I_true < 30), (I_true >= 30) & (I_true < 150), (I_true >= 150)]


def test_unbiased_and_calibrated_with_a_known_scale():
    obs, I = _simulate()
    # start from a biased model intensity, as the gate-mass E[I_h] is
    res = merge(obs, len(I), x_init=0.3 * I, n_iter=4, n_shells=4)
    z = (res.I - I) / res.sigI
    assert 0.9 < z.std() < 1.1
    for b in _bins(I):
        # bias within a fifth of a sigma in every brightness bin
        assert abs(np.mean(res.I[b] - I[b])) < 0.2 * np.mean(res.sigI[b])
    assert np.all(res.eta < 0.05)


def test_the_scale_error_is_recovered_and_charged():
    obs, I = _simulate(scale_noise=0.2, seed=1)
    res = merge(obs, len(I), x_init=I.copy(), n_iter=4, n_shells=4)
    bright = res.shell_edges is not None
    assert bright
    assert np.all(np.abs(res.eta - 0.2) < 0.06), res.eta
    z = (res.I - I) / res.sigI
    assert 0.85 < z.std() < 1.2
    # without the scale term the bright reflections' sigma is far too small
    off = merge(obs, len(I), x_init=I.copy(), n_iter=4, n_shells=4, estimate_scale_error=False)
    zb = ((off.I - I) / off.sigI)[I > 300]
    assert zb.std() > 2.0


def test_the_joint_fit_does_not_inherit_the_model_background():
    obs, I = _simulate(n_hkl=300, seed=3)
    x = torch.as_tensor(I[obs["asu_id"].numpy()], dtype=torch.float32)
    lo = fit_observations(obs["counts"], obs["mask"], obs["profile"], obs["background"], obs["scale"], x)
    hi = fit_observations(obs["counts"], obs["mask"], obs["profile"], obs["background"] * 1.5,
                          obs["scale"], x)
    # a 50% wrong background changes only the weights, so J moves by a small fraction of sigma
    shift = (lo["J"] - hi["J"]).abs() / lo["V"].sqrt()
    assert float(shift.median()) < 0.1


def test_eta_is_zero_when_the_statistics_explain_the_scatter():
    g = np.random.default_rng(4)
    x = np.repeat(g.exponential(100, 400), 5)
    v = np.full_like(x, 25.0)
    y = x + g.normal(0, 5.0, len(x))
    grp = np.repeat(np.arange(400), 5)
    eta = estimate_eta(y, v, grp, 400, np.zeros(len(x), dtype=int), 1)
    assert eta[0] < 0.02


@pytest.mark.parametrize("n_iter", [0])
def test_at_least_one_pass(n_iter):
    obs, I = _simulate(n_hkl=20)
    with pytest.raises(ValueError):
        merge(obs, len(I), x_init=I, n_iter=n_iter)


def test_return_obs_is_the_last_pass_and_leaves_the_merge_unchanged():
    obs, I = _simulate(n_hkl=200)
    obs["image_num"] = torch.arange(len(obs["asu_id"]), dtype=torch.float32)
    plain = merge(obs, len(I), x_init=I.copy(), n_iter=2, n_shells=4)
    res = merge(obs, len(I), x_init=I.copy(), n_iter=2, n_shells=4, return_obs=True)
    assert plain.obs_table is None
    np.testing.assert_array_equal(res.I, plain.I)
    t = res.obs_table
    np.testing.assert_array_equal(t["image_num"], obs["image_num"].numpy())
    np.testing.assert_allclose(t["J"], t["y"] * t["scale"])
    # the merge is the GLS mean of the table's y at the table's v
    g = t["asu_id"]
    x = np.bincount(g, t["y"] / t["v"], minlength=len(I)) / np.bincount(g, 1 / t["v"], minlength=len(I))
    np.testing.assert_allclose(x, res.I, rtol=1e-10)


def _contaminate(obs, I, frac=0.05, photons=4000.0, seed=5):
    """A neighbour's spot on the valid pixels of a random `frac` of the observations."""
    g = np.random.default_rng(seed)
    n = len(obs["asu_id"])
    hit = g.random(n) < frac
    prof = obs["profile"][0].numpy()
    extra = g.poisson(photons * prof[None, :] * np.ones((hit.sum(), 1))).astype(np.float32)
    counts = obs["counts"].clone()
    counts[torch.as_tensor(hit)] += torch.as_tensor(extra)
    return {**obs, "counts": counts}, hit


def test_student_t_downweights_contaminated_observations():
    obs, I = _simulate(n_hkl=400, seed=6)
    dirty, hit = _contaminate(obs, I)
    gauss = merge(dirty, len(I), x_init=I.copy(), n_iter=3, n_shells=4)
    robust = merge(dirty, len(I), x_init=I.copy(), n_iter=3, n_shells=4, student_t_dof=4.0, return_obs=True)
    asu = obs["asu_id"].numpy()
    touched = np.bincount(asu, hit, minlength=len(I)) > 0
    # the contaminated observations lose most of their weight, the clean ones keep it
    u = robust.obs_table["u"]
    assert np.median(u[hit]) < 0.2
    assert np.median(u[~hit]) > 0.9
    # and the reflections they belong to are no longer pulled up
    err_g = np.median(np.abs(gauss.I[touched] - I[touched]))
    err_t = np.median(np.abs(robust.I[touched] - I[touched]))
    assert err_t < 0.3 * err_g, (err_t, err_g)
    # the down-weighted outliers do not inflate eta as they do for the Gaussian merge
    assert np.all(robust.eta < gauss.eta + 1e-12)


def test_student_t_is_calibrated_on_clean_data_and_tends_to_the_gls_merge():
    obs, I = _simulate(seed=7)
    t64 = merge(obs, len(I), x_init=I.copy(), n_iter=3, n_shells=4, student_t_dof=64.0)
    z = (t64.I - I) / t64.sigI
    assert 0.9 < z.std() < 1.1
    gauss = merge(obs, len(I), x_init=I.copy(), n_iter=3, n_shells=4)
    big = merge(obs, len(I), x_init=I.copy(), n_iter=3, n_shells=4, student_t_dof=1e8)
    np.testing.assert_allclose(big.I, gauss.I, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(big.sigI, gauss.sigI, rtol=1e-5)


def test_student_t_leaves_a_single_observation_at_full_weight():
    from integrator.cli.utils.merged_rb import student_t_weights

    y = np.array([10.0, 11.0, 50.0, 7.0])
    v = np.ones(4)
    g = np.array([0, 0, 0, 1])
    u, x, _ = student_t_weights(y, v, g, 2, dof=4.0)
    assert u[3] == 1.0 and x[1] == 7.0
    assert u[2] < 0.1 < u[0]


def test_student_t_dof_must_be_positive():
    obs, I = _simulate(n_hkl=20)
    with pytest.raises(ValueError):
        merge(obs, len(I), x_init=I, student_t_dof=0.0)


def test_min_scale_frac_leaves_out_shadowed_observations_and_is_off_by_default():
    obs, I = _simulate(n_hkl=300, seed=8)
    # a shadowed strip: the scale model sets s near 0 on 3% of the observations, whose
    # counts are background only
    g = np.random.default_rng(9)
    shadow = g.random(len(obs["asu_id"])) < 0.03
    sh = torch.as_tensor(shadow)
    scale = obs["scale"].clone()
    scale[sh] = 1e-4
    counts = obs["counts"].clone()
    counts[sh] = torch.poisson(obs["background"][sh, None].expand(-1, P) / 1.1)
    shaded = {**obs, "scale": scale, "counts": counts}
    plain = merge(shaded, len(I), x_init=I.copy(), n_iter=2, n_shells=4)
    off = merge(shaded, len(I), x_init=I.copy(), n_iter=2, n_shells=4, min_scale_frac=None)
    np.testing.assert_array_equal(plain.I, off.I)
    cut = merge(shaded, len(I), x_init=I.copy(), n_iter=2, n_shells=4, min_scale_frac=0.01, return_obs=True)
    assert len(cut.obs_table["y"]) == int((~shadow).sum())
    assert cut.n_obs.sum() == int((~shadow).sum())
    # the same merge as on the observations that were never shadowed
    clean = {k: v[~sh] for k, v in obs.items()}
    ref = merge(clean, len(I), x_init=I.copy(), n_iter=2, n_shells=4)
    np.testing.assert_allclose(cut.I, ref.I, rtol=1e-10)
    # and the shadowed observations had moved the full merge
    assert np.abs(plain.I - ref.I).max() > np.abs(cut.I - ref.I).max()
    with pytest.raises(ValueError):
        merge(obs, len(I), x_init=I, min_scale_frac=0.0)


def test_lorentz_d2_divides_the_d2_the_scale_left_in_i_h_and_is_off_by_default():
    obs, I = _simulate(n_hkl=300, seed=11)
    d2 = obs["d"].double().pow(2)
    f = (d2 / d2.mean()).float()
    # a model scale missing the d^2 of the Lorentz factor: the counts were made with s_true
    missing = {**obs, "scale": obs["scale"] / f}
    plain = merge(missing, len(I), x_init=I.copy(), n_iter=2, n_shells=4)
    off = merge(missing, len(I), x_init=I.copy(), n_iter=2, n_shells=4, lorentz_d2=False)
    np.testing.assert_array_equal(plain.I, off.I)
    d_h = obs["d"].numpy()[:: len(obs["d"]) // len(I)]
    f_h = d_h**2 / float(d2.mean())
    # without it the merged I carries the factor ...
    np.testing.assert_allclose(np.median(plain.I / (I * f_h)), 1.0, atol=0.05)
    # ... and with it the merge is the merge on the full scale
    fixed = merge(missing, len(I), x_init=I * f_h, n_iter=2, n_shells=4, lorentz_d2=True, return_obs=True)
    ref = merge(obs, len(I), x_init=I.copy(), n_iter=2, n_shells=4)
    np.testing.assert_allclose(fixed.I, ref.I, rtol=1e-4)
    assert fixed.lorentz_d2
    np.testing.assert_allclose(fixed.obs_table["scale"], obs["scale"].numpy(), rtol=1e-5)
