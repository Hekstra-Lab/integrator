"""`svae_pixel_scale_feedback`, built through `construct_integrator`, and its group-scale update.

Pins: it builds and refuses n_scale_groups = 0; the per-group scale multiplies the
parent's scale; the update recovers known group scales from the atoms' reference when
no observation has a mate, does nothing then without the atoms (weight 0), and recovers
them from mates alone when reflections are seen several times; free reflections never
enter the atoms' reference.
"""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_svae_pixel_collapsed_refinement import _cfg as _collapsed_cfg  # noqa: E402
from test_svae_pixel_refinement import _batch_with_hkl  # noqa: E402

from integrator.model.scaling.svae_pixel_scale_feedback import group_scale_step, shrink_log_scale  # noqa: E402
from integrator.utils.factory_utils import construct_integrator  # noqa: E402


def _cfg(tmp_path, **extra):
    c = _collapsed_cfg(tmp_path)
    c["integrator"]["name"] = "svae_pixel_scale_feedback"
    c["integrator"]["args"].update({"n_scale_groups": 4, **extra})
    return c


def test_builds_and_refuses_no_groups(tmp_path):
    from integrator.model.scaling.svae_pixel_scale_feedback import SVAEPixelScaleFeedbackIntegrator

    assert isinstance(construct_integrator(_cfg(tmp_path)), SVAEPixelScaleFeedbackIntegrator)
    with pytest.raises(ValueError):
        construct_integrator(_cfg(tmp_path, n_scale_groups=0))


def test_group_scale_multiplies_the_parent_scale_and_a_step_runs(tmp_path):
    m = construct_integrator(_cfg(tmp_path))
    counts, shoebox, mask, metadata = _batch_with_hkl(m.model_atoms, m.row_free)
    b = counts.shape[0]
    metadata["scale_group"] = torch.arange(b) % 4
    dev = torch.device("cpu")
    base = super(type(m), m)._get_scale(metadata, dev)
    with torch.no_grad():
        m.group_log_scale.copy_(torch.tensor([0.0, 0.5, -0.5, 0.2]))
    got = m._get_scale(metadata, dev)
    assert torch.allclose(got, base * torch.exp(m.group_log_scale[metadata["scale_group"]]))
    m.train()
    out = m._step((counts, shoebox, mask, metadata), "train")
    loss = out["loss"] if isinstance(out, dict) else out
    assert torch.isfinite(loss)
    # the group scales are buffers, outside Adam
    in_opt = {id(p) for g in m._build_optimizer().param_groups for p in g["params"]}
    assert id(m.group_log_scale) not in in_opt
    del metadata["scale_group"]
    with pytest.raises(KeyError):
        m._get_scale(metadata, dev)


def _synthetic(mult, n_groups=50, per_group=30, seed=0):
    """y_i = k_g I_h (1 + 0.02 z): each group's observations, reflections seen `mult` times."""
    rng = np.random.default_rng(seed)
    log_k = rng.normal(0, 0.4, n_groups)
    n = n_groups * per_group
    group = np.repeat(np.arange(n_groups), per_group)
    n_hkl = n // mult
    asu = rng.permutation(np.arange(n) % n_hkl)
    I = rng.gamma(1.0, 100.0, n_hkl) + 5.0
    y = np.exp(log_k[group]) * I[asu] * (1 + 0.02 * rng.standard_normal(n))
    v = (0.02 * y) ** 2 + 1.0
    return y, v, asu, group, log_k, I


def test_atoms_recover_group_scales_without_mates():
    y, v, asu, group, log_k, I = _synthetic(mult=1)
    n_hkl = int(asu.max()) + 1
    ref = {"T": I.copy(), "var": (0.01 * I) ** 2, "work": np.ones(n_hkl, dtype=bool)}
    st = group_scale_step(y, v, asu, group, 50, np.arange(n_hkl), ref, weight=1.0, min_obs=3)
    err = st["log_a"] - log_k
    assert st["frac_obs_with_mates"] == 0.0
    assert np.std(err - err.mean()) < 0.02
    # without the atoms nothing can be estimated
    st0 = group_scale_step(y, v, asu, group, 50, np.arange(n_hkl), ref, weight=0.0, min_obs=3)
    assert st0["groups_updated"] == 0 and np.all(st0["log_a"] == 0)
    # free reflections are not used
    ref_free = dict(ref, work=np.zeros(n_hkl, dtype=bool))
    st_f = group_scale_step(y, v, asu, group, 50, np.arange(n_hkl), ref_free, weight=1.0, min_obs=3)
    assert st_f["groups_updated"] == 0


def test_mates_alone_move_group_scales_toward_the_truth():
    y, v, asu, group, log_k, _ = _synthetic(mult=4)
    log_s = np.zeros(50)
    for _ in range(30):
        yk = y / np.exp(log_s[group])
        st = group_scale_step(yk, v / np.exp(2 * log_s[group]), asu, group, 50, np.arange(asu.max() + 1), None,
                              weight=0.0, min_obs=3)
        log_s = log_s + st["log_a"]
        log_s -= log_s.mean()
    err = log_s - log_k
    assert np.std(err - err.mean()) < 0.05


def test_prior_off_is_the_plain_update_and_on_shrinks_by_precision():
    log_k, log_a = np.array([0.1, -0.2, 0.3]), np.array([0.2, 0.1, 0.0])
    var = np.array([0.01, 1.0, np.inf])
    assert np.array_equal(shrink_log_scale(log_k, log_a, var, 0.0), log_k + log_a)
    got = shrink_log_scale(log_k, log_a, var, 0.5)
    assert np.allclose(got[:2], (log_k + log_a)[:2] * 0.25 / (0.25 + var[:2]))
    assert got[2] == log_k[2]  # a group without an update keeps its scale

