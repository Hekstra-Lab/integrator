"""The 2x2 {svae_bg, hierarchical} x {learned_basis, streak_pose} on real DHFR (SBGrid 1117).

Each 1117 cell is its mos010 sim cell with only this dataset's values changed (data_dir, beam centre,
wavelength endpoints, Wilson init_G/init_B), so the four cells differ from each other exactly as the sim
cells do, and each builds through the factory and trains a step."""

from __future__ import annotations

import copy
import pathlib

import pytest
import torch

from integrator.utils.factory_utils import construct_integrator

import test_gradient_health as gh

REPO = pathlib.Path(__file__).resolve().parents[1]
PAIRS = {  # 1117 cell -> its sim cell
    "dhfr_1117_2x2_svae_bg_learned_basis.yaml": "mos010_default_svae_bg.yaml",
    "dhfr_1117_2x2_svae_bg_streak_pose.yaml": "mos010_2x2_svae_bg_streak_pose.yaml",
    "dhfr_1117_2x2_hierarchical_learned_basis.yaml": "mos010_2x2_hierarchical_learned_basis.yaml",
    "dhfr_1117_2x2_hierarchical_streak_pose.yaml": "mos010_2x2_hierarchical_streak_pose.yaml",
}
# The same cells on the reflection list of the laue-dials serial DHFR tutorial (laue_dials_tutorial_dials329).
TUT = {k.replace("dhfr_1117_2x2_", "dhfr_1117_tut_2x2_"): v for k, v in PAIRS.items()}
SETS = {"main": PAIRS, "tutorial": TUT}
DATASET_KEYS = {
    ("loss", "args"): ("beam_center", "lambda_min", "lambda_max", "init_G", "init_B"),
    ("surrogates", "qp", "args"): ("beam_center", "lambda_min", "lambda_max"),
    ("data_loader", "args"): ("data_dir",),
    ("data_loader", "args", "shoebox_file_names"): ("data_dir",),
}


def _load(path):
    yaml = pytest.importorskip("yaml")
    return yaml.safe_load(path.read_text())


def test_tutorial_cells_differ_from_the_main_cells_only_in_dataset_values():
    for tut in [*TUT, DETNOISE.replace("dhfr_1117_2x2_", "dhfr_1117_tut_2x2_")]:
        old = tut.replace("dhfr_1117_tut_2x2_", "dhfr_1117_2x2_")
        t, o = (_load(REPO / "configs" / "poly" / f) for f in (tut, old))
        assert _strip_dataset_keys(t) == _strip_dataset_keys(o), tut
        assert t["data_loader"]["args"]["data_dir"].endswith("dhfr_1117/shoeboxes_25_tutorial")
        assert t["loss"]["args"]["init_G"] == 1212.1 and t["loss"]["args"]["lambda_min"] == 0.96


def _strip_dataset_keys(cfg):
    cfg = copy.deepcopy(cfg)
    for where, keys in DATASET_KEYS.items():
        node = cfg
        for k in where:
            node = node.get(k, {}) if isinstance(node, dict) else {}
        for k in keys:
            node.pop(k, None)
    return cfg


@pytest.mark.parametrize("real,sim", [*PAIRS.items(), *TUT.items()])
def test_1117_cell_differs_from_its_sim_cell_only_in_dataset_values(real, sim):
    r = _load(REPO / "configs" / "poly" / real)
    s = _load(REPO / "configs" / "sim_truth" / sim)
    assert _strip_dataset_keys(r) == _strip_dataset_keys(s)
    assert r["data_loader"]["args"]["data_dir"] == r["data_loader"]["args"]["shoebox_file_names"]["data_dir"]


@pytest.mark.parametrize("which", SETS)
def test_1117_cells_share_every_dataset_value(which):
    cfgs = [_load(REPO / "configs" / "poly" / c) for c in SETS[which]]
    for where, keys in DATASET_KEYS.items():
        for k in keys:
            vals = []
            for c in cfgs:
                node = c
                for w in where:
                    node = node.get(w, {})
                if k in node:
                    vals.append(node[k])
            assert all(v == vals[0] for v in vals), (where, k, vals)


def _poly_batch():
    counts, sb, mask, md = gh._batch()
    return counts, sb.squeeze(-1), mask.squeeze(-1), md


@pytest.mark.parametrize("real", [*PAIRS, *TUT])
def test_1117_cell_trains_through_the_factory(real):
    torch.manual_seed(0)
    m = construct_integrator(_load(REPO / "configs" / "poly" / real)).train()
    out = m._step(_poly_batch(), step="train")
    assert torch.isfinite(out["loss"])
    out["loss"].backward()
    trained = ("encoders.", "surrogates.qp.") if "svae_bg" in real else ("encoders.", "surrogates.")
    dead = [n for n, p in m.named_parameters()
            if p.requires_grad and n.startswith(trained) and (p.grad is None or float(p.grad.abs().sum()) == 0)]
    assert not dead, dead


DETNOISE = "dhfr_1117_2x2_svae_bg_learned_basis_detnoise.yaml"
DETNOISE_KEYS = {
    ("integrator", "args"): {"rb_noise_a": 0.26, "rb_noise_b": 1.5, "rb_pedestal": "constant",
                             "rb_pedestal_value": 10.0},
    ("loss", "args"): {"likelihood": "normal", "normal_variance": "coupled", "normal_gain": 0.26,
                       "normal_read_noise": 1.2247, "normal_offset": 10.0},
}


@pytest.mark.parametrize("prefix", ["dhfr_1117_2x2_", "dhfr_1117_tut_2x2_"])
def test_detnoise_cell_differs_from_its_poisson_cell_only_in_the_noise_model(prefix):
    d = _load(REPO / "configs" / "poly" / DETNOISE.replace("dhfr_1117_2x2_", prefix))
    p = _load(REPO / "configs" / "poly" / f"{prefix}svae_bg_learned_basis.yaml")
    for (a, b), keys in DETNOISE_KEYS.items():
        for k, v in keys.items():
            assert d[a][b].pop(k) == v, k
    assert d == p


@pytest.mark.parametrize("prefix", ["dhfr_1117_2x2_", "dhfr_1117_tut_2x2_"])
def test_detnoise_cell_trains_and_exports_through_the_factory(prefix):
    torch.manual_seed(0)
    cfg = _load(REPO / "configs" / "poly" / DETNOISE.replace("dhfr_1117_2x2_", prefix))
    m = construct_integrator(cfg).train()
    lik = m.loss.count_likelihood
    assert lik.name == "normal" and float(lik.offset) == 10.0 and float(lik.gain) == pytest.approx(0.26)
    batch = _poly_batch()
    out = m._step(batch, step="train")
    assert torch.isfinite(out["loss"])
    out["loss"].backward()
    dead = [n for n, p in m.named_parameters()
            if p.requires_grad and n.startswith(("encoders.", "surrogates.qp."))
            and (p.grad is None or float(p.grad.abs().sum()) == 0)]
    assert not dead, dead

    m.eval()
    m.predict_keys = ["i_rb", "var_rb", "rb_pedestal"]
    assert m.rb_pedestal == "constant" and m.rb_pedestal_value == 10.0
    with torch.inference_mode():
        pred = m.predict_step(batch, 0)
    assert torch.isfinite(pred["i_rb"]).all() and (pred["var_rb"] > 0).all()
    assert (pred["rb_pedestal"] == 10.0).all()


GEOMFIX = "dhfr_1117_geomfix_2x2_svae_bg_streak_pose.yaml"  # predictions from laue.refine with the distance free


def test_geomfix_cell_differs_from_its_tutorial_cell_only_in_dataset_values():
    g = _load(REPO / "configs" / "poly" / GEOMFIX)
    t = _load(REPO / "configs" / "poly" / GEOMFIX.replace("geomfix", "tut"))
    assert _strip_dataset_keys(g) == _strip_dataset_keys(t)
    assert g["data_loader"]["args"]["data_dir"].endswith("dhfr_1117/shoeboxes_25_geomfix")
    assert g["data_loader"]["args"]["data_dir"] == g["data_loader"]["args"]["shoebox_file_names"]["data_dir"]
    assert g["loss"]["args"]["beam_center"] == g["surrogates"]["qp"]["args"]["beam_center"] == [1971.6, 1969.3]
    assert (g["loss"]["args"]["init_G"], g["loss"]["args"]["init_B"]) == (1123.6, 13.6)


def test_geomfix_cell_trains_through_the_factory():
    test_1117_cell_trains_through_the_factory(GEOMFIX)
