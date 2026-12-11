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
DATASET_KEYS = {
    ("loss", "args"): ("beam_center", "lambda_min", "lambda_max", "init_G", "init_B"),
    ("surrogates", "qp", "args"): ("beam_center", "lambda_min", "lambda_max"),
    ("data_loader", "args"): ("data_dir",),
    ("data_loader", "args", "shoebox_file_names"): ("data_dir",),
}


def _load(path):
    yaml = pytest.importorskip("yaml")
    return yaml.safe_load(path.read_text())


def _strip_dataset_keys(cfg):
    cfg = copy.deepcopy(cfg)
    for where, keys in DATASET_KEYS.items():
        node = cfg
        for k in where:
            node = node.get(k, {}) if isinstance(node, dict) else {}
        for k in keys:
            node.pop(k, None)
    return cfg


@pytest.mark.parametrize("real,sim", PAIRS.items())
def test_1117_cell_differs_from_its_sim_cell_only_in_dataset_values(real, sim):
    r = _load(REPO / "configs" / "poly" / real)
    s = _load(REPO / "configs" / "sim_truth" / sim)
    assert _strip_dataset_keys(r) == _strip_dataset_keys(s)
    assert r["data_loader"]["args"]["data_dir"] == r["data_loader"]["args"]["shoebox_file_names"]["data_dir"]


def test_1117_cells_share_every_dataset_value():
    cfgs = [_load(REPO / "configs" / "poly" / c) for c in PAIRS]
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


@pytest.mark.parametrize("real", PAIRS)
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
