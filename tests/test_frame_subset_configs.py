"""The 720-frame hewl_9b7c configs build through the factory and differ from their sources in data_dir alone."""

from __future__ import annotations

import pathlib

import pytest

from integrator.utils.factory_utils import construct_integrator

ROOT = pathlib.Path(__file__).resolve().parents[1] / "configs"
PAIRS = [("mono/hewl9b7c_mono_expmean_lp.yaml", "mono/hewl9b7c_mono_expmean_lp_f720.yaml"),
         ("gate_arch/hewl9b7c_svae_bg.yaml", "mono/hewl9b7c_svae_bg_f720.yaml")]


@pytest.mark.parametrize("src,sub", PAIRS, ids=[p[1] for p in PAIRS])
def test_frame_subset_config(src, sub):
    yaml = pytest.importorskip("yaml")
    a = yaml.safe_load((ROOT / src).read_text())
    b = yaml.safe_load((ROOT / sub).read_text())
    assert b["data_loader"]["args"]["data_dir"].endswith("scaling_dataset_f720")
    b_cmp = yaml.safe_load((ROOT / sub).read_text())
    b_cmp["data_loader"]["args"]["data_dir"] = a["data_loader"]["args"]["data_dir"]
    b_cmp["data_loader"]["args"]["shoebox_file_names"]["data_dir"] = a["data_loader"]["args"]["data_dir"]
    assert b_cmp == a
    # geometry comes from the dataset's dataset.yaml at train time (apply_dataset_defaults); 9b7c's values
    b["integrator"]["args"].update(data_dim="3d", d=3, h=21, w=21)
    construct_integrator(b)
