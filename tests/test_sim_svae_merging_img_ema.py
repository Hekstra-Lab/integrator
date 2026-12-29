"""The hewl_1118 `_lorentz_d2_img_ema` model and its harmonic variant on the DHFR simulations (mos005, mos025, mos050).

Each sim config is the hewl_1118 config with only the dataset's own values changed, and its `_harmonic` config is
the sim config with only the harmonic keys changed; both build through `construct_integrator` and take a training
step that reaches the encoders and the scale.
"""

import importlib.util
import pathlib

import pytest
import torch
import yaml

from integrator.utils.factory_utils import construct_integrator

ROOT = pathlib.Path(__file__).resolve().parents[1]
HEWL = ROOT / "configs" / "poly" / "hewl1118_svae_merging_mlp_streak_pose_lorentz_d2_img_ema.yaml"
SIM = ROOT / "configs" / "sim_truth"
BASE = "{}_m0_default_svae_merging_mlp_streak_pose_lorentz_d2_img_ema"
# n_hkl without and with the orders reached only through another row, and the most orders on one row
SETS = {"mos005": (36061, 36106, 6), "mos025": (23933, 23966, 5), "mos050": (16413, 16443, 5)}

_spec = importlib.util.spec_from_file_location("hewl1118_tests", ROOT / "tests" / "test_hewl1118_svae_merging.py")
_hewl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_hewl)


def _load(path):
    return yaml.safe_load(path.read_text())


def _data_dir(m):
    return f"/n/holylabs/hekstra_lab/Users/laldama/data/sims/paper_full/{m}/shoeboxes/pc_m0_default_25_merge"


@pytest.mark.parametrize("m", SETS)
def test_sim_config_changes_only_the_dataset_values(m):
    sim, hewl = _load(SIM / f"{BASE.format(m)}.yaml"), _load(HEWL)
    a = sim["integrator"]["args"]
    assert (a.pop("dmin"), a.pop("n_hkl")) == (1.63, SETS[m][0])
    assert (a.pop("scale_lambda_min"), a.pop("scale_lambda_max")) == (1.01, 1.19)
    assert (a.pop("scale_beam_center"), a.pop("scale_r_max"), a.pop("scale_n_images")) == ([2074.5, 2181.5], 1721.0, 181)
    q = sim["surrogates"]["qp"]["args"]
    assert (q.pop("beam_center"), q.pop("lambda_min"), q.pop("lambda_max")) == ([2074.5, 2181.5], 1.01, 1.19)
    w = sim["loss"]["args"]
    assert (w.pop("init_G"), w.pop("init_B")) == (1528.8, 14.9)
    dl = sim["data_loader"]["args"]
    assert dl.pop("data_dir") == _data_dir(m)
    f = dl["shoebox_file_names"]
    assert (f.pop("data_dir"), f.pop("reference")) == (_data_dir(m), "metadata.npy")
    for k in ("dmin", "n_hkl", "scale_lambda_min", "scale_lambda_max", "scale_beam_center", "scale_r_max",
              "scale_n_images"):
        hewl["integrator"]["args"].pop(k)
    for k in ("beam_center", "lambda_min", "lambda_max"):
        hewl["surrogates"]["qp"]["args"].pop(k)
    hewl["loss"]["args"].pop("init_G"), hewl["loss"]["args"].pop("init_B")
    hewl["data_loader"]["args"].pop("data_dir")
    hewl["data_loader"]["args"]["shoebox_file_names"].pop("data_dir")
    hewl["data_loader"]["args"]["shoebox_file_names"].pop("reference")
    hewl.pop("output")
    assert sim == hewl


@pytest.mark.parametrize("m", SETS)
def test_sim_harmonic_config_changes_only_the_harmonic_keys(m):
    base, harm = _load(SIM / f"{BASE.format(m)}.yaml"), _load(SIM / f"{BASE.format(m)}_harmonic.yaml")
    assert harm["integrator"].pop("name") == "svae_merging_lorentz_d2_harmonic"
    assert harm["integrator"]["args"].pop("n_hkl") == SETS[m][1]
    assert harm["integrator"]["args"].pop("asu_id_to_hkl_path") == "asu_id_to_hkl_harmonic.pt"
    dl = harm["data_loader"]["args"]
    assert dl.pop("group_by_key") == "harmonic_group_id"
    assert dl.pop("extra_columns") == [f"harmonic_{q}_{k}" for k in range(1, SETS[m][2] + 1)
                                       for q in ("asu_id", "wavelength", "d")]
    assert dl["shoebox_file_names"].pop("reference") == "metadata_merge_harmonic.pt"
    base["integrator"].pop("name"), base["integrator"]["args"].pop("n_hkl")
    base["data_loader"]["args"].pop("group_by_key"), base["data_loader"]["args"]["shoebox_file_names"].pop("reference")
    assert harm == base


@pytest.mark.parametrize("suffix", ["", "_harmonic"])
def test_mos005_configs_build_and_a_training_step_reaches_encoders_and_scale(suffix):
    torch.manual_seed(0)
    model = construct_integrator(_load(SIM / f"{BASE.format('mos005')}{suffix}.yaml")).train()
    assert type(model).__name__ == ("SVAEMergingLorentzD2HarmonicIntegrator" if suffix else
                                    "SVAEMergingLorentzD2Integrator")
    counts, shoebox, mask, md = _hewl._batch()
    g = torch.Generator().manual_seed(1)
    md["image_num"] = torch.randint(1, 181, md["image_num"].shape, generator=g).float()
    md["wavelength"] = 1.02 + 0.16 * torch.rand(md["wavelength"].shape, generator=g)
    md["xyzcal.px.0"] += 2074.5 - _hewl.BEAM[0]
    md["xyzcal.px.1"] += 2181.5 - _hewl.BEAM[1]
    md["bbox.0"], md["bbox.2"] = torch.floor(md["xyzcal.px.0"]) - 12, torch.floor(md["xyzcal.px.1"]) - 12
    if suffix:  # one spot carrying a second order, a reflection never observed as a row
        b = md["asu_id"].numel()
        md["harmonic_asu_id_1"] = torch.full((b,), -1, dtype=torch.long)
        md["harmonic_wavelength_1"], md["harmonic_d_1"] = torch.zeros(b), torch.zeros(b)
        md["harmonic_asu_id_1"][3], md["harmonic_wavelength_1"][3] = 36100, float(md["wavelength"][3]) * 6 / 7
        md["harmonic_d_1"][3] = float(md["d"][3]) * 6 / 7
    loss = model._step((counts, shoebox, mask, md), "train")["loss"]
    assert torch.isfinite(loss)
    loss.backward()
    dead = [n for n, p in model.named_parameters()
            if p.requires_grad and n.startswith(("encoders.", "scale_fn."))
            and (p.grad is None or float(p.grad.abs().sum()) == 0)]
    assert not dead, dead
