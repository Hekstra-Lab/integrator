"""`device_resident: true` yields the default loader's batches, gathered on the device.

The default path builds a training batch per reflection in workers and collates it
(36.6 ms a batch of 2048 on hewl_1118); the resident path copies the dataset to the
device once and gathers each batch there (0.5 ms). The option is only worth having if
the batches are the same: same reflections in the same order, same values, same dtypes.
"""

import numpy as np
import pytest
import pytorch_lightning as pl
import torch
import yaml

from integrator.data_loaders.poly_data_module import (
    DeviceResidentBatches,
    PolychromaticDataModule,
)

N, P = 300, 25


def _write(tmp_path, integer_counts=True):
    g = np.random.default_rng(0)
    counts = g.poisson(5.0, size=(N, P)).astype(np.float32)
    if not integer_counts:
        counts += 0.25
    masks = (g.random((N, P)) > 0.1).astype(np.float32)
    np.save(tmp_path / "counts.npy", counts)
    np.save(tmp_path / "masks.npy", masks)
    asu = torch.from_numpy(g.integers(0, 60, N))
    reference = {
        "image_num": torch.from_numpy(g.integers(0, 20, N)).float(),
        "d": torch.from_numpy(g.uniform(1.8, 4.0, N)).float(),
        "wavelength": torch.from_numpy(g.uniform(1.0, 1.2, N)).float(),
        "asu_id": asu,
        "nonanom_id": asu // 2,
        "centric": (asu.numpy() % 7) == 0,
        "refl_ids": torch.arange(N),
        "is_test": torch.zeros(N, dtype=torch.bool),
        "H": torch.zeros(N),
        "K": torch.zeros(N),
        "L": torch.zeros(N),
    }
    torch.save(reference, tmp_path / "metadata.pt")
    (tmp_path / "dataset.yaml").write_text(
        yaml.safe_dump(
            {
                "geometry": {"d": 1, "h": 5, "w": 5, "data_dim": "2d"},
                "n_reflections": N,
                "polychromatic": True,
                "files": {"counts": "counts.npy", "masks": "masks.npy", "reference": "metadata.pt"},
                "stats": {"raw": [5.0, 5.0], "anscombe": [4.5, 1.0]},
            }
        )
    )


def _dm(tmp_path, resident, **kw):
    dm = PolychromaticDataModule(
        data_dir=tmp_path,
        batch_size=32,
        validation_split=0.2,
        num_workers=0,
        min_valid_pixels=1,
        transform="anscombe",
        group_by_asu_id=True,
        group_by_key="nonanom_id",
        split_seed=1,
        device_resident=resident,
        shoebox_file_names={"counts": "counts.npy", "masks": "masks.npy", "reference": "metadata.pt"},
        **kw,
    )
    dm.setup()
    return dm


def _epoch(dm, seed):
    np.random.seed(seed)
    out = []
    for c, s, m, md in dm.train_dataloader():
        out.append((c.cpu(), s.cpu(), m.cpu(), {k: v.cpu() for k, v in md.items()}))
    return out


@pytest.mark.parametrize("integer_counts", [True, False])
@pytest.mark.parametrize("max_obs", [None, 3])
def test_resident_batches_equal_the_default_loaders(tmp_path, integer_counts, max_obs):
    _write(tmp_path, integer_counts)
    ref_dm, res_dm = _dm(tmp_path, False, max_obs_per_hkl=max_obs), _dm(tmp_path, True, max_obs_per_hkl=max_obs)
    assert isinstance(res_dm.train_dataloader(), DeviceResidentBatches)
    for seed in (0, 1):
        ref, res = _epoch(ref_dm, seed), _epoch(res_dm, seed)
        assert len(ref) == len(res) >= 3
        # len() is the sampler's estimate, the same for both paths
        assert len(res_dm.train_dataloader()) == len(ref_dm.train_dataloader())
        for a, b in zip(ref, res):
            for x, y in zip(a[:3], b[:3]):
                assert x.dtype == y.dtype and torch.equal(x, y)
            assert a[3].keys() == b[3].keys() and "centric" in b[3]
            for k in a[3]:
                assert a[3][k].dtype == b[3][k].dtype and torch.equal(a[3][k], b[3][k]), k
    # each epoch is a fresh permutation of the groups
    np.random.seed(0)
    e0 = [r[3]["refl_ids"] for r in res_dm.train_dataloader()]
    e1 = [r[3]["refl_ids"] for r in res_dm.train_dataloader()]
    assert not all(torch.equal(x, y) for x, y in zip(e0, e1))
    if max_obs is None:  # max_obs_per_hkl draws a different subset each epoch
        assert torch.equal(torch.cat(e0).sort().values, torch.cat(e1).sort().values)


def test_resident_storage_is_narrowed_only_when_exact(tmp_path):
    _write(tmp_path, integer_counts=True)
    r = _dm(tmp_path, True).train_dataloader()
    assert r._counts.dtype == torch.int16 and r._masks.dtype == torch.bool
    _write(tmp_path, integer_counts=False)
    r = _dm(tmp_path, True).train_dataloader()
    assert r._counts.dtype == torch.float32


def test_resident_needs_grouping_and_off_is_the_dataloader(tmp_path):
    _write(tmp_path)
    assert isinstance(_dm(tmp_path, False).train_dataloader(), torch.utils.data.DataLoader)
    dm = PolychromaticDataModule(
        data_dir=tmp_path, batch_size=32, num_workers=0, min_valid_pixels=1, device_resident=True,
        shoebox_file_names={"counts": "counts.npy", "masks": "masks.npy", "reference": "metadata.pt"},
    )
    dm.setup()
    with pytest.raises(ValueError, match="group_by_asu_id"):
        dm.train_dataloader()


class _Count(pl.LightningModule):
    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(()))
        self.seen = []

    def training_step(self, batch, _):
        counts, std, masks, md = batch
        self.seen.append(md["refl_ids"].cpu())
        return (self.w - std.mean()) ** 2

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=0.1)


def test_lightning_trains_an_epoch_from_the_resident_batches(tmp_path):
    _write(tmp_path)
    dm = _dm(tmp_path, True)
    model = _Count()
    trainer = pl.Trainer(max_epochs=2, accelerator="cpu", logger=False, enable_checkpointing=False,
                         enable_progress_bar=False, limit_val_batches=0, enable_model_summary=False)
    trainer.fit(model, datamodule=dm)
    train = torch.tensor(dm.train_dataset.indices)
    want = dm.full_dataset.reference["refl_ids"][train].sort().values
    ids = torch.cat(model.seen)
    assert ids.numel() == 2 * want.numel()
    assert torch.equal(ids[: want.numel()].sort().values, want)
    assert torch.equal(ids[want.numel():].sort().values, want)
