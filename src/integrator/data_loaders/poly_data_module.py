import logging
import os

import numpy as np
import pytorch_lightning as pl
import torch
import yaml
from torch.utils.data import DataLoader, Subset

from integrator.data_loaders.data_module import (
    IntegratorDataset,
    _load_shoebox_array,
)
from integrator.data_loaders.grouped_sampler import (
    GroupedAsuIdBatchSampler,
    GroupedAsuIdSampler,
)

logger = logging.getLogger(__name__)

POLY_DS_COLS = [
    "refl_ids",
    "is_test",
    "d",
    "wavelength",
    "image_num",
    "group_label",
    "H",
    "K",
    "L",
    "intensity.sum.value",
    "intensity.sum.variance",
    "background.sum.value",
    "background.sum.variance",
    "s1.0",
    "s1.1",
    "s1.2",
    "xyzcal.px.0",
    "xyzcal.px.1",
    "xyzcal.px.2",
    "panel",
    "flags",
    # how many observations share this reflection's latent, so the
    # Wilson prior can be tempered by 1/N instead of applied per observation
    "multiplicity",
    # window origin on the panel (fast, slow), so a physics profile can be
    # rendered on the shoebox's own pixels
    "bbox.0",
    "bbox.2",
    # orders of the same direction in band; >1 means the spot is a harmonic sum
    "n_harmonics",
    # Merging/scaling identity + anomalous metadata. Each is included in the
    # batch only when present in the reference file (IntegratorDataset filters by
    # `if k in reference`), so older poly metadata without them is unaffected.
    #   asu_id       - canonical reflection id (scripts/prepare_asu_ids.py),
    #                  required for grouped merging.
    #   nonanom_id   - Friedel-pooled id; centric / friedel_plus for the
    #                  anomalous-preserving terms (scripts/add_friedel_metadata.py).
    #   absorption_sh- per-obs crystal-frame real-SH basis for the MLP scale's
    #                  absorption inputs (a stills variant of
    #                  scripts/extract_crystal_frame_sh.py).
    "asu_id",
    "nonanom_id",
    "centric",
    "friedel_plus",
    "absorption_sh",
]


class DeviceResidentBatches:
    """Training batches gathered from tensors held on one device.

    The default path builds each batch in a worker by calling
    `IntegratorDataset.__getitem__` once per reflection and collating, then
    copies it to the GPU: 36.6 ms a batch of 2048 on hewl_1118, against about
    32 ms of compute a step at mc_samples 4. Here the dataset is copied to the
    device once and a batch is one indexed gather per array (0.5 ms).

    The batch indices come from the same batch sampler, so the batches are the
    reflections the default path would have drawn, in the same order, with the
    same values and dtypes: counts are stored in the narrowest integer type
    that holds them exactly when they are integers, masks as bool when they
    are 0/1, and each is cast back to its original dtype after the gather.
    Metadata columns that are numpy arrays become tensors as `default_collate`
    makes them.
    """

    def __init__(self, dataset, batch_sampler, device):
        self.batch_sampler = batch_sampler
        self.device = torch.device(device)
        self._counts, self._counts_dtype = self._narrow(dataset.counts)
        self._masks, self._masks_dtype = self._narrow(dataset.masks)
        self._std = dataset.standardized_counts.to(self.device)
        self._meta = {}
        for k in dataset.column_names:
            if k not in dataset.reference:
                continue
            v = dataset.reference[k]
            if isinstance(v, np.ndarray):
                v = torch.from_numpy(np.ascontiguousarray(v))
            if not torch.is_tensor(v):
                raise TypeError(
                    f"device_resident needs tensor or numpy metadata; column "
                    f"{k!r} is {type(v).__name__}"
                )
            self._meta[k] = v.to(self.device)

    def _narrow(self, x):
        dtype = x.dtype
        if x.is_floating_point() and x.numel() and bool((x == x.round()).all()):
            lo, hi = float(x.min()), float(x.max())
            if lo >= 0 and hi <= 1:
                return x.to(torch.bool).to(self.device), dtype
            for t in (torch.int16, torch.int32):
                info = torch.iinfo(t)
                if lo >= info.min and hi <= info.max:
                    return x.to(t).to(self.device), dtype
        return x.to(self.device), dtype

    def __len__(self):
        return len(self.batch_sampler)

    def __iter__(self):
        for idx in self.batch_sampler:
            i = torch.as_tensor(idx, dtype=torch.long).to(self.device, non_blocking=True)
            yield (
                self._counts[i].to(self._counts_dtype),
                self._std[i],
                self._masks[i].to(self._masks_dtype),
                {k: v[i] for k, v in self._meta.items()},
            )


class PolychromaticDataModule(pl.LightningDataModule):
    """DataModule for polychromatic (Laue) stills shoeboxes."""

    def __init__(
        self,
        data_dir,
        batch_size: int = 256,
        validation_split: float = 0.2,
        num_workers: int = 8,
        include_test: bool = True,
        subset_size: int | None = None,
        resolution_cutoff: float | None = None,
        min_valid_pixels: int = 10,
        shoebox_file_names: dict | None = None,
        transform: str | None = None,
        mask_fill: str = "legacy",
        group_by_asu_id: bool = False,
        group_by_key: str = "asu_id",
        max_obs_per_hkl: int | None = None,
        extra_columns: list[str] | None = None,
        ice_ring_ranges: list | None = None,
        # Half-open [min, max) on `image_num`, so the bound reads like a frame
        # count: max_image_num 360 keeps frames 0..359.
        min_image_num: int | None = None,
        max_image_num: int | None = None,
        # Half-dataset splits for a merging model. Its output IS the merged
        # value, so there are no independent per-observation estimates to
        # correlate -- the only honest CC(1/2) merges two independent halves
        # of the DATA and compares the results, as careless does with its
        # xval files. Alternating images keeps both halves spanning the whole
        # rotation, which contiguous halves do not.
        image_parity: int | None = None,
        # Seed of the train/validation permutation (and of the subset draw).
        # None keeps the unseeded draw, so every run validates on different
        # shoeboxes and validation losses of two runs are not comparable.
        split_seed: int | None = None,
        # Hold the dataset on the GPU and gather each training batch there
        # (DeviceResidentBatches). Same batches as the default path; needs
        # group_by_asu_id and room on the device for the standardized counts
        # (4 bytes a pixel) plus the counts and masks (1-4 bytes a pixel).
        # Validation, test and predict loaders are unchanged.
        device_resident: bool = False,
        # Drop every row whose spot is a Laue harmonic sum (n_harmonics > 1,
        # written by scripts/poly/add_harmonic_orders.py): the row's counts
        # hold photons of other orders of the same ray, which a model that
        # credits a spot to one reflection puts in the indexed one.
        drop_harmonic_overlaps: bool = False,
    ):
        super().__init__()
        self.drop_harmonic_overlaps = drop_harmonic_overlaps
        self.device_resident = device_resident
        self._resident = None
        self.split_seed = split_seed
        self.min_image_num = min_image_num
        self.max_image_num = max_image_num
        if image_parity not in (None, 0, 1):
            raise ValueError(
                f"image_parity must be 0, 1 or None; got {image_parity!r}"
            )
        self.image_parity = image_parity
        self.data_dir = str(data_dir)
        self.batch_size = batch_size
        self.validation_split = validation_split
        self.include_test = include_test
        self.subset_size = subset_size
        self.num_workers = num_workers
        self.resolution_cutoff = resolution_cutoff
        self.min_valid_pixels = min_valid_pixels
        # Grouped batching for merging/scaling: pack complete HKL groups per
        # batch so the per-HKL sufficient-statistic sum is complete in one batch.
        self.group_by_asu_id = group_by_asu_id
        self.group_by_key = group_by_key
        self.max_obs_per_hkl = max_obs_per_hkl
        # Extra metadata keys to expose in the batch beyond POLY_DS_COLS (e.g. a
        # custom grouping id, or scale inputs). Included only when present in the
        # reference file, so listing an absent key is harmless.
        self.column_names = POLY_DS_COLS + list(extra_columns or [])
        # Drop resolution bands (e.g. ice rings) at load time.
        self.ice_ring_ranges = ice_ring_ranges

        self.shoebox_file_names = shoebox_file_names or {
            "counts": "counts.npy",
            "masks": "masks.npy",
            "reference": "metadata.npy",
        }

        transform = transform or "standardization"
        if transform not in ("anscombe", "log1p", "standardization"):
            raise ValueError(
                f"transform must be 'anscombe', 'log1p', or 'standardization'; "
                f"got {transform!r}"
            )
        if mask_fill not in ("legacy", "zero", "local_median"):
            raise ValueError(
                "mask_fill must be 'legacy', 'zero', or 'local_median'; "
                f"got {mask_fill!r}"
            )
        self.transform = transform
        self.mask_fill = mask_fill

        self.full_dataset = None
        self.beam_center_px = None

    def setup(self, stage=None):
        counts = _load_shoebox_array(
            os.path.join(self.data_dir, self.shoebox_file_names["counts"])
        ).squeeze(-1)
        masks = _load_shoebox_array(
            os.path.join(self.data_dir, self.shoebox_file_names["masks"])
        ).squeeze(-1)
        from integrator.io import load_data, read_dataset_spec

        spec = read_dataset_spec(self.data_dir)
        if spec is None:
            raise FileNotFoundError(
                f"dataset.yaml not found in {self.data_dir}; "
                "regenerate the dataset with mksbox"
            )
        stats_key = "anscombe" if self.transform == "anscombe" else "raw"
        stats = torch.tensor(spec["stats"][stats_key], dtype=torch.float32)
        reference = load_data(
            os.path.join(self.data_dir, self.shoebox_file_names["reference"])
        )

        crystal_meta = spec.get("crystal") or {}
        self.beam_center_px = crystal_meta.get("beam_center_px")
        if self.beam_center_px is not None:
            logger.info(
                "Beam center (px): %.1f, %.1f",
                self.beam_center_px[0],
                self.beam_center_px[1],
            )
        if self.group_by_asu_id and self.group_by_key not in reference:
            raise KeyError(
                f"group_by_key={self.group_by_key!r} is not in the reference "
                f"metadata. Available keys include {sorted(reference)[:20]}... "
                "Run scripts/prepare_asu_ids.py to add 'asu_id' (and "
                "scripts/add_friedel_metadata.py for 'nonanom_id')."
            )

        crystal_path = os.path.join(self.data_dir, "crystal.yaml")
        if os.path.exists(crystal_path):
            with open(crystal_path) as f:
                crystal_meta = yaml.safe_load(f)
            self.beam_center_px = crystal_meta.get("beam_center_px")
            if self.beam_center_px is not None:
                logger.info(
                    "Beam center (px): %.1f, %.1f",
                    self.beam_center_px[0],
                    self.beam_center_px[1],
                )

        all_dead = masks.sum(-1) < self.min_valid_pixels
        n_dead = all_dead.sum().item()
        if n_dead > 0:
            logger.info(
                "Removed %d reflections with < %d valid pixels",
                n_dead,
                self.min_valid_pixels,
            )
        counts = counts[~all_dead]
        masks = masks[~all_dead]
        reference = {k: v[~all_dead] for k, v in reference.items()}

        if self.drop_harmonic_overlaps:
            if "n_harmonics" not in reference:
                raise KeyError(
                    "drop_harmonic_overlaps needs an 'n_harmonics' column; write "
                    "one with scripts/poly/add_harmonic_orders.py and point "
                    "shoebox_file_names.reference at its output"
                )
            single = torch.as_tensor(reference["n_harmonics"]) <= 1
            logger.info(
                "Removed %d rows whose spot is a harmonic sum (n_harmonics > 1)",
                int((~single).sum()),
            )
            counts = counts[single]
            masks = masks[single]
            reference = {k: v[single] for k, v in reference.items()}

        # Image range, so the batch cut is a config knob rather than something
        # baked into a dataset at shoebox-build time. `mksbox --max-images`
        # does the same thing permanently; doing it here lets one dataset
        # covering every frame serve a 360-frame run and a 999-frame run, and
        # lets a model be scored against a baseline MTZ cut to the same
        # batches without regenerating shoeboxes.
        if (
            self.min_image_num is not None
            or self.max_image_num is not None
            or self.image_parity is not None
        ):
            if "image_num" not in reference:
                raise KeyError(
                    "min_image_num/max_image_num/image_parity need an "
                    "'image_num' column in "
                    "the reference metadata; this dataset has "
                    f"{sorted(reference)[:12]}..."
                )
            img = reference["image_num"]
            selection = torch.ones_like(img, dtype=torch.bool)
            if self.min_image_num is not None:
                selection &= img >= self.min_image_num
            if self.max_image_num is not None:
                selection &= img < self.max_image_num
            if self.image_parity is not None:
                selection &= (img.long() % 2) == self.image_parity
            logger.info(
                "Image range [%s, %s): kept %d reflections, removed %d",
                "-inf" if self.min_image_num is None else self.min_image_num,
                "inf" if self.max_image_num is None else self.max_image_num,
                int(selection.sum().item()),
                int((~selection).sum().item()),
            )
            if not bool(selection.any()):
                raise ValueError(
                    "the image range selected no reflections; image_num spans "
                    f"{float(img.min()):.0f}..{float(img.max()):.0f}"
                )
            counts = counts[selection]
            masks = masks[selection]
            reference = {k: v[selection] for k, v in reference.items()}

        if self.resolution_cutoff is not None and "d" in reference:
            selection = reference["d"] < self.resolution_cutoff
            n_cut = (~selection).sum().item()
            if n_cut > 0:
                logger.info(
                    "Removed %d reflections with d >= %.2f", n_cut, self.resolution_cutoff
                )
            counts = counts[selection]
            masks = masks[selection]
            reference = {k: v[selection] for k, v in reference.items()}

        # Standardize counts
        if self.mask_fill != "legacy":
            # One semantics for every transform: transform, standardize, then fill the
            # masked pixels. Under `legacy` the `* masks` lands on different sides of
            # the centering, so a masked pixel means a different thing per transform.
            if self.transform == "anscombe":
                t = 2 * (counts.clamp(min=0) + 0.375).sqrt()
                t = (t - stats[0]) / stats[1].sqrt()
            elif self.transform == "log1p":
                t = torch.log1p(counts.clamp(min=0))
            else:
                t = (counts - stats[0]) / stats[1].sqrt()
            valid = masks.bool()
            if self.mask_fill == "zero":
                standardized_counts = t * masks
            else:
                big = torch.finfo(t.dtype).max
                fill = torch.where(valid, t, torch.full_like(t, big)).median(
                    dim=-1, keepdim=True
                ).values
                fill = torch.where(
                    valid.any(dim=-1, keepdim=True), fill, torch.zeros_like(fill)
                )
                standardized_counts = torch.where(valid, t, fill.expand_as(t))
        elif self.transform == "anscombe":
            anscombe_transformed = 2 * (counts.clamp(min=0) + 0.375).sqrt()
            standardized_counts = (
                (anscombe_transformed - stats[0]) / stats[1].sqrt()
            ) * masks
        elif self.transform == "log1p":
            standardized_counts = torch.log1p(counts.clamp(min=0)) * masks
        else:
            standardized_counts = ((counts * masks) - stats[0]) / stats[
                1
            ].sqrt()

        self.full_dataset = IntegratorDataset(
            counts,
            standardized_counts,
            masks,
            reference,
            column_names=self.column_names,
        )

        is_test = reference.get("is_test")
        all_indices = torch.arange(len(self.full_dataset))

        gen = None
        if self.split_seed is not None:
            gen = torch.Generator().manual_seed(int(self.split_seed))
        if self.subset_size is not None and self.subset_size < len(
            self.full_dataset
        ):
            all_indices = all_indices[
                torch.randperm(len(all_indices), generator=gen)[: self.subset_size]
            ]

        if is_test is not None and is_test.any():
            test_mask = is_test[all_indices].bool()
            test_idx = all_indices[test_mask]
            train_val_idx = all_indices[~test_mask]
        else:
            test_idx = torch.tensor([], dtype=torch.long)
            train_val_idx = all_indices

        self.test_dataset = Subset(self.full_dataset, test_idx.tolist())

        perm = torch.randperm(len(train_val_idx), generator=gen)
        val_size = int(len(train_val_idx) * self.validation_split)
        val_idx = train_val_idx[perm[:val_size]]
        train_idx = train_val_idx[perm[val_size:]]

        self.val_dataset = Subset(self.full_dataset, val_idx.tolist())
        self.train_dataset = Subset(self.full_dataset, train_idx.tolist())

    def train_dataloader(self):
        if self.device_resident and not self.group_by_asu_id:
            raise ValueError("device_resident needs group_by_asu_id")
        if self.group_by_asu_id:
            sampler = GroupedAsuIdBatchSampler(
                asu_ids=self.full_dataset.reference[self.group_by_key],
                indices=torch.tensor(
                    self.train_dataset.indices, dtype=torch.long
                ),
                batch_size=self.batch_size,
                shuffle=True,
                drop_last=False,
                max_obs_per_hkl=self.max_obs_per_hkl,
            )
            if self.device_resident:
                if self._resident is None:
                    device = "cuda" if torch.cuda.is_available() else "cpu"
                    self._resident = DeviceResidentBatches(
                        self.full_dataset, sampler, device
                    )
                else:
                    self._resident.batch_sampler = sampler
                return self._resident
            return DataLoader(
                self.full_dataset,
                batch_sampler=sampler,
                num_workers=self.num_workers,
                pin_memory=True,
            )
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True,
        )

    def val_dataloader(self):
        if self.group_by_asu_id:
            # Single-index GroupedAsuIdSampler (not BatchSampler) for val, so
            # Lightning sees dataloader.sampler / .batch_size; see RotationData-
            # Module.val_dataloader for why batch_sampler= breaks the val cadence.
            sampler = GroupedAsuIdSampler(
                asu_ids=self.full_dataset.reference[self.group_by_key],
                indices=torch.tensor(
                    self.val_dataset.indices, dtype=torch.long
                ),
                shuffle=False,
            )
            return DataLoader(
                self.full_dataset,
                sampler=sampler,
                batch_size=self.batch_size,
                num_workers=self.num_workers,
                pin_memory=True,
            )
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
        )

    def test_dataloader(self):
        if self.include_test:
            return DataLoader(
                self.test_dataset,
                batch_size=self.batch_size,
                shuffle=False,
                num_workers=self.num_workers,
                pin_memory=True,
            )
        return None

    def predict_dataloader(self, grouped: bool = False):
        # `grouped=True` packs complete HKL groups per batch (needs
        # group_by_asu_id), which the merging integrators' finalize_merge
        # requires. max_obs_per_hkl is forced off so the merge sees every
        # observation.
        if grouped and self.group_by_asu_id:
            sampler = GroupedAsuIdBatchSampler(
                asu_ids=self.full_dataset.reference[self.group_by_key],
                indices=torch.arange(len(self.full_dataset), dtype=torch.long),
                batch_size=self.batch_size,
                shuffle=False,
                drop_last=False,
                max_obs_per_hkl=None,
            )
            return DataLoader(
                self.full_dataset,
                batch_sampler=sampler,
                num_workers=self.num_workers,
                pin_memory=True,
            )
        return DataLoader(
            self.full_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
        )
