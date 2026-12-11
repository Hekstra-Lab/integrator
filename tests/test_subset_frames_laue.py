"""subset_frames.py --laue keeps the first N images by RANK of image_num, as laue-dials BATCH numbers them."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "mono" / "subset_frames.py"


def _dataset(root: Path) -> np.ndarray:
    rng = np.random.default_rng(0)
    # image offsets with gaps, as hewl_1118: 0-999 holding 992 distinct values
    present = np.setdiff1d(np.arange(20), [3, 7])
    img = rng.choice(present, size=300).astype(np.float32)
    n = len(img)
    np.save(root / "counts.npy", rng.poisson(3, size=(n, 25)).astype(np.int32))
    np.save(root / "masks.npy", np.ones((n, 25), dtype=np.int32))
    torch.save({"image_num": torch.as_tensor(img), "refl_ids": torch.arange(n, dtype=torch.float32)},
               root / "metadata.pt")
    torch.save(torch.arange(n), root / "concentration.pt")
    np.save(root / "group_labels_1.npy", np.arange(n))
    torch.save(torch.zeros(5), root / "bg_prior.pt")  # dataset-level: linked
    (root / "dataset.yaml").write_text(yaml.safe_dump({"n_reflections": n, "geometry": {"h": 5, "w": 5}}))
    return img


def test_laue_rank_subset(tmp_path):
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    img = _dataset(src)
    subprocess.run([sys.executable, str(SCRIPT), "--laue", "--src", str(src), "--dst", str(dst),
                    "--images", "5"], check=True)
    # ranks 0-4 of {0,1,2,4,5,6,8,...} are image_num 0,1,2,4,5: 5 is kept, 3 never existed
    want = np.isin(img, [0, 1, 2, 4, 5])
    meta = torch.load(dst / "metadata.pt", weights_only=False)
    assert set(meta["image_num"].numpy().tolist()) == {0, 1, 2, 4, 5}
    ids = meta["refl_ids"].numpy().astype(int)
    assert np.array_equal(ids, np.flatnonzero(want))
    assert np.array_equal(np.load(dst / "counts.npy"), np.load(src / "counts.npy")[ids])
    assert np.array_equal(torch.load(dst / "concentration.pt").numpy(), ids)
    assert np.array_equal(np.load(dst / "group_labels_1.npy"), ids)
    assert (dst / "bg_prior.pt").is_symlink()
    spec = yaml.safe_load((dst / "dataset.yaml").read_text())
    assert spec["n_reflections"] == int(want.sum())
    sub = yaml.safe_load((dst / "subset.yaml").read_text())
    assert sub["image_num_kept"] == [0, 5]
