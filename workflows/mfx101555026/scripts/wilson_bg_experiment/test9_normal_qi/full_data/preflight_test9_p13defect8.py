#!/usr/bin/env python
"""Pre-flight for Test 9 on the panel-13 defect-masked data. READ-ONLY.

Same checks as preflight_test9.py (which is reused, unmodified), adapted to a
config whose ONLY change vs the Test 9 config is data_loader.args.chunk_dir:

  P0  Test 9 config + Test 8-Claude config unchanged (sha256), and the Test 9
      config still passes the original T1 checks (Photon-latent + Normal-qi)
  P1  new config == Test 9 config except data_loader.args.chunk_dir, which
      points at ..._corrected_imageid_p13defect8/chunks_sqrt_squareplus
  C2  inputs (manifest fields, chunk files, bg prior, Wilson B/G finite)
  P2  expected counts: 115,146,952 rows, 124,975 images, 2,303 chunks,
      train 92,117,222 / val 23,029,730; Wilson B/G 124,975 finite, 0 fallbacks
  P3  train/val split unchanged: train_labels.csv / val_labels.csv
      byte-identical to the unmasked corrected chunks
  C3-C6  full chunk scan (per-file provenance, image_id 1:1 + dense, gain
      window, exact steps/epoch)            [unmodified Test 8 code]
  P4  all 8 panel-13 defect pixels masked in every covering row, every chunk
  T7  real factory build + real batch (Test 9 vs Test 8 on the SAME new
      chunks): loss/prior/KL/Photon-latent checks, loss finite, backward finite
  P5  checkpoint filename fix: present in run_test9.py, enabled by default,
      installs without error
  C8  run dir absent, free scratch
  C9' production src/: tracked *.py identical to the Test 9 snapshot EXCEPT
      src/integrator/cli/make_shoeboxes.py (image-ID fix, extraction only;
      not imported by train/predict -- verified); protected files == HEAD
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import preflight_test9 as pf9  # noqa: E402  (unmodified; imports the Test 8 preflight)

pf8 = pf9.pf8
check, header = pf9.check, pf9.header
FAILS, SUMMARY = pf9.FAILS, pf9.SUMMARY
REPO = pf9.REPO
CFG_DIR = REPO / "workflows/mfx101555026/configs"
T9_CONFIG = CFG_DIR / "mfx_chunked_sqrt_squareplus_full_test9_normal_qi.yaml"
T9_CONFIG_SHA256 = "3282916a9627f440d7bd20ef23fdc445fb8ba1b2fa8460ecaddba90f98dbb3e0"
BASE = Path("/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx")
NEW_CHUNKS = BASE / "mfx_shoebox_allruns_269_289_no275_024_rg101_corrected_imageid_p13defect8/chunks_sqrt_squareplus"
OLD_CHUNKS = BASE / "mfx_shoebox_allruns_269_289_no275_024_rg101_corrected_imageid/chunks_sqrt_squareplus"
N_ROWS, N_IMAGES, N_CHUNKS, N_TRAIN, N_VAL = 115_146_952, 124_975, 2303, 92_117_222, 23_029_730
DEFECT = [(13, 160, 135), (13, 158, 134), (13, 159, 134), (13, 160, 134),
          (13, 159, 135), (13, 161, 135), (13, 162, 136), (13, 163, 136)]
W = H = 25
ALLOWED_SRC_DIFF = {"src/integrator/cli/make_shoeboxes.py"}


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def check_configs(cfg_path: Path, expect_epochs: int) -> dict:
    header("P0 reference configs unchanged; Test 9 config passes the original T1")
    s9 = sha(T9_CONFIG)
    check("Test 9 config unchanged (sha256)", s9 == T9_CONFIG_SHA256, s9[:16])
    pf9.check_config_t9(T9_CONFIG, expect_epochs)  # includes the Test 8-Claude sha check

    header("P1 new config == Test 9 config except data_loader.args.chunk_dir")
    new = yaml.safe_load(cfg_path.read_text())
    ref = yaml.safe_load(T9_CONFIG.read_text())
    cd = new["data_loader"]["args"]["chunk_dir"]
    check("chunk_dir is the p13defect8 masked chunk dir", Path(cd) == NEW_CHUNKS, cd)
    a, b = deepcopy(ref), deepcopy(new)
    a["data_loader"]["args"]["chunk_dir"] = b["data_loader"]["args"]["chunk_dir"] = "<allowed>"
    diff = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
    check("everything else identical to the Test 9 config (loss, qi/qp/qbg, encoders, "
          "optimizer, trainer, checkpoint, batch size, predict keys)", a == b,
          f"differing sections: {diff}" if diff else "")
    la = new["loss"]["args"]
    check("Normal-qi + Photon-latent keys present in the new config",
          new["loss"]["name"] == pf9.LOSS_KEY and new["surrogates"]["qi"]["name"] == pf9.SURROGATE_KEY
          and la.get("photon_mode") == "claude_latent" and la.get("gain_source") == "wavelength"
          and la.get("fixed_gain") is None and la.get("obs_min_var") == 1.0
          and la.get("image_level_wilson") is True and la.get("wilson_bg_init") == "cctbx"
          and la.get("wilson_bg_trainable") is False and la.get("observation_likelihood") == "normal",
          f"{new['loss']['name']} / {new['surrogates']['qi']['name']}")
    SUMMARY.update(config=str(cfg_path), reference_test9_config=str(T9_CONFIG),
                   max_epochs=int(new["trainer"]["max_epochs"]),
                   batch_size=int(new["data_loader"]["args"]["batch_size"]))
    return new


def check_counts_and_split(chunk_dir: Path, m: dict) -> None:
    header("P2 expected rows / images / chunks / split / Wilson B/G")
    check(f"n_valid_rows == {N_ROWS:,}", m["n_valid_rows"] == N_ROWS, f"{m['n_valid_rows']:,}")
    check(f"n_images == {N_IMAGES:,}", m["n_images"] == N_IMAGES, f"{m['n_images']:,}")
    check(f"n_chunks == {N_CHUNKS}", m["n_chunks"] == N_CHUNKS, str(m["n_chunks"]))
    check(f"n_train/n_val == {N_TRAIN:,}/{N_VAL:,}", (m["n_train"], m["n_val"]) == (N_TRAIN, N_VAL),
          f"{m['n_train']:,}/{m['n_val']:,}")
    check("manifest source_data_dir is the p13defect8 data dir",
          m["source_data_dir"] == str(chunk_dir.parent), m["source_data_dir"])
    w = np.load(chunk_dir / "wilson_bg_running_sums.npy", allow_pickle=True).item()
    B, G = np.asarray(w["B_array"]), np.asarray(w["G_array"])
    nfb = int(((B == 20.0) & (G == 1000.0)).sum())
    check(f"Wilson B/G: {N_IMAGES:,} finite entries, 0 fallbacks",
          int(w["n_images"]) == len(B) == len(G) == N_IMAGES
          and bool(np.isfinite(B).all() and np.isfinite(G).all()) and nfb == 0,
          f"n={len(B)} fallbacks={nfb}")

    header("P3 train/val split unchanged vs the unmasked corrected chunks")
    for f in ("train_labels.csv", "val_labels.csv"):
        check(f"{f} byte-identical", sha(chunk_dir / f) == sha(OLD_CHUNKS / f))
    mo = yaml.safe_load((OLD_CHUNKS / "manifest.yaml").read_text())
    check("manifest split / chunk list / per-chunk train-val counts identical",
          mo["split"] == m["split"] and mo["chunks"] == m["chunks"])


def _defect_one(cdir: str):
    c = Path(cdir)
    with np.load(c / "metadata.npz") as md:
        pn, x0, y0 = md["panel"].astype(np.int64), md["bbox.0"].astype(np.int64), md["bbox.2"].astype(np.int64)
    mk = np.load(c / "mask.npy", mmap_mode="r")
    n_cov = n_valid = 0
    for p, x, y in DEFECT:
        s = np.flatnonzero((pn == p) & (x0 <= x) & (x < x0 + W) & (y0 <= y) & (y < y0 + H))
        if s.size:
            col = (y - y0[s]) * W + (x - x0[s])
            v = np.asarray(mk[s])[np.arange(s.size), col]
            n_cov += int(s.size)
            n_valid += int(v.sum())
    return n_cov, n_valid


def check_defect(chunk_dir: Path, nproc: int) -> None:
    header("P4 the 8 panel-13 defect pixels are masked in every chunk")
    from multiprocessing import Pool

    dirs = sorted(str(p) for p in chunk_dir.glob("chunk_*"))
    with Pool(nproc) as pool:
        res = pool.map(_defect_one, dirs, chunksize=8)
    n_cov = sum(r[0] for r in res)
    n_valid = sum(r[1] for r in res)
    check("no defect pixel valid in any shoebox covering it",
          n_cov > 0 and n_valid == 0, f"{n_cov:,} (row, pixel) positions covered, {n_valid} valid")
    SUMMARY["defect_positions_covered"] = n_cov


def check_ckpt_fix() -> None:
    header("P5 checkpoint filename fix")
    import run_test9

    src = Path(run_test9.__file__).read_text()
    check("run_test9.py enables the fix unless --no-ckpt-name-fix is passed",
          'name_fix = "--no-ckpt-name-fix" not in rest' in src)
    sb = (HERE / "run_full_test9_normal_qi_p13defect8.sbatch")
    check("new sbatch does not pass --no-ckpt-name-fix",
          sb.exists() and "--no-ckpt-name-fix" not in sb.read_text(), str(sb.name))
    # Install in this (preflight) process only, then exercise it on a fake
    # trainer: the averaged float epoch 22.99998 must name epoch=0023.
    try:
        import pytorch_lightning.callbacks as cb
        import torch

        orig = cb.ModelCheckpoint
        run_test9.install_checkpoint_name_fix()
        fixed = cb.ModelCheckpoint
        installed = getattr(fixed, "_test9_epoch_name_fix", False)

        class _T:  # minimal trainer stand-in for _monitor_candidates
            current_epoch = 23
            global_step = 0
            callback_metrics = {"epoch": torch.tensor(22.99998)}
            logged_metrics = {}

        try:
            cands = fixed(dirpath="/nonexistent")._monitor_candidates(_T())
            ep = int(cands["epoch"])
        except Exception as e:  # noqa: BLE001
            ep = f"call failed: {e!r}"[:150]
        cb.ModelCheckpoint = orig  # restore
        check("checkpoint-name fix installs and names files by trainer.current_epoch",
              installed and ep == 23, f"epoch candidate = {ep} (23 expected)")
    except Exception as e:  # noqa: BLE001
        check("checkpoint-name fix installs (private Lightning API present)", False, repr(e))


def check_outputs_and_src(run_dir: Path, min_free_tb: float) -> None:
    header("C8 output + disk")
    import shutil

    check("run dir does not exist", not run_dir.exists(), str(run_dir))
    free_tb = shutil.disk_usage(run_dir.parent).free / 1e12
    check(f"free space under {run_dir.parent} >= {min_free_tb} TB", free_tb >= min_free_tb,
          f"{free_tb:.1f} TB free")
    SUMMARY.update(run_dir=str(run_dir), free_tb=round(free_tb, 2))

    header("C9' production source")
    cur = subprocess.run("git ls-files src | grep -E '\\.py$' | grep -v ipynb_checkpoints | xargs sha256sum",
                         shell=True, capture_output=True, text=True, check=True, cwd=REPO).stdout
    snap = (pf9.TEST9_DIR / "src_sha256_before.txt").read_text()
    a = dict(reversed(line.split("  ", 1)) for line in snap.splitlines())
    b = dict(reversed(line.split("  ", 1)) for line in cur.splitlines())
    changed = sorted(f for f in set(a) | set(b) if a.get(f) != b.get(f))
    check("tracked src/*.py == Test 9 snapshot except make_shoeboxes.py (image-ID fix)",
          set(changed) <= ALLOWED_SRC_DIFF, f"changed: {changed}")
    imp = subprocess.run(
        [sys.executable, "-c",
         "import sys, integrator.cli.train, integrator.cli.predict, integrator.utils;"
         "print(any(m.endswith('make_shoeboxes') for m in sys.modules))"],
        capture_output=True, text=True, cwd=REPO)
    check("train/predict do not import make_shoeboxes", imp.stdout.strip() == "False",
          (imp.stdout + imp.stderr).strip()[-200:])
    d = subprocess.run(["git", "diff", "--stat", "HEAD", "--", *pf8.PROTECTED],
                       capture_output=True, text=True, cwd=REPO).stdout
    check("protected files (losses, registry, train, predict) == git HEAD", d.strip() == "", d.strip())
    SUMMARY["git_head"] = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                                         capture_output=True, text=True, cwd=REPO).stdout.strip()
    SUMMARY["src_changed_vs_snapshot"] = changed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--expect-epochs", type=int, default=25)
    ap.add_argument("--min-free-tb", type=float, default=2.0)
    ap.add_argument("--nproc", type=int, default=16)
    ap.add_argument("--out-json", default=None)
    a = ap.parse_args()

    cfg_path = Path(a.config)
    cfg = check_configs(cfg_path, a.expect_epochs)
    chunk_dir = Path(cfg["data_loader"]["args"]["chunk_dir"])
    m = pf8.check_inputs(chunk_dir)
    if m is not None:
        check_counts_and_split(chunk_dir, m)
        pf8.scan_chunks(chunk_dir, m, int(cfg["data_loader"]["args"]["batch_size"]), a.nproc)
        check_defect(chunk_dir, a.nproc)
        try:
            # Test 9 and Test 8 both built on the NEW chunks (same data for the comparison)
            pf9.check_build_t9(cfg_path, str(chunk_dir))
        except Exception as e:  # noqa: BLE001
            import traceback

            traceback.print_exc()
            check("T7 real factory build", False, f"{type(e).__name__}: {e}")
    else:
        print("  (P2-T7 skipped: inputs missing)")
    check_ckpt_fix()
    check_outputs_and_src(Path(a.run_dir), a.min_free_tb)

    if "steps_per_epoch" in SUMMARY:
        SUMMARY["total_optimizer_steps"] = SUMMARY["steps_per_epoch"] * SUMMARY["max_epochs"]
    SUMMARY.pop("_chunk_train_batches", None)
    SUMMARY["fails"] = FAILS
    header("SUMMARY")
    for k, v in SUMMARY.items():
        print(f"  {k}: {v}")
    if a.out_json:
        Path(a.out_json).write_text(json.dumps(SUMMARY, indent=2, default=str))
    if FAILS:
        print(f"\nPRE-FLIGHT FAILED ({len(FAILS)}):")
        for f in FAILS:
            print(f"  - {f}")
        sys.exit(1)
    print("\nPRE-FLIGHT PASSED")


if __name__ == "__main__":
    main()
