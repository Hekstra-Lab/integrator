#!/usr/bin/env python
"""Pre-flight for Test 8-Claude (obs_min_var 1.0) on the panel-13 defect-masked
data. READ-ONLY.

Reuses, unmodified:
  preflight_full.py (pf8)                       C1 config, C2 inputs, C3-C6 chunk scan,
                                                C6b/C7 real loader + Test 8 factory build
  ../../test9_normal_qi/full_data/
    preflight_test9_p13defect8.py (p13)         P2 counts, P3 split, P4 defect pixels

  P0  reference Test 8-Claude config unchanged (sha256)
  C1  new config passes the original Test 8 C1 checks (Photon-latent keys,
      frozen cctbx B/G, 25 epochs, == production baseline except the allowed keys)
  P1  new config == Test 8-Claude config except data_loader.args.chunk_dir,
      which is the p13defect8 chunk dir used by the Test 9 p13defect8 run
  C2  inputs; P2 expected counts; P3 split byte-identical to the unmasked chunks
  C3-C6  full chunk scan (image_id 1:1 + dense, gain window, exact steps/epoch)
  P4  all 8 panel-13 defect pixels masked in every covering row
  C7  real data module + Test 8 factory build + one finite real batch
  P5  checkpoint filename fix: enabled in run_test8_full_ckptfix.py, not
      disabled by the sbatch, installs and names by trainer.current_epoch
  C8  run dir absent, free scratch
  C9' tracked src/*.py == snapshot except make_shoeboxes.py (image-ID fix,
      extraction only, not imported by train/predict); protected files == HEAD
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
TEST8_DIR = HERE.parent
T9_FULL = TEST8_DIR.parent / "test9_normal_qi" / "full_data"
for p in (HERE, TEST8_DIR, T9_FULL):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import preflight_full as pf8  # noqa: E402  (unmodified)
import preflight_test9_p13defect8 as p13  # noqa: E402  (unmodified; shares pf8.FAILS/SUMMARY)

check, header = pf8.check, pf8.header
FAILS, SUMMARY = pf8.FAILS, pf8.SUMMARY
assert p13.FAILS is FAILS and p13.SUMMARY is SUMMARY, "pre-flight modules not shared"

REPO = pf8.REPO
T8_CONFIG = REPO / "workflows/mfx101555026/configs/mfx_chunked_sqrt_squareplus_full_test8_claude_minvar1.yaml"
T8_CONFIG_SHA256 = "14e7effd52fc297a153a0ba3eb5bfb4d28f286ef0067809a1d0ec005707a7ce9"
NEW_CHUNKS = p13.NEW_CHUNKS
SBATCH = HERE / "run_full_test8_claude_minvar1_p13defect8.sbatch"
ALLOWED_SRC_DIFF = p13.ALLOWED_SRC_DIFF


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def check_configs(cfg_path: Path, expect_epochs: int) -> dict:
    header("P0 reference Test 8-Claude config unchanged")
    s8 = sha(T8_CONFIG)
    check("Test 8-Claude config unchanged (sha256)", s8 == T8_CONFIG_SHA256, s8[:16])

    new = pf8.check_config(cfg_path, expect_epochs)  # C1 on the NEW config

    header("P1 new config == Test 8-Claude config except data_loader.args.chunk_dir")
    ref = yaml.safe_load(T8_CONFIG.read_text())
    cd = new["data_loader"]["args"]["chunk_dir"]
    check("chunk_dir is the p13defect8 masked chunk dir (same as Test 9 p13defect8)",
          Path(cd) == NEW_CHUNKS, cd)
    a, b = deepcopy(ref), deepcopy(new)
    a["data_loader"]["args"]["chunk_dir"] = b["data_loader"]["args"]["chunk_dir"] = "<allowed>"
    diff = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
    check("everything else identical to the Test 8-Claude config", a == b,
          f"differing sections: {diff}" if diff else "")
    SUMMARY["reference_test8_config"] = str(T8_CONFIG)
    return new


def check_ckpt_fix() -> None:
    header("P5 checkpoint filename fix")
    import run_test8_full_ckptfix as runner

    src = Path(runner.__file__).read_text()
    check("run_test8_full_ckptfix.py enables the fix unless --no-ckpt-name-fix is passed",
          'name_fix = "--no-ckpt-name-fix" not in rest' in src
          and "run_test9.install_checkpoint_name_fix()" in src)
    check("runner does NOT inject the Test 9 registry keys",
          "inject_test9_into_registry" not in src.split('"""', 2)[-1])
    check("sbatch uses run_test8_full_ckptfix.py and does not pass --no-ckpt-name-fix",
          SBATCH.exists() and "run_test8_full_ckptfix.py" in SBATCH.read_text()
          and "--no-ckpt-name-fix" not in SBATCH.read_text(), SBATCH.name)
    try:
        import pytorch_lightning.callbacks as cb
        import torch

        orig = cb.ModelCheckpoint
        runner.run_test9.install_checkpoint_name_fix()
        fixed = cb.ModelCheckpoint
        installed = getattr(fixed, "_test9_epoch_name_fix", False)

        class _T:  # minimal trainer stand-in
            current_epoch = 23
            global_step = 0
            callback_metrics = {"epoch": torch.tensor(22.99998)}
            logged_metrics = {}

        try:
            ep = int(fixed(dirpath="/nonexistent")._monitor_candidates(_T())["epoch"])
        except Exception as e:  # noqa: BLE001
            ep = f"call failed: {e!r}"[:150]
        cb.ModelCheckpoint = orig
        check("checkpoint-name fix installs and names files by trainer.current_epoch",
              installed and ep == 23, f"epoch candidate = {ep} (23 expected)")
    except Exception as e:  # noqa: BLE001
        check("checkpoint-name fix installs (private Lightning API present)", False, repr(e))


def check_outputs_and_src(run_dir: Path, min_free_tb: float) -> None:
    header("C8 output + disk")
    check("run dir does not exist", not run_dir.exists(), str(run_dir))
    probe = run_dir.parent if run_dir.parent.exists() else run_dir.parent.parent
    try:
        free_tb = shutil.disk_usage(probe).free / 1e12
    except FileNotFoundError:
        free_tb = 0.0
    check(f"free space under {probe} >= {min_free_tb} TB", free_tb >= min_free_tb,
          f"{free_tb:.1f} TB free")
    SUMMARY.update(run_dir=str(run_dir), free_tb=round(free_tb, 2))

    header("C9' production source")
    cur = subprocess.run("git ls-files src | grep -E '\\.py$' | grep -v ipynb_checkpoints | xargs sha256sum",
                         shell=True, capture_output=True, text=True, check=True, cwd=REPO).stdout
    snap = pf8.SRC_SNAPSHOT.read_text()
    a = dict(reversed(line.split("  ", 1)) for line in snap.splitlines())
    b = dict(reversed(line.split("  ", 1)) for line in cur.splitlines())
    changed = sorted(f for f in set(a) | set(b) if a.get(f) != b.get(f))
    check("tracked src/*.py == Test 8 snapshot except make_shoeboxes.py (image-ID fix)",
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
    ap.add_argument("--skip-build", action="store_true", help="skip C7 (factory build)")
    ap.add_argument("--out-json", default=None)
    a = ap.parse_args()

    cfg_path = Path(a.config)
    cfg = check_configs(cfg_path, a.expect_epochs)
    chunk_dir = Path(cfg["data_loader"]["args"]["chunk_dir"])
    m = pf8.check_inputs(chunk_dir)
    if m is not None:
        p13.check_counts_and_split(chunk_dir, m)
        pf8.scan_chunks(chunk_dir, m, int(cfg["data_loader"]["args"]["batch_size"]), a.nproc)
        p13.check_defect(chunk_dir, a.nproc)
        if not a.skip_build:
            try:
                pf8.check_real_loader_and_loss(cfg_path, None, 3)
            except Exception as e:  # noqa: BLE001
                import traceback

                traceback.print_exc()
                check("C7 real data module + factory build", False, f"{type(e).__name__}: {e}")
    else:
        print("  (P2-C7 skipped: inputs missing)")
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
