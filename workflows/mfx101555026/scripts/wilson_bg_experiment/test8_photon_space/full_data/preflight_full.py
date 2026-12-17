#!/usr/bin/env python
"""Pre-flight for the FULL-DATA Test 8-Claude run. READ-ONLY.

Writes nothing except the optional --out-json summary. Does not modify any
production source file, chunk, artifact or run directory. Exits non-zero if
ANY check fails, and prints every check (PASS/FAIL) so a dry run shows the
complete picture even when it fails.

Checks
  C1  config: Test 8 key/mode/gain/min_var, B/G, batch, lr, 25 epochs,
      checkpoint every epoch, no seed key; structural diff vs the full-data
      production baseline config is limited to the allowed keys
  C2  inputs: chunk_dir + manifest v2 + preprocessing settings, every chunk's
      files, bg_prior_1.npy, wilson_bg_running_sums.npy (len == n_images)
  C3  --mfx provenance (no --mfx-combined): manifest source_data_dir, every
      source_refl / source_expt is a per-file r####_idx-data_#####_integrated
      name, stems match
  C4  corrected image_id: 1:1 image_id <-> source_refl over ALL chunks, dense
      0..n_images-1, n_images == #unique source_refl
  C5  gain window: every row's wavelength gives a gain inside the Test 8
      sanity window (otherwise training would raise mid-run)
  C6  steps/epoch: exact count from per-chunk is_train (ChunkedDataset yields
      ceil(n_train_chunk / batch_size) per chunk; each chunk goes to exactly
      one worker so the total is independent of num_workers), cross-checked
      against the manifest and against REAL ChunkedDataset iteration
  C7  real factory build via runtime registry injection: loss class, photon
      mode, gain source, observation_model.min_var, frozen B/G, one real
      batch -> finite loss
  C8  run dir absent; free disk
  C9  production src/ byte-identical to the pre-setup snapshot; protected
      files identical to git HEAD
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import shutil
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
TEST8_DIR = HERE.parent
REPO = Path("/sdf/home/t/thaoh/s3df_practice/integrator")
BASELINE_CONFIG = (
    REPO
    / "workflows/mfx101555026/configs/mfx_chunked_sqrt_squareplus_cctbx_fixed_BG.yaml"
)
PROTECTED = [
    "src/integrator/model/loss/wilson_loss.py",
    "src/integrator/model/loss/monochromatic_wilson_loss.py",
    "src/integrator/registry.py",
    "src/integrator/cli/train.py",
    "src/integrator/cli/predict.py",
]
SRC_SNAPSHOT = HERE / "src_sha256_before.txt"

PER_FILE_REFL = re.compile(r"^r\d{4}_idx-data_\d{5}_integrated\.refl$")
PER_FILE_EXPT = re.compile(r"^r\d{4}_idx-data_\d{5}_integrated\.expt$")
GAIN_MIN, GAIN_MAX = 9.0, 10.5  # == photon_space_likelihood._GAIN_MIN/_MAX
HC_KEV_A = 6.62607015 * 2.99792458 / 1.602176634

FAILS: list[str] = []
SUMMARY: dict = {}


def check(name: str, ok: bool, detail: str = "") -> bool:
    print(
        f"  [{'PASS' if ok else 'FAIL'}] {name}"
        + (f"  -- {detail}" if detail else "")
    )
    if not ok:
        FAILS.append(name)
    return ok


def header(t: str) -> None:
    print(f"\n=== {t} ===", flush=True)


def find_key(o, key):
    if isinstance(o, dict):
        for k, v in o.items():
            if k == key:
                yield v
            yield from find_key(v, key)
    elif isinstance(o, list):
        for v in o:
            yield from find_key(v, key)


# --------------------------------------------------------------------- C1
def check_config(cfg_path: Path, expect_epochs: int) -> dict:
    header("C1 config")
    cfg = yaml.safe_load(cfg_path.read_text())
    la = cfg["loss"]["args"]
    print(f"  config: {cfg_path}")
    check(
        "loss.name == monochromatic_wilson_test8_photon",
        cfg["loss"]["name"] == "monochromatic_wilson_test8_photon",
        cfg["loss"]["name"],
    )
    check(
        "photon_mode == claude_latent",
        la.get("photon_mode") == "claude_latent",
        str(la.get("photon_mode")),
    )
    check(
        "gain_source == wavelength",
        la.get("gain_source") == "wavelength",
        str(la.get("gain_source")),
    )
    check(
        "fixed_gain is null",
        "fixed_gain" in la and la["fixed_gain"] is None,
        repr(la.get("fixed_gain")),
    )
    mv = list(find_key(cfg, "obs_min_var"))
    check(
        "exactly one obs_min_var == 1.0",
        len(mv) == 1 and float(mv[0]) == 1.0,
        str(mv),
    )
    check(
        "B/G: image_level_wilson true, wilson_bg_init cctbx, wilson_bg_trainable false, "
        "init_log_B 20, init_log_G 1000",
        la.get("image_level_wilson") is True
        and la.get("wilson_bg_init") == "cctbx"
        and la.get("wilson_bg_trainable") is False
        and float(la.get("init_log_B")) == 20.0
        and float(la.get("init_log_G")) == 1000.0,
    )
    check(
        "observation_likelihood normal, n_bins 1, lp_correction false",
        la.get("observation_likelihood") == "normal"
        and int(la.get("n_bins")) == 1
        and la.get("lp_correction") is False,
    )
    check(
        f"trainer.max_epochs == {expect_epochs}",
        int(cfg["trainer"]["max_epochs"]) == expect_epochs,
        str(cfg["trainer"]["max_epochs"]),
    )
    check(
        "checkpoint every_n_epochs 1, save_top_k -1",
        cfg["checkpoint"]["every_n_epochs"] == 1
        and cfg["checkpoint"]["save_top_k"] == -1,
    )
    check(
        "batch_size 2048, lr 0.001, weight_decay 0.0",
        cfg["data_loader"]["args"]["batch_size"] == 2048
        and cfg["optimizer"]["lr"] == 0.001
        and cfg["optimizer"]["weight_decay"] == 0.0,
    )
    seeds = [
        k
        for k in ("seed", "random_seed", "seed_everything")
        if list(find_key(cfg, k))
    ]
    check("no seed key in config (baseline sets none)", not seeds, str(seeds))
    check(
        "data_loader chunked_rotation_data",
        cfg["data_loader"]["name"] == "chunked_rotation_data",
    )

    # structural diff vs the full-data production baseline
    base = yaml.safe_load(BASELINE_CONFIG.read_text())
    a, b = deepcopy(base), deepcopy(cfg)
    for d in (a, b):
        d["loss"]["name"] = "<allowed>"
        for k in ("photon_mode", "gain_source", "fixed_gain", "obs_min_var"):
            d["loss"]["args"].pop(k, None)
        d["data_loader"]["args"]["chunk_dir"] = "<allowed>"
    extra = [
        k
        for k in b["integrator"]["args"]["predict_keys"]
        if k not in a["integrator"]["args"]["predict_keys"]
    ]
    b["integrator"]["args"]["predict_keys"] = [
        k
        for k in b["integrator"]["args"]["predict_keys"]
        if k not in ("wavelength", "background.mean")
    ]
    check(
        "identical to baseline config except loss.name, 4 Test 8 keys, chunk_dir, "
        "+predict_keys [wavelength, background.mean]",
        a == b and extra == ["wavelength", "background.mean"],
        f"baseline={BASELINE_CONFIG.name}; extra predict_keys={extra}",
    )
    check(
        "chunk_dir differs from the PRE-FIX production chunks",
        cfg["data_loader"]["args"]["chunk_dir"]
        != base["data_loader"]["args"]["chunk_dir"],
        cfg["data_loader"]["args"]["chunk_dir"],
    )
    SUMMARY["config"] = str(cfg_path)
    SUMMARY["max_epochs"] = int(cfg["trainer"]["max_epochs"])
    SUMMARY["batch_size"] = int(cfg["data_loader"]["args"]["batch_size"])
    return cfg


# --------------------------------------------------------------------- C2
def check_inputs(chunk_dir: Path) -> dict | None:
    header("C2 inputs")
    print(f"  chunk_dir: {chunk_dir}")
    if not check("chunk_dir exists", chunk_dir.is_dir()):
        return None
    mpath = chunk_dir / "manifest.yaml"
    if not check("manifest.yaml exists", mpath.is_file()):
        return None
    m = yaml.safe_load(mpath.read_text())
    sp = m.get("split", {}) or {}
    check("manifest version 2", m.get("version") == 2, str(m.get("version")))
    check(
        "transform sqrt_squareplus, chunk_size 50000, n_bins 1",
        m.get("transform") == "sqrt_squareplus"
        and m.get("chunk_size") == 50000
        and m.get("n_bins") == 1,
        f"{m.get('transform')}/{m.get('chunk_size')}/{m.get('n_bins')}",
    )
    check(
        "split generated, validation_split 0.2, seed 42 (same split as baseline)",
        sp.get("mode") == "generated"
        and sp.get("validation_split") == 0.2
        and sp.get("seed") == 42,
        str(sp),
    )
    for col in (
        "image_id",
        "wavelength",
        "group_label",
        "is_test",
        "intensity.sum.value",
        "d",
    ):
        check(
            f"numeric_columns has {col}", col in m.get("numeric_columns", [])
        )
    check(
        "string_columns has source_refl, source_expt",
        {"source_refl", "source_expt"} <= set(m.get("string_columns", [])),
    )
    check(
        "n_chunks == len(chunks)",
        m.get("n_chunks") == len(m["chunks"]),
        f"{m.get('n_chunks')}",
    )
    missing = []
    for e in m["chunks"]:
        for f in (
            "counts.npy",
            "shoebox.npy",
            "mask.npy",
            "metadata.npz",
            "strings.parquet",
        ):
            if not (chunk_dir / e["dir"] / f).exists():
                missing.append(f"{e['dir']}/{f}")
    check(
        "every chunk has counts/shoebox/mask/metadata.npz/strings.parquet",
        not missing,
        f"{len(missing)} missing, e.g. {missing[:3]}"
        if missing
        else f"{len(m['chunks'])} chunks",
    )
    check("bg_prior_1.npy present", (chunk_dir / "bg_prior_1.npy").is_file())
    wb = chunk_dir / "wilson_bg_running_sums.npy"
    if check(
        "wilson_bg_running_sums.npy present (NOT auto-fitted for the Test 8 loss key)",
        wb.is_file(),
    ):
        a = np.load(wb, allow_pickle=True).item()
        nB, nG = len(a["B_array"]), len(a["G_array"])
        check(
            "B/G artifact length == manifest n_images",
            nB == nG == int(m["n_images"]),
            f"B={nB} G={nG} n_images={m['n_images']}",
        )
        fin = bool(
            np.isfinite(a["B_array"]).all() and np.isfinite(a["G_array"]).all()
        )
        nfb = int(
            np.sum(
                (np.asarray(a["B_array"]) == 20.0)
                & (np.asarray(a["G_array"]) == 1000.0)
            )
        )
        check("B/G artifact finite", fin, f"global-fallback images: {nfb}")
        SUMMARY["bg_artifact"] = {
            "path": str(wb),
            "n": nB,
            "n_global_fallback": nfb,
        }
    SUMMARY.update(
        manifest=str(mpath),
        chunk_dir=str(chunk_dir),
        n_images_manifest=int(m["n_images"]),
        n_train_manifest=int(m["n_train"]),
        n_val_manifest=int(m["n_val"]),
        n_valid_rows=int(m["n_valid_rows"]),
        n_chunks=int(m["n_chunks"]),
    )
    return m


# --------------------------------------------------------------------- scan
def _scan_one(args):
    d, bs = args
    import polars as pl

    with np.load(f"{d}/metadata.npz") as z:
        img = z["image_id"].astype(np.int64)
        tr = z["is_train"].astype(bool)
        va = z["is_val"].astype(bool)
        wl = z["wavelength"].astype(np.float64)
    s = pl.read_parquet(
        f"{d}/strings.parquet", columns=["source_refl", "source_expt"]
    )
    pairs = (
        pl.DataFrame({"i": img, "r": s["source_refl"], "e": s["source_expt"]})
        .unique()
        .rows()
    )
    n_tr = int(tr.sum())
    return {
        "dir": os.path.basename(d),
        "pairs": pairs,
        "n_rows": int(len(img)),
        "n_train": n_tr,
        "n_val": int(va.sum()),
        "train_batches": math.ceil(n_tr / bs),
        "wl_min": float(np.nanmin(wl)) if len(wl) else math.nan,
        "wl_max": float(np.nanmax(wl)) if len(wl) else math.nan,
        "wl_nonfinite": int((~np.isfinite(wl)).sum()),
    }


def scan_chunks(chunk_dir: Path, m: dict, bs: int, nproc: int) -> None:
    header(
        f"C3/C4/C5/C6 full scan of {len(m['chunks'])} chunks ({nproc} procs)"
    )
    dirs = [str(chunk_dir / e["dir"]) for e in m["chunks"]]
    img2refl: dict[int, set] = {}
    refl2img: dict[str, set] = {}
    bad_refl, bad_expt, bad_stem = set(), set(), set()
    res = []
    with ProcessPoolExecutor(nproc) as ex:
        for r in ex.map(_scan_one, [(d, bs) for d in dirs], chunksize=4):
            res.append(r)
            for i, rf, ef in r["pairs"]:
                img2refl.setdefault(i, set()).add(rf)
                refl2img.setdefault(rf, set()).add(i)
                if not PER_FILE_REFL.match(rf):
                    bad_refl.add(rf)
                if not PER_FILE_EXPT.match(ef):
                    bad_expt.add(ef)
                if rf.rsplit(".", 1)[0] != ef.rsplit(".", 1)[0]:
                    bad_stem.add((rf, ef))

    # C3 --mfx provenance
    sdd = str(m.get("source_data_dir", ""))
    check(
        "manifest source_data_dir has no 'combined'",
        "combined" not in sdd.lower(),
        sdd,
    )
    check(
        "every source_refl is a per-file r####_idx-data_#####_integrated.refl (--mfx, not --mfx-combined)",
        not bad_refl,
        f"{len(bad_refl)} bad, e.g. {sorted(bad_refl)[:3]}"
        if bad_refl
        else "",
    )
    check(
        "every source_expt is per-file *_integrated.expt",
        not bad_expt,
        f"{len(bad_expt)} bad, e.g. {sorted(bad_expt)[:3]}"
        if bad_expt
        else "",
    )
    check(
        "source_refl / source_expt stems match row-by-row",
        not bad_stem,
        f"{len(bad_stem)} mismatches" if bad_stem else "",
    )

    # C4 corrected image_id
    n_img = len(img2refl)
    n_refl = len(refl2img)
    multi_img = {i: v for i, v in img2refl.items() if len(v) > 1}
    multi_refl = {r: v for r, v in refl2img.items() if len(v) > 1}
    ids = np.array(sorted(img2refl))
    print(
        f"  unique image_id={n_img:,}  unique source_refl={n_refl:,}  "
        f"image_ids with >1 source_refl={len(multi_img):,}  source_refl with >1 image_id={len(multi_refl):,}"
    )
    if multi_img:
        k = next(iter(multi_img))
        print(f"    e.g. image_id {k} -> {sorted(multi_img[k])[:4]}")
    check(
        "CORRECTED image_id: each image_id maps to exactly one source_refl",
        not multi_img,
    )
    check("each source_refl maps to exactly one image_id", not multi_refl)
    check(
        "n unique image_id == n unique source_refl == manifest n_images",
        n_img == n_refl == int(m["n_images"]),
        f"{n_img} / {n_refl} / {m['n_images']}",
    )
    check(
        "image_id dense 0..n_images-1",
        len(ids) > 0 and ids[0] == 0 and ids[-1] == len(ids) - 1,
        f"[{ids[0] if len(ids) else '-'}, {ids[-1] if len(ids) else '-'}]",
    )

    # C5 gain window
    wl_min = min(r["wl_min"] for r in res)
    wl_max = max(r["wl_max"] for r in res)
    nonfin = sum(r["wl_nonfinite"] for r in res)
    g_lo, g_hi = HC_KEV_A / wl_max, HC_KEV_A / wl_min
    check(
        f"all wavelengths finite and gain in [{GAIN_MIN}, {GAIN_MAX}]",
        nonfin == 0 and GAIN_MIN <= g_lo and g_hi <= GAIN_MAX,
        f"wavelength [{wl_min:.5f}, {wl_max:.5f}] A -> gain [{g_lo:.4f}, {g_hi:.4f}]; non-finite={nonfin}",
    )

    # C6 steps/epoch
    by_dir = {e["dir"]: e for e in m["chunks"]}
    mism = [
        r["dir"]
        for r in res
        if r["n_train"] != by_dir[r["dir"]].get("n_train")
        or r["n_val"] != by_dir[r["dir"]].get("n_val")
    ]
    n_train = sum(r["n_train"] for r in res)
    n_val = sum(r["n_val"] for r in res)
    spe = sum(r["train_batches"] for r in res)
    check(
        "per-chunk is_train/is_val counts match manifest",
        not mism,
        f"{len(mism)} mismatched" if mism else "",
    )
    check(
        "sum is_train == manifest n_train",
        n_train == int(m["n_train"]),
        f"{n_train:,}",
    )
    SUMMARY.update(
        n_images=n_img,
        n_unique_source_refl=n_refl,
        n_train=n_train,
        n_val=n_val,
        steps_per_epoch=spe,
        val_batches_per_epoch=sum(math.ceil(r["n_val"] / bs) for r in res),
        wavelength_range=[wl_min, wl_max],
        gain_range=[g_lo, g_hi],
        _chunk_train_batches={r["dir"]: r["train_batches"] for r in res},
    )


# --------------------------------------------------------------------- C6b/C7
def check_real_loader_and_loss(
    cfg_path: Path, chunk_override: str | None, n_iter_chunks: int
) -> None:
    header(
        "C6b/C7 real data module + factory build (runtime registry injection)"
    )
    sys.path.insert(0, str(TEST8_DIR))
    import torch

    import run_test8  # unmodified Test 8 wrapper module

    run_test8._inject_test8_loss_into_registry()
    from integrator.data_loaders.chunked_data_module import ChunkedDataset
    from integrator.utils import (
        apply_dataset_defaults,
        construct_data_loader,
        construct_integrator,
        inject_binning_labels,
        load_config,
        prepare_per_bin_priors,
        resolve_config,
    )

    cfg = load_config(str(cfg_path))
    if chunk_override:
        cfg["data_loader"]["args"]["chunk_dir"] = chunk_override
    cfg = resolve_config(apply_dataset_defaults(cfg))
    prepare_per_bin_priors(
        cfg
    )  # no-op for this loss key (same as in train.py)
    dl = construct_data_loader(cfg)
    dl.setup()
    inject_binning_labels(dl, cfg)
    cfg["loss"]["args"]["n_images"] = dl.n_images
    tdl = dl.train_dataloader()
    try:
        n = len(tdl)
        print(f"  len(train_dataloader) = {n}")
        SUMMARY["len_train_dataloader"] = n
    except TypeError as e:
        print(
            f"  len(train_dataloader) not defined: {e}  "
            "(IterableDataset; steps/epoch taken from the exact per-chunk count + real iteration below)"
        )
        SUMMARY["len_train_dataloader"] = None

    # real iteration over a few chunks with the SAME ChunkedDataset class/args
    want = SUMMARY.get("_chunk_train_batches", {})
    picks = sorted(dl.chunk_dirs)
    picks = [picks[0], picks[len(picks) // 2], picks[-1]][:n_iter_chunks]
    ok = True
    for p in picks:
        ds = ChunkedDataset(
            chunk_dirs=[p],
            numeric_columns=dl.numeric_columns,
            string_columns=[],
            filter_key="is_train",
            shuffle_chunks=True,
            shuffle_within=True,
            batch_size=dl.batch_size,
        )
        got = sum(1 for _ in ds)
        exp = want.get(p.name)
        print(
            f"    {p.name}: real ChunkedDataset train batches = {got}  (count from scan = {exp})"
        )
        ok &= got == exp
    check(
        "real ChunkedDataset iteration == ceil(n_train_chunk / batch_size) for sampled chunks",
        ok,
    )

    integ = construct_integrator(deepcopy(cfg))
    loss = integ.loss
    om = loss.observation_model
    check(
        "loss class MonochromaticWilsonLossTest8 / photon_mode claude_latent / gain wavelength / fixed_gain None",
        type(loss).__name__ == "MonochromaticWilsonLossTest8"
        and loss.photon_mode == "claude_latent"
        and loss.gain_source == "wavelength"
        and loss.fixed_gain is None,
        f"{type(loss).__name__}/{loss.photon_mode}/{loss.gain_source}/{loss.fixed_gain}",
    )
    check(
        "observation_model PhotonNoiseLikelihood(normal), min_var == 1.0 (as built by the factory)",
        type(om).__name__ == "PhotonNoiseLikelihood"
        and om.name == "normal"
        and om.min_var == 1.0,
        f"{type(om).__name__}/{om.name}/min_var={om.min_var}",
    )
    check(
        "B/G embeddings frozen and sized n_images",
        not loss.raw_B_by_image.weight.requires_grad
        and not loss.raw_G_by_image.weight.requires_grad
        and loss.raw_B_by_image.num_embeddings == dl.n_images,
        f"n_images={dl.n_images}",
    )

    torch.manual_seed(0)
    batch = next(
        iter(
            ChunkedDataset(
                chunk_dirs=[picks[0]],
                numeric_columns=dl.numeric_columns,
                string_columns=[],
                filter_key="is_train",
                batch_size=dl.batch_size,
            )
        )
    )
    with torch.no_grad():
        out = integ(*batch)
        fo = out["forward_out"]
        ld = integ.loss(
            rate=fo["rates"],
            counts=fo["counts"],
            qp=out["qp"],
            qi=out["qi"],
            qbg=out["qbg"],
            mask=fo["mask"],
            group_labels=batch[3]["group_label"].long(),
            metadata=batch[3],
        )
    check(
        "one real batch forward + Test 8 loss is finite",
        bool(torch.isfinite(ld["loss"])),
        f"loss={float(ld['loss']):.3f}",
    )


# --------------------------------------------------------------------- C8/C9
def check_outputs_and_src(run_dir: Path, min_free_tb: float) -> None:
    header("C8 output + disk")
    check("run dir does not exist", not run_dir.exists(), str(run_dir))
    parent = run_dir.parent
    probe = parent if parent.exists() else parent.parent
    free_tb = shutil.disk_usage(probe).free / 1e12
    check(
        f"free space under {probe} >= {min_free_tb} TB",
        free_tb >= min_free_tb,
        f"{free_tb:.1f} TB free",
    )
    SUMMARY.update(run_dir=str(run_dir), free_tb=round(free_tb, 2))

    header("C9 production source unchanged")
    os.chdir(REPO)
    cur = subprocess.run(
        "git ls-files src | grep -E '\\.py$' | grep -v ipynb_checkpoints | xargs sha256sum",
        shell=True,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    if SRC_SNAPSHOT.exists():
        check(
            "all tracked src/*.py byte-identical to pre-setup snapshot",
            cur == SRC_SNAPSHOT.read_text(),
            f"{len(cur.splitlines())} files vs {SRC_SNAPSHOT.name}",
        )
    else:
        check("pre-setup src snapshot exists", False, str(SRC_SNAPSHOT))
    d = subprocess.run(
        ["git", "diff", "--stat", "HEAD", "--", *PROTECTED],
        capture_output=True,
        text=True,
    ).stdout
    check(
        "protected files (wilson_loss, monochromatic_wilson_loss, registry, train, predict) == git HEAD",
        d.strip() == "",
        d.strip(),
    )
    SUMMARY["git_head"] = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True
    ).stdout.strip()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--expect-epochs", type=int, default=25)
    ap.add_argument("--min-free-tb", type=float, default=2.0)
    ap.add_argument("--nproc", type=int, default=8)
    ap.add_argument(
        "--chunk-dir-override",
        default=None,
        help="DRY-RUN DIAGNOSTIC ONLY: inspect a different chunk_dir than the config's",
    )
    ap.add_argument(
        "--skip-build", action="store_true", help="skip C6b/C7 (factory build)"
    )
    ap.add_argument("--out-json", default=None)
    a = ap.parse_args()

    cfg_path = Path(a.config)
    cfg = check_config(cfg_path, a.expect_epochs)
    chunk_dir = Path(
        a.chunk_dir_override or cfg["data_loader"]["args"]["chunk_dir"]
    )
    if a.chunk_dir_override:
        print(
            f"\n  NOTE: --chunk-dir-override in effect (diagnostic only): {chunk_dir}"
        )
        SUMMARY["chunk_dir_override"] = str(chunk_dir)
    m = check_inputs(chunk_dir)
    if m is not None:
        scan_chunks(
            chunk_dir,
            m,
            int(cfg["data_loader"]["args"]["batch_size"]),
            a.nproc,
        )
        if not a.skip_build:
            try:
                check_real_loader_and_loss(cfg_path, a.chunk_dir_override, 3)
            except Exception as e:  # report, don't hide
                check(
                    "real data module + factory build",
                    False,
                    f"{type(e).__name__}: {e}",
                )
    else:
        print("  (C3-C7 skipped: inputs missing)")
    check_outputs_and_src(Path(a.run_dir), a.min_free_tb)

    if "steps_per_epoch" in SUMMARY:
        SUMMARY["total_optimizer_steps"] = (
            SUMMARY["steps_per_epoch"] * SUMMARY["max_epochs"]
        )
    SUMMARY.pop("_chunk_train_batches", None)
    SUMMARY["fails"] = FAILS
    header("SUMMARY")
    for k, v in SUMMARY.items():
        print(f"  {k}: {v}")
    if a.out_json:
        Path(a.out_json).write_text(json.dumps(SUMMARY, indent=2))
    if FAILS:
        print(f"\nPRE-FLIGHT FAILED ({len(FAILS)}):")
        for f in FAILS:
            print(f"  - {f}")
        sys.exit(1)
    print("\nPRE-FLIGHT PASSED")


if __name__ == "__main__":
    main()
