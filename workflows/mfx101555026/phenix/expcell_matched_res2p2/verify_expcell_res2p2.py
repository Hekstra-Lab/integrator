#!/usr/bin/env python3
"""
verify_expcell_res2p2.py -- READ-ONLY checks for the matched-cell 2.2 A
Phenix refinements of masked Test 8 and Test 9. Writes nothing.

Checks
  * every input exists; md5 of every input and of the new .eff/.sbatch files
  * MTZ columns / types / cell / space group / reflection counts / resolution
  * Test 8 _all.mtz Iobs HKL list == shared FreeR HKL list (EXACT: same set,
    no duplicates, same anomalous flag; order reported separately)
  * same check for the Test 9 Iobs file used by the matched-cell config
  * reflection and free counts at d >= 2.2 A
  * new .eff files: phil syntax, every file= path exists, label names exist
    in the referenced MTZ with the right array type, high_resolution = 2.2,
    output prefix inside the NEW output dir, no setting that conflicts with
    refine_common_expcell.eff
  * new output dirs do NOT exist; the existing Test 9 2.0 A result does

Run with any cctbx python, e.g. on sdfiana:
  source /sdf/group/lcls/ds/tools/cctbx/psana2_setup.sh
  PYTHONNOUSERSITE=1 dials.python verify_expcell_res2p2.py            # both
  PYTHONNOUSERSITE=1 dials.python verify_expcell_res2p2.py --dataset test8
The sbatch files call it with --preflight (phenix.python) before refining.
Exit status 0 = all checks passed, 1 = at least one FAIL.
"""

import argparse
import hashlib
import os
import re
import sys

from cctbx.array_family import flex
from iotbx import mtz
import iotbx.phil

BASE = "/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx"
PROP = f"{BASE}/phenix/proposal_expcell_matched"
HERE = os.path.dirname(os.path.abspath(__file__))

EXP_CELL = (54.4177, 87.7088, 142.0361, 90.0, 90.0, 90.0)
SG = "P 21 21 21"
D_MIN = 2.2

SHARED_FREE = f"{PROP}/inputs/claude_minvar1_dmin2_expcell_sharedfree.mtz"
MODEL = f"{PROP}/inputs/dark_final_expcell_fracscaled.pdb"
COMMON_EFF = f"{PROP}/refine_common_expcell.eff"
T9_EFF_2P0 = f"{PROP}/refine_test9_normal_qi_p13defect8_expcell.eff"
T9_RESULT_2P0 = f"{BASE}/phenix_results/expcell_matched_test9_normal_qi_p13defect8_dmin2"

DATASETS = {
    "test8": dict(
        iobs_mtz=f"{BASE}/dmin_2_SQRT_full_test8_claude_minvar1_p13defect8_merge/"
        "PREDICTED_merge_sqrt_full_test8_claude_minvar1_p13defect8_dmin2_all.mtz",
        eff=f"{HERE}/refine_test8_claude_minvar1_p13defect8_expcell_res2p2.eff",
        sbatch=f"{HERE}/phenix_expcell_matched_test8_claude_minvar1_p13defect8_res2p2.sbatch",
        out=f"{BASE}/phenix_results/expcell_matched_test8_claude_minvar1_p13defect8_dmin2_res2p2",
    ),
    "test9": dict(
        iobs_mtz=f"{BASE}/dmin_2_SQRT_full_test9_normal_qi_p13defect8_merge/"
        "PREDICTED_merge_sqrt_full_test9_normal_qi_p13defect8_dmin2_with_rfree.mtz",
        iobs_mtz_all=f"{BASE}/dmin_2_SQRT_full_test9_normal_qi_p13defect8_merge/"
        "PREDICTED_merge_sqrt_full_test9_normal_qi_p13defect8_dmin2_all.mtz",
        eff=f"{HERE}/refine_test9_normal_qi_p13defect8_expcell_res2p2.eff",
        sbatch=f"{HERE}/phenix_expcell_matched_test9_normal_qi_p13defect8_res2p2.sbatch",
        out=f"{BASE}/phenix_results/expcell_matched_test9_normal_qi_p13defect8_dmin2_res2p2",
    ),
}

# --variant exactid: the reruns after the write-back reflection-ID fix
# (exact int64 IDs). Same checks, NEW inputs/outputs; both tests read Iobs
# from the merge's _all.mtz.
_EX = "_p13defect8_exactid"
DATASETS_EXACTID = {
    "test8": dict(
        iobs_mtz=f"{BASE}/dmin_2_SQRT_full_test8_claude_minvar1{_EX}_merge/"
        f"PREDICTED_merge_sqrt_full_test8_claude_minvar1{_EX}_dmin2_all.mtz",
        eff=f"{HERE}/refine_test8_claude_minvar1{_EX}_expcell_res2p2.eff",
        sbatch=f"{HERE}/phenix_expcell_matched_test8_claude_minvar1{_EX}_res2p2.sbatch",
        out=f"{BASE}/phenix_results/expcell_matched_test8_claude_minvar1{_EX}_dmin2_res2p2",
    ),
    "test9": dict(
        iobs_mtz=f"{BASE}/dmin_2_SQRT_full_test9_normal_qi{_EX}_merge/"
        f"PREDICTED_merge_sqrt_full_test9_normal_qi{_EX}_dmin2_all.mtz",
        iobs_mtz_all=f"{BASE}/dmin_2_SQRT_full_test9_normal_qi{_EX}_merge/"
        f"PREDICTED_merge_sqrt_full_test9_normal_qi{_EX}_dmin2_all.mtz",
        eff=f"{HERE}/refine_test9_normal_qi{_EX}_expcell_res2p2.eff",
        sbatch=f"{HERE}/phenix_expcell_matched_test9_normal_qi{_EX}_res2p2.sbatch",
        out=f"{BASE}/phenix_results/expcell_matched_test9_normal_qi{_EX}_dmin2_res2p2",
    ),
}

FAILS, WARNS = [], []


def ok(msg):
    print(f"  OK    {msg}")


def fail(msg):
    FAILS.append(msg)
    print(f"  FAIL  {msg}")


def warn(msg):
    WARNS.append(msg)
    print(f"  WARN  {msg}")


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def need_file(path, what):
    if os.path.isfile(path):
        ok(f"{what}: {path}  md5 {md5(path)}  {os.path.getsize(path):,} B")
        return True
    fail(f"{what} missing: {path}")
    return False


def get_array(path, label_string):
    for a in mtz.object(path).as_miller_arrays():
        if a.info().label_string() == label_string:
            return a
    return None


def describe_mtz(path):
    m = mtz.object(path)
    cols = [(c.label(), c.type()) for c in m.columns()]
    print(f"    columns : {', '.join(f'{l}({t})' for l, t in cols)}")
    for x in m.crystals():
        print(
            f"    crystal : {x.name():<12} cell {tuple(round(v, 4) for v in x.unit_cell().parameters())}"
        )
    print(
        f"    sg      : {m.space_group().type().lookup_symbol()}   n_refl {m.n_reflections():,}   "
        f"d {m.max_min_resolution()[0]:.2f}-{m.max_min_resolution()[1]:.3f} A"
    )
    return m, dict(cols)


def check_cell(m, path):
    sg = m.space_group().type().lookup_symbol()
    (ok if sg == SG else fail)(f"space group {sg} ({os.path.basename(path)})")
    for x in m.crystals():
        if x.name() == "HKL_base":
            continue
        dev = max(abs(a - b) for a, b in zip(x.unit_cell().parameters(), EXP_CELL))
        msg = f"cell of crystal {x.name()} within {dev:.4f} A/deg of experimental cell"
        (ok if dev < 0.01 else warn)(msg)


def compare_hkl(iobs, free, tag):
    """EXACT HKL-list comparison. Returns True only if identical sets."""
    good = True
    for name, a in (("Iobs", iobs), ("FreeR", free)):
        if not a.is_unique_set_under_symmetry():
            fail(f"{tag}: {name} has duplicate indices under symmetry")
            good = False
    if iobs.anomalous_flag() != free.anomalous_flag():
        fail(
            f"{tag}: anomalous flag differs (Iobs {iobs.anomalous_flag()}, FreeR {free.anomalous_flag()})"
        )
        good = False
    si, sf = set(iobs.indices()), set(free.indices())
    only_i, only_f = len(si - sf), len(sf - si)
    print(
        f"    {tag}: Iobs {iobs.size():,}  FreeR {free.size():,}  common {len(si & sf):,}  "
        f"only-Iobs {only_i:,}  only-FreeR {only_f:,}"
    )
    if only_i or only_f:
        fail(f"{tag}: HKL lists differ (only-Iobs {only_i}, only-FreeR {only_f})")
        good = False
        lone = sorted(si - sf)[:5] + sorted(sf - si)[:5]
        print(f"    first lone hkl: {lone}")
    else:
        ok(f"{tag}: HKL sets identical ({len(si):,})")
    # asu-mapped comparison (guards against a different asu convention)
    sa = set(iobs.map_to_asu().indices())
    sb = set(free.map_to_asu().indices())
    if sa != sb:
        fail(f"{tag}: HKL sets differ after map_to_asu ({len(sa ^ sb)} symmetric diff)")
        good = False
    same_order = list(iobs.indices()) == list(free.indices())
    print(f"    {tag}: same row order: {same_order} (informational; phenix matches by hkl)")
    return good


def count_flags(free, d_min=None):
    f = free if d_min is None else free.resolution_filter(d_min=d_min)
    vals = {}
    for v in f.data():
        vals[v] = vals.get(v, 0) + 1
    return f.size(), vals.get(1, 0), dict(sorted(vals.items()))


def data_sanity(iobs, tag):
    import math

    I, S = iobs.data(), iobs.sigmas()
    n_nan = sum(1 for v in I if math.isnan(v)) + sum(1 for v in S if math.isnan(v))
    n_sig = sum(1 for v in S if not v > 0)
    n_neg = sum(1 for v in I if v < 0)
    print(
        f"    {tag}: obs type {iobs.observation_type()}  NaN {n_nan}  sigma<=0 {n_sig}  "
        f"I<0 {n_neg} ({100 * n_neg / max(1, iobs.size()):.2f} %)"
    )
    if n_nan or n_sig:
        fail(f"{tag}: {n_nan} NaN / {n_sig} non-positive sigmas")
    if not iobs.is_xray_intensity_array():
        fail(f"{tag}: Iobs is not labelled as an X-ray intensity array")


def check_eff(ds, cfg):
    path = cfg["eff"]
    print(f"\n  .eff {path}")
    try:
        scope = iotbx.phil.parse(file_name=path)
        ok("phil syntax parses")
    except Exception as e:  # noqa: BLE001
        fail(f"phil parse error in {path}: {e}")
        return
    text = open(path).read()
    defs = {}
    for d in scope.all_definitions():
        defs.setdefault(d.path, []).append(" ".join(w.value for w in d.object.words))
    for k, v in defs.items():
        print(f"    {k} = {v}")

    # file paths exist
    for p in re.findall(r'(?:file|default_miller_array)\s*=\s*"([^"]+)"', text):
        (ok if os.path.isfile(p) else fail)(f"path exists: {p}")

    # labels: each miller_array block -> file + label + type
    blocks = re.findall(r"miller_array\s*\{(.*?)user_selected_labels", text, flags=re.S)
    if len(blocks) != 2:
        fail(f"expected 2 miller_array blocks, found {len(blocks)}")
    for blk in blocks:
        f = re.search(r'file\s*=\s*"([^"]+)"', blk).group(1)
        lab = re.search(r'name\s*=\s*"([^"]+)"', blk).group(1)
        typ = re.search(r"\*(\w+)", blk).group(1)
        a = get_array(f, lab) if os.path.isfile(f) else None
        if a is None:
            fail(f"label {lab} not found in {f}")
            continue
        is_int = isinstance(a.data(), flex.int)
        exp_ok = (typ == "intensity" and a.is_xray_intensity_array()) or (
            typ == "integer" and lab == "FreeR_flag" and is_int
        )
        real = "intensity" if a.is_xray_intensity_array() else ("integer" if is_int else "other")
        (ok if exp_ok else fail)(f"label {lab} ({typ}) in {os.path.basename(f)} [found {real}]")
        if lab == "FreeR_flag" and os.path.abspath(f) != SHARED_FREE:
            fail(f"FreeR_flag is not read from the shared FreeR MTZ: {f}")
        if lab == "Iobs,SIGIobs" and os.path.abspath(f) != cfg["iobs_mtz"]:
            fail(f"Iobs read from {f}, expected {cfg['iobs_mtz']}")

    hr = defs.get("data_manager.fmodel.xray_data.high_resolution", [])
    (ok if hr == ["2.2"] else fail)(f"data_manager.fmodel.xray_data.high_resolution = {hr}")
    pref = defs.get("output.prefix", [""])[0].strip('"')
    (ok if os.path.dirname(pref) == cfg["out"] else fail)(f"output.prefix under new dir: {pref}")

    # conflicts with the common file (single-valued settings defined in both)
    if os.path.isfile(COMMON_EFF):
        cscope = iotbx.phil.parse(file_name=COMMON_EFF)
        cpaths = {d.path for d in cscope.all_definitions()}
        multi_ok = {"data_manager.miller_array.file", "data_manager.miller_array.labels.name",
                    "data_manager.miller_array.labels.array_type",
                    "data_manager.miller_array.user_selected_labels"}
        clash = sorted((cpaths & set(defs)) - multi_ok)
        (ok if not clash else fail)(f"no setting defined in both common and {ds} .eff {clash or ''}")
        for forbidden in ("refinement.crystal_symmetry.unit_cell", "data_manager.model.file",
                          "data_manager.fmodel.xray_data.french_wilson_scale",
                          "refinement.main.number_of_macro_cycles", "refinement.refine.strategy"):
            (ok if forbidden not in defs else fail)(
                f"{forbidden} not overridden by {ds} .eff (inherited from common)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["test8", "test9", "all"], default="all")
    ap.add_argument("--preflight", action="store_true",
                    help="used by the sbatch: also require the output dir to be absent")
    ap.add_argument("--variant", choices=["original", "exactid"], default="original",
                    help="exactid = reruns after the write-back reflection-ID fix")
    args = ap.parse_args()
    if args.variant == "exactid":
        DATASETS.clear()
        DATASETS.update(DATASETS_EXACTID)
    sel = list(DATASETS) if args.dataset == "all" else [args.dataset]

    print("=" * 78)
    print(f"verify_expcell_res2p2.py   datasets={sel}   (read-only)")
    print("=" * 78)

    print("\n[1] shared inputs")
    need_file(COMMON_EFF, "common .eff")
    need_file(MODEL, "model")
    have_free = need_file(SHARED_FREE, "shared FreeR MTZ")
    need_file(T9_EFF_2P0, "existing Test 9 matched-cell .eff (2.0 A, reference)")
    if os.path.isfile(MODEL):
        cryst1 = [l for l in open(MODEL) if l.startswith("CRYST1")]
        print(f"    model {cryst1[0].rstrip() if cryst1 else 'NO CRYST1'}")
        n_atoms = sum(1 for l in open(MODEL) if l.startswith(("ATOM", "HETATM")))
        print(f"    model atoms {n_atoms:,}")
    free = None
    if have_free:
        m, _ = describe_mtz(SHARED_FREE)
        check_cell(m, SHARED_FREE)
        free = get_array(SHARED_FREE, "FreeR_flag")
        if free is None:
            fail("FreeR_flag column not found in shared FreeR MTZ")
        else:
            n, nf, vals = count_flags(free)
            n2, nf2, _ = count_flags(free, D_MIN)
            print(f"    FreeR: all {n:,} refl, {nf:,} free (flag==1), values {vals}")
            print(f"    FreeR: d>={D_MIN} {n2:,} refl, {nf2:,} free ({100 * nf2 / max(1, n2):.2f} %)")

    print(f"\n[2] existing Test 9 2.0 A matched-cell result (must stay untouched)")
    if os.path.isdir(T9_RESULT_2P0):
        ok(f"exists: {T9_RESULT_2P0}")
        for f in sorted(os.listdir(T9_RESULT_2P0)):
            p = os.path.join(T9_RESULT_2P0, f)
            if os.path.isfile(p):
                print(f"    {f:<28} {os.path.getsize(p):>10,} B  md5 {md5(p)}")
        eff = os.path.join(T9_RESULT_2P0, "2026_refine_001.eff")
        if os.path.isfile(eff):
            t = open(eff).read()
            for key in ("french_wilson_scale", "unit_cell", "high_resolution",
                        "number_of_macro_cycles", "set_b_iso"):
                vals = re.findall(rf"^\s*{key}\s*=\s*(.+)$", t, flags=re.M)
                print(f"    effective {key}: {vals[:3]}")
            for f in re.findall(r'^\s*file\s*=\s*"([^"]+)"', t, flags=re.M):
                print(f"    effective file: {f}")
    else:
        warn(f"existing Test 9 matched result not found: {T9_RESULT_2P0}")

    iobs_sets = {}
    for ds in sel:
        cfg = DATASETS[ds]
        print(f"\n[3:{ds}] Iobs MTZ")
        if not need_file(cfg["iobs_mtz"], f"{ds} Iobs MTZ"):
            continue
        m, cols = describe_mtz(cfg["iobs_mtz"])
        check_cell(m, cfg["iobs_mtz"])
        for lab, typ in (("Iobs", "J"), ("SIGIobs", "Q")):
            (ok if cols.get(lab) == typ else fail)(f"column {lab} type {cols.get(lab)} (want {typ})")
        iobs = get_array(cfg["iobs_mtz"], "Iobs,SIGIobs")
        if iobs is None:
            fail(f"{ds}: Iobs,SIGIobs array not found")
            continue
        data_sanity(iobs, ds)
        iobs_sets[ds] = set(iobs.indices())
        if free is not None:
            match = compare_hkl(iobs, free, ds)
            n2 = iobs.resolution_filter(d_min=D_MIN).size()
            common = free.common_set(iobs.resolution_filter(d_min=D_MIN))
            _, nf2, _ = count_flags(common)
            print(f"    {ds}: d>={D_MIN}: {n2:,} Iobs refl, {nf2:,} with FreeR_flag==1")
            if ds == "test8":
                print(f"    ==> Test 8 HKL list {'MATCHES' if match else 'DOES NOT MATCH'} the shared FreeR MTZ")
        if ds == "test9" and os.path.isfile(cfg["iobs_mtz_all"]):
            a_all = get_array(cfg["iobs_mtz_all"], "Iobs,SIGIobs")
            if a_all is None:
                warn("test9: Iobs,SIGIobs not found in _all.mtz")
            else:
                x, y = iobs.common_sets(a_all)
                same = (x.size() == iobs.size() == a_all.size()
                        and flex.max(flex.abs(x.data() - y.data())) == 0
                        and flex.max(flex.abs(x.sigmas() - y.sigmas())) == 0)
                (ok if same else warn)(
                    f"test9: Iobs/SIGIobs in _with_rfree.mtz identical to _all.mtz: {same}")

        print(f"\n[4:{ds}] new config")
        if need_file(cfg["eff"], f"{ds} .eff"):
            check_eff(ds, cfg)
        need_file(cfg["sbatch"], f"{ds} sbatch")
        if os.path.exists(cfg["out"]):
            fail(f"output dir already exists (would refuse to run): {cfg['out']}")
        else:
            ok(f"output dir clear: {cfg['out']}")

    if {"test8", "test9"} <= set(iobs_sets):
        a, b = iobs_sets["test8"], iobs_sets["test9"]
        (ok if a == b else warn)(
            f"Test 8 and Test 9 Iobs HKL sets identical: {a == b} "
            f"(only-T8 {len(a - b)}, only-T9 {len(b - a)})")

    print("\n" + "=" * 78)
    print(f"RESULT: {len(FAILS)} FAIL, {len(WARNS)} WARN")
    for f in FAILS:
        print(f"  FAIL  {f}")
    for w in WARNS:
        print(f"  WARN  {w}")
    print("=" * 78)
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
