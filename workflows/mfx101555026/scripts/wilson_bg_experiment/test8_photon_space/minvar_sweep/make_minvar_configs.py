#!/usr/bin/env python3
"""TEST 8 obs_min_var sweep -- derive + verify the four Claude configs.

Derives each sweep config from the EXISTING Test 8 Claude config by replacing
exactly ONE line (`obs_min_var: 1.0` -> `obs_min_var: <value>`). Nothing else
is touched, so the dataset / split / model / optimizer / batch / gain /
photon_mode are inherited byte-for-byte.

Never overwrites: refuses if a target config already exists and differs.
Re-running is idempotent if the existing file is byte-identical.

Then verifies (text AND parsed-YAML) that every sweep config differs from the
reference in obs_min_var only, and that the Claude settings are as required.

Pure stdlib (+ PyYAML if available); runs on a login node with python3.6+.

Usage:
    python3 make_minvar_configs.py            # dry run: show what would be written + diff
    python3 make_minvar_configs.py --write    # write the 4 configs, then verify
    python3 make_minvar_configs.py --verify   # verify only (already written)
"""

import argparse
import difflib
import hashlib
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from minvar_common import (  # noqa: E402
    CONFIG_DIR,
    REF_CONFIG,
    SWEEP,
    config_path,
)

OBS_RE = re.compile(r"^(?P<pre>\s*obs_min_var:\s*)(?P<val>[^\s#]+)(?P<post>\s*(#.*)?)$")

REQUIRED = [
    (r"^\s*photon_mode:\s*claude_latent\s*$", "photon_mode: claude_latent"),
    (r"^\s*gain_source:\s*wavelength\s*$", "gain_source: wavelength"),
    (r"^\s*fixed_gain:\s*null\s*$", "fixed_gain: null"),
    (r"^\s*name:\s*monochromatic_wilson_test8_photon(\s|$)", "loss name"),
    (r"^\s*max_epochs:\s*2525(\s|$)", "max_epochs: 2525 (10,100 steps)"),
    (r"^\s*every_n_epochs:\s*25(\s|$)", "every_n_epochs: 25"),
    (r"^\s*batch_size:\s*2048\s*$", "batch_size: 2048"),
    (r"^\s*lr:\s*0\.001\s*$", "lr: 0.001"),
    (r"^\s*observation_likelihood:\s*normal\s*$", "observation_likelihood: normal"),
    (r"^\s*wilson_bg_init:\s*cctbx\s*$", "wilson_bg_init: cctbx"),
    (r"^\s*wilson_bg_trainable:\s*false\s*$", "wilson_bg_trainable: false"),
    (r"^\s*name:\s*foldednormal\s*$", "qi foldednormal"),
]


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def read_lines(path):
    with open(path) as f:
        return f.read().splitlines(True)


def derive(ref_lines, value_str):
    hits = [i for i, l in enumerate(ref_lines) if OBS_RE.match(l.rstrip("\n"))]
    if len(hits) != 1:
        sys.exit(
            "ERROR: expected exactly 1 obs_min_var line in reference, found %d"
            % len(hits)
        )
    i = hits[0]
    m = OBS_RE.match(ref_lines[i].rstrip("\n"))
    if float(m.group("val")) != 1.0:
        sys.exit("ERROR: reference obs_min_var is %r, expected 1.0" % m.group("val"))
    out = list(ref_lines)
    nl = "\n" if ref_lines[i].endswith("\n") else ""
    out[i] = m.group("pre") + value_str + m.group("post") + nl
    return out


def flatten(obj, prefix=""):
    out = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.update(flatten(v, "%s.%s" % (prefix, k) if prefix else str(k)))
    elif isinstance(obj, list):
        for j, v in enumerate(obj):
            out.update(flatten(v, "%s[%d]" % (prefix, j)))
    else:
        out[prefix] = obj
    return out


def verify(ref_path):
    ok = True
    ref_lines = read_lines(ref_path)
    ref_text = "".join(ref_lines)
    print("reference: %s\n  sha256 %s" % (ref_path, sha256(ref_path)))
    for pat, label in REQUIRED:
        n = len(re.findall(pat, ref_text, flags=re.M))
        flag = "PASS" if n >= 1 else "FAIL"
        ok &= n >= 1
        print("  [%s] reference has %s" % (flag, label))

    try:
        import yaml

        ref_yaml = flatten(yaml.safe_load(ref_text))
    except ImportError:
        yaml = None
        print(
            "  [warn] PyYAML not importable: semantic check skipped (text check still strict)"
        )

    for tag, val_str, val, _ in SWEEP:
        p = config_path(tag)
        print(
            "\n%s  (obs_min_var=%s, sd floor=%.3f photon)\n  %s"
            % (tag, val_str, val**0.5, p)
        )
        if not os.path.isfile(p):
            print("  [FAIL] missing")
            ok = False
            continue
        lines = read_lines(p)
        print("  sha256 %s" % sha256(p))
        diff = [
            l for l in difflib.unified_diff(ref_lines, lines, "reference", tag, n=0)
        ]
        changed = [
            l
            for l in diff
            if (l.startswith("+") or l.startswith("-"))
            and not l.startswith(("+++", "---"))
        ]
        for l in diff:
            sys.stdout.write("    " + l if l.endswith("\n") else "    " + l + "\n")
        if val == 1.0:
            good = len(changed) == 0
            print(
                "  [%s] byte-identical to reference (value 1.0)"
                % ("PASS" if good else "FAIL")
            )
        else:
            good = (
                len(changed) == 2
                and all("obs_min_var" in l for l in changed)
                and any(
                    l.startswith("+")
                    and OBS_RE.match(l[1:].rstrip("\n"))
                    and float(OBS_RE.match(l[1:].rstrip("\n")).group("val")) == val
                    for l in changed
                )
            )
            print(
                "  [%s] text diff == exactly the obs_min_var line -> %s"
                % ("PASS" if good else "FAIL", val_str)
            )
        ok &= good
        if yaml is not None:
            cur = flatten(yaml.safe_load("".join(lines)))
            keys = set(ref_yaml) | set(cur)
            d = sorted(
                k for k in keys if ref_yaml.get(k, "<absent>") != cur.get(k, "<absent>")
            )
            want = (
                []
                if val == 1.0
                else [k for k in d if k.split(".")[-1] == "obs_min_var"]
            )
            good = d == want and (
                val == 1.0 or (len(d) == 1 and float(cur[d[0]]) == val)
            )
            print(
                "  [%s] parsed YAML differs only in %s"
                % ("PASS" if good else "FAIL", d or "nothing")
            )
            ok &= good
    print("\nVERIFY: %s" % ("ALL PASSED" if ok else "FAILED"))
    return ok


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--write", action="store_true")
    g.add_argument("--verify", action="store_true")
    a = ap.parse_args()

    if not os.path.isfile(REF_CONFIG):
        sys.exit("ERROR: reference config not found: %s" % REF_CONFIG)
    ref_lines = read_lines(REF_CONFIG)

    if not a.verify:
        for tag, val_str, val, _ in SWEEP:
            p = config_path(tag)
            new = derive(ref_lines, val_str)
            if os.path.exists(p):
                if read_lines(p) == new:
                    print("exists, identical: %s" % p)
                    continue
                sys.exit("ERROR: %s exists and differs; refusing to overwrite" % p)
            if a.write:
                with open(p, "x") as f:  # 'x' = fail if it appeared meanwhile
                    f.writelines(new)
                print("wrote %s" % p)
            else:
                print("[dry-run] would write %s" % p)
                for l in difflib.unified_diff(ref_lines, new, "reference", tag, n=0):
                    sys.stdout.write("    " + l)
        if not a.write:
            print("\nDry run only. Re-run with --write.")
            return
    sys.exit(0 if verify(REF_CONFIG) else 1)


if __name__ == "__main__":
    main()
