#!/usr/bin/env python
"""TEST 9 -- select checkpoints by the epoch STORED INSIDE each checkpoint.

Never trusts the "epoch=NNNN.ckpt" filename (the full Test 8-Claude run had
filenames off by one and overwritten checkpoints; see run_test9.py).

For every <ckpt-dir>/*.ckpt except last.ckpt:
  - torch.load(map_location="cpu"); read ck["epoch"], ck["global_step"]
  - fatal if two files store the same epoch (ambiguous)
  - fatal if global_step != (epoch + 1) * steps_per_epoch (when given)
Then for each requested epoch E (true, 0-indexed):
  - fatal if no file stores E
  - create <link-dir>/epoch=EEEE.ckpt -> <that file> (relative symlink).
    integrator.predict labels outputs from the FILENAME, so predicting on
    these links labels every output with the TRUE epoch.
  - print the link path (one per line) on stdout, in the requested order.
Optional checks on the FINAL checkpoint (max stored epoch):
  - --expect-epochs: final stored epoch == expect_epochs - 1
  - --bg-artifact:   frozen B/G == cctbx artifact
  - hyper_parameters (if recorded) contain the Test 9 / Photon-latent settings
Writes --summary-json. Diagnostics go to stderr. Never modifies or moves
the original checkpoints. Existing links are accepted only if they already
point at the same file.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


def log(*a) -> None:
    print(*a, file=sys.stderr, flush=True)


def find(o, key):
    if isinstance(o, dict):
        for k, v in o.items():
            if k == key:
                yield v
            yield from find(v, key)
    elif isinstance(o, (list, tuple)):
        for v in o:
            yield from find(v, key)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--link-dir", required=True)
    ap.add_argument("--epochs", type=int, nargs="+", required=True)
    ap.add_argument("--steps-per-epoch", type=int, default=None)
    ap.add_argument("--expect-epochs", type=int, default=None)
    ap.add_argument("--bg-artifact", default=None)
    ap.add_argument("--summary-json", default=None)
    a = ap.parse_args()

    import numpy as np
    import torch
    import torch.nn.functional as F

    ckpt_dir = Path(a.ckpt_dir)
    files = sorted(
        p
        for p in ckpt_dir.glob("*.ckpt")
        if p.name != "last.ckpt" and not p.is_symlink()
    )
    if not files:
        raise SystemExit(f"no checkpoints in {ckpt_dir}")

    by_epoch: dict[int, Path] = {}
    rec = {}
    name_mismatch = []
    for p in files:
        ck = torch.load(p, map_location="cpu", weights_only=False)
        ep, gs = int(ck["epoch"]), int(ck["global_step"])
        exp_gs = None if a.steps_per_epoch is None else (ep + 1) * a.steps_per_epoch
        flag = "" if p.name == f"epoch={ep:04d}.ckpt" else "  <-- FILENAME != stored epoch"
        if flag:
            name_mismatch.append(p.name)
        log(f"  {p.name}: stored epoch={ep} global_step={gs}"
            + (f" (expect {exp_gs})" if exp_gs is not None else "") + flag)
        if ep in by_epoch:
            raise SystemExit(
                f"stored epoch {ep} appears in both {by_epoch[ep].name} and {p.name}"
            )
        if exp_gs is not None and gs != exp_gs:
            raise SystemExit(f"{p.name}: global_step {gs} != {exp_gs}")
        by_epoch[ep] = p
        rec[p.name] = {"stored_epoch": ep, "global_step": gs}
        del ck

    final_ep = max(by_epoch)
    log(f"  stored epochs present: {sorted(by_epoch)}  (final = {final_ep})")
    if a.expect_epochs is not None and final_ep != a.expect_epochs - 1:
        raise SystemExit(
            f"final stored epoch {final_ep} != expect_epochs-1 = {a.expect_epochs - 1}"
        )

    # final-checkpoint checks
    final = torch.load(by_epoch[final_ep], map_location="cpu", weights_only=False)
    hp = dict(final.get("hyper_parameters", {}) or {})
    for key, want in (
        ("obs_min_var", 1.0),
        ("photon_mode", "claude_latent"),
        ("gain_source", "wavelength"),
    ):
        vals = {str(v) for v in find(hp, key)}
        log(f"  final ckpt hparams {key}: {sorted(vals) or 'not recorded'}")
        if vals and vals != {str(want)}:
            raise SystemExit(f"hparam {key}={vals} != {want}")
    sd = final["state_dict"]
    qi_keys = sorted(k for k in sd if ".qi." in f".{k}." or k.startswith("surrogates.qi."))
    log(f"  final ckpt qi params: {qi_keys}")
    bg = {}
    if a.bg_artifact:
        art = np.load(a.bg_artifact, allow_pickle=True).item()
        kB = [k for k in sd if k.endswith("raw_B_by_image.weight")][0]
        kG = [k for k in sd if k.endswith("raw_G_by_image.weight")][0]
        B = F.softplus(sd[kB].squeeze(-1).double()).numpy()
        G = F.softplus(sd[kG].squeeze(-1).double()).numpy()
        dB = float(np.abs(B - art["B_array"]).max())
        dG = float(np.abs(G - art["G_array"]).max())
        log(f"  n_images={len(B)}  max|dB|={dB:.2e}  max|dG|={dG:.2e}")
        if len(B) != len(art["B_array"]):
            raise SystemExit("B/G length mismatch")
        if not (dB < 1e-3 and dG < 1e-3 * max(1.0, float(np.abs(art["G_array"]).max()))):
            raise SystemExit("B/G moved during training (should be frozen)")
        bg = {"n_images": int(len(B)), "max_abs_dB": dB, "max_abs_dG": dG}
    del final

    link_dir = Path(a.link_dir)
    link_dir.mkdir(parents=True, exist_ok=True)
    out = []
    for e in a.epochs:
        if e not in by_epoch:
            raise SystemExit(
                f"requested true epoch {e} not stored in any checkpoint "
                f"(present: {sorted(by_epoch)})"
            )
        target = by_epoch[e].resolve()
        link = link_dir / f"epoch={e:04d}.ckpt"
        if link.exists() or link.is_symlink():
            if link.resolve() != target:
                raise SystemExit(f"{link} exists and points elsewhere")
        else:
            os.symlink(os.path.relpath(target, link_dir), link)
        log(f"  true epoch {e}: {link.name} -> {by_epoch[e].name}")
        out.append(str(link))

    if a.summary_json:
        Path(a.summary_json).write_text(json.dumps({
            "checkpoints": rec,
            "final_stored_epoch": final_ep,
            "optimizer_steps_final": rec[by_epoch[final_ep].name]["global_step"],
            "steps_per_epoch": a.steps_per_epoch,
            "filename_mismatches": name_mismatch,
            "selected": {str(e): str(by_epoch[e]) for e in a.epochs},
            "links": out,
            "bg_frozen": bg,
        }, indent=2))
    print("\n".join(out))


if __name__ == "__main__":
    main()
