#!/usr/bin/env python3
"""READ-ONLY: check that every file listed in the env's conda-meta/*.json exists.
Usage: python3 env_integrity_check.py <env_prefix> <out_json>"""
import glob, json, os, sys
prefix, out = sys.argv[1], sys.argv[2]
res = {}
for m in sorted(glob.glob(os.path.join(prefix, "conda-meta", "*.json"))):
    try:
        meta = json.load(open(m))
    except Exception as e:
        res[os.path.basename(m)] = {"error": repr(e)}
        continue
    files = meta.get("files", [])
    miss = [f for f in files if not os.path.lexists(os.path.join(prefix, f))]
    if miss:
        res[meta.get("name", m)] = {"version": meta.get("version"), "n_files": len(files),
                                    "n_missing": len(miss), "missing_sample": miss[:15]}
# pip-installed packages (RECORD files)
for rec in glob.glob(os.path.join(prefix, "lib/python3*/site-packages/*.dist-info/RECORD")):
    sp = os.path.dirname(os.path.dirname(rec))
    miss = []
    n = 0
    for line in open(rec):
        p = line.split(",")[0]
        if not p or p.endswith(".pyc") or "__pycache__" in p:
            continue
        n += 1
        if not os.path.lexists(os.path.normpath(os.path.join(sp, p))):
            miss.append(p)
    if miss:
        res["pip:" + os.path.basename(os.path.dirname(rec))] = {"n_files": n, "n_missing": len(miss),
                                                              "missing_sample": miss[:15]}
json.dump(res, open(out, "w"), indent=1)
print(json.dumps({k: (v.get("n_missing"), v.get("n_files")) for k, v in res.items()}, indent=0))
