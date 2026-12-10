"""SQLite database of the shoebox datasets and the chain each came from: sim run, noise run, integration run.

The registry `docs/datasets.yaml` (committed) holds what no file records;
`build` reads it plus every manifest it names -- `manifest*.json` of a sim
or noise run, the integrated MTZ of an integration run, `dataset.yaml` and
the `counts.npy` header of a dataset, and the tracked configs whose
`data_dir` is a dataset path -- and upserts the lot. Rows are keyed by
name, so a rebuild updates in place and the database can always be
regenerated from the registry and the files; it is never edited by hand.

Tables (foreign keys enforced): sim_runs, noise_runs, integration_runs,
datasets, dataset_configs; view `lineage` joins a dataset to its whole chain.

Training runs and what was measured on them come from a second registry,
`docs/runs.yaml`: one entry per run directory, naming its dataset. `build`
reads each run's `config_log.yaml` (integrator, profile surrogate, loss), its
checkpoints, and every scored checkpoint it can find -- for a mono run the
`epoch_*/dials/phenix_out` under `predictions_dir` (export `posterior`) and
under `predictions_dir/rb` (export `rb`), for any run the `scorings` the entry
lists -- and parses R-work, R-free and the anomalous peaks with
`integrator.utils.metrics`. Tables training_runs, scorings, peaks; view
`results` gives one row per scored checkpoint with the three iodine sites.
The file lives on lab storage, which is not purged; rollback journalling,
since SQLite's WAL mode needs shared memory that network filesystems lack.

    python scripts/datasets_db.py build                  # on the cluster, after git pull
    python scripts/datasets_db.py query "SELECT name, n_reflections, integer_valued FROM datasets"
    python scripts/datasets_db.py query "SELECT * FROM lineage WHERE dataset = 'mos010_pc_all_25'"
    python scripts/datasets_db.py schema
    python scripts/datasets_db.py query "SELECT * FROM results WHERE dataset = 'hewl_9b7c_f720' AND epoch = 49"
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sqlite3
import subprocess
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB = "/n/lab_storage/hekstra_lab/people/aldama/integrator_data/datasets.sqlite"

SCHEMA = """
CREATE TABLE IF NOT EXISTS sim_runs (
  id INTEGER PRIMARY KEY, name TEXT UNIQUE NOT NULL, dir TEXT NOT NULL, simulator TEXT,
  command TEXT, mos_spread REAL, en_steps INTEGER, mos_doms INTEGER, xtal_size REAL, numimg INTEGER,
  total_deg REAL, nabc TEXT, spec_file TEXT, extra_args TEXT, commits TEXT, manifest TEXT, ingested_at TEXT);
CREATE TABLE IF NOT EXISTS noise_runs (
  id INTEGER PRIMARY KEY, name TEXT UNIQUE NOT NULL, sim_run_id INTEGER REFERENCES sim_runs(id),
  dir TEXT NOT NULL, tool TEXT, gain REAL, readout REAL, calib REAL, psf_mm REAL, adc REAL, seeds TEXT,
  detector TEXT, tool_version TEXT, manifest TEXT, ingested_at TEXT);
CREATE TABLE IF NOT EXISTS integration_runs (
  id INTEGER PRIMARY KEY, name TEXT UNIQUE NOT NULL, noise_run_id INTEGER REFERENCES noise_runs(id),
  dir TEXT NOT NULL, software TEXT, version TEXT, prediction TEXT, mtz TEXT,
  n_reflections INTEGER, n_images INTEGER, ingested_at TEXT);
CREATE TABLE IF NOT EXISTS datasets (
  id INTEGER PRIMARY KEY, name TEXT UNIQUE NOT NULL, path TEXT UNIQUE NOT NULL,
  kind TEXT CHECK (kind IN ('simulated', 'real')), integration_run_id INTEGER REFERENCES integration_runs(id),
  images TEXT, cut_by TEXT, status TEXT, mode TEXT CHECK (mode IN ('poly', 'mono') OR mode IS NULL),
  n_reflections INTEGER, box_h INTEGER, box_w INTEGER, box_d INTEGER, counts_dtype TEXT,
  integer_valued INTEGER, nonint_fraction REAL, counts_bytes INTEGER, raw_mean REAL, raw_var REAL,
  space_group TEXT, cell_a REAL, cell_b REAL, cell_c REAL, cell_alpha REAL, cell_beta REAL, cell_gamma REAL,
  beam_x REAL, beam_y REAL, lambda_min REAL, lambda_max REAL, physics_source TEXT, ingested_at TEXT);
CREATE TABLE IF NOT EXISTS dataset_configs (
  dataset_id INTEGER NOT NULL REFERENCES datasets(id) ON DELETE CASCADE, config TEXT NOT NULL,
  PRIMARY KEY (dataset_id, config));
CREATE TABLE IF NOT EXISTS training_runs (
  id INTEGER PRIMARY KEY, name TEXT UNIQUE NOT NULL, dataset_id INTEGER REFERENCES datasets(id),
  run_dir TEXT NOT NULL, config TEXT, integrator TEXT, profile TEXT, loss TEXT, likelihood TEXT,
  last_epoch INTEGER, n_checkpoints INTEGER, checkpoint_dir TEXT, predictions_dir TEXT, note TEXT, ingested_at TEXT);
CREATE TABLE IF NOT EXISTS scorings (
  id INTEGER PRIMARY KEY, run_id INTEGER NOT NULL REFERENCES training_runs(id) ON DELETE CASCADE,
  epoch INTEGER NOT NULL, export TEXT NOT NULL, chain TEXT NOT NULL, dir TEXT NOT NULL,
  r_work REAL, r_free REAL, peak_method TEXT, ingested_at TEXT, UNIQUE (run_id, epoch, export, chain));
CREATE TABLE IF NOT EXISTS peaks (
  scoring_id INTEGER NOT NULL REFERENCES scorings(id) ON DELETE CASCADE, site TEXT NOT NULL, peakz REAL,
  PRIMARY KEY (scoring_id, site));
CREATE TABLE IF NOT EXISTS dataset_references (
  dataset_id INTEGER NOT NULL REFERENCES datasets(id) ON DELETE CASCADE, as_name TEXT NOT NULL,
  ref_dir TEXT NOT NULL, src TEXT NOT NULL, what TEXT, bytes INTEGER, copied_at TEXT,
  PRIMARY KEY (dataset_id, as_name));
CREATE VIEW IF NOT EXISTS results AS
  SELECT r.name AS run, d.name AS dataset, r.integrator, r.profile, s.epoch, s.export, s.chain,
         s.r_work, s.r_free,
         MAX(CASE WHEN p.site = 'IOD 204' THEN p.peakz END) AS iod204,
         MAX(CASE WHEN p.site = 'IOD 206' THEN p.peakz END) AS iod206,
         MAX(CASE WHEN p.site = 'IOD 205' THEN p.peakz END) AS iod205,
         s.peak_method, s.dir
  FROM scorings s JOIN training_runs r ON s.run_id = r.id
  LEFT JOIN datasets d ON r.dataset_id = d.id
  LEFT JOIN peaks p ON p.scoring_id = s.id
  GROUP BY s.id;
CREATE VIEW IF NOT EXISTS lineage AS
  SELECT d.name AS dataset, d.kind, d.mode, d.n_reflections, d.box_h || 'x' || d.box_w AS box,
         d.integer_valued, i.name AS integration_run, i.software, i.version, i.prediction,
         n.name AS noise_run, n.tool AS noise_tool, n.gain, n.readout, n.calib, n.psf_mm, n.detector,
         s.name AS sim_run, s.simulator, s.mos_spread, s.en_steps, s.mos_doms, s.xtal_size, s.spec_file, d.path
  FROM datasets d
  LEFT JOIN integration_runs i ON d.integration_run_id = i.id
  LEFT JOIN noise_runs n ON i.noise_run_id = n.id
  LEFT JOIN sim_runs s ON n.sim_run_id = s.id;
"""


def connect(path: str) -> sqlite3.Connection:
    con = sqlite3.connect(path)
    con.execute("PRAGMA foreign_keys = ON")
    con.execute("PRAGMA journal_mode = DELETE")
    con.executescript(SCHEMA)
    # columns added after a database was first built: CREATE TABLE IF NOT EXISTS does not add them
    have = {r[1] for r in con.execute("PRAGMA table_info(datasets)")}
    if "note" not in have:
        con.execute("ALTER TABLE datasets ADD COLUMN note TEXT")
    return con


def upsert(con, table: str, row: dict) -> int:
    cols = list(row)
    sql = (f"INSERT INTO {table} ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))}) "
           f"ON CONFLICT(name) DO UPDATE SET {', '.join(f'{c} = excluded.{c}' for c in cols if c != 'name')}")
    con.execute(sql, [row[c] for c in cols])
    return con.execute(f"SELECT id FROM {table} WHERE name = ?", (row["name"],)).fetchone()[0]


def ref(con, table: str, name: str | None):
    if not name:
        return None
    r = con.execute(f"SELECT id FROM {table} WHERE name = ?", (name,)).fetchone()
    if r is None:
        raise SystemExit(f"registry refers to {table} '{name}', which is not defined above it")
    return r[0]


def manifest(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def dataset_fields(p: Path, rng) -> dict:
    spec_path = p / "dataset.yaml"
    if not spec_path.exists():  # clear what an earlier build recorded, so a purged dataset shows no stale numbers
        keep = {"id", "name", "path", "kind", "integration_run_id", "images", "cut_by", "ingested_at", "status", "note"}
        cols = [ln.split()[0] for ln in SCHEMA.split("CREATE TABLE IF NOT EXISTS datasets (")[1].split(");")[0]
                .replace("\n", " ").split(",")]
        return {c: None for c in cols if c and c not in keep and c.isidentifier()} | dict(status="missing dataset.yaml")
    spec = yaml.safe_load(spec_path.read_text())
    g, cr = spec.get("geometry", {}), spec.get("crystal", {}) or {}
    st = (spec.get("stats", {}) or {}).get("raw") or [None, None]
    counts = p / (spec.get("files", {}) or {}).get("counts", "counts.npy")
    c = np.load(counts, mmap_mode="r")
    if np.issubdtype(c.dtype, np.integer):
        frac = 0.0
    else:
        idx = np.sort(rng.choice(c.shape[0], size=min(2000, c.shape[0]), replace=False))
        v = np.asarray(c[idx], dtype=np.float64)
        frac = float(np.mean(v[np.isfinite(v)] % 1 != 0))
    cell = list(cr.get("cell") or [None] * 6)
    bc = list(cr.get("beam_center_px") or [None, None])
    return dict(
        status="ok", mode="poly" if spec.get("polychromatic") else "mono", n_reflections=spec.get("n_reflections"),
        box_h=g.get("h"), box_w=g.get("w"), box_d=g.get("d"), counts_dtype=str(c.dtype),
        integer_valued=int(frac == 0), nonint_fraction=frac, counts_bytes=counts.stat().st_size,
        raw_mean=st[0], raw_var=st[1], space_group=cr.get("space_group"),
        cell_a=cell[0], cell_b=cell[1], cell_c=cell[2], cell_alpha=cell[3], cell_beta=cell[4], cell_gamma=cell[5],
        beam_x=bc[0], beam_y=bc[1], lambda_min=cr.get("lambda_min"), lambda_max=cr.get("lambda_max"),
        physics_source=(spec.get("physics", {}) or {}).get("source"))


def mtz_counts(path: Path):
    try:
        import reciprocalspaceship as rs
        d = rs.read_mtz(str(path))
        return len(d), int(d["BATCH"].nunique()) if "BATCH" in d else None
    except Exception as e:  # recorded as missing, not fatal: the registry may name a run not yet finished
        print(f"  {path}: {type(e).__name__}: {e}")
        return None, None


def configs_using(path: str) -> list[str]:
    out = subprocess.run(["git", "-C", str(ROOT), "grep", "-l", "-F", path, "--", "configs"],
                         capture_output=True, text=True).stdout
    return [ln for ln in out.splitlines() if ln.strip()]


def build(con, registry: Path) -> None:
    reg = yaml.safe_load(registry.read_text())
    now = dt.datetime.now().isoformat(timespec="seconds")
    rng = np.random.default_rng(0)
    for e in reg.get("sim_runs", []):
        d = Path(e["dir"])
        mpath = Path(e["manifest"]) if Path(e["manifest"]).is_absolute() else d / e["manifest"]
        m, prm = manifest(mpath), manifest(mpath).get("params", {})
        upsert(con, "sim_runs", dict(
            name=e["name"], dir=str(d), simulator="datsimx", command=m.get("datsimx_command"),
            mos_spread=prm.get("mos_spread"), en_steps=prm.get("en_steps"), mos_doms=prm.get("mos_doms"),
            xtal_size=prm.get("xtal_size"), numimg=prm.get("numimg"), total_deg=prm.get("total_deg"),
            nabc=prm.get("nabc"), spec_file=prm.get("spec_file"), extra_args=m.get("extra_datsimx_args"),
            commits=json.dumps(m.get("code", {})), manifest=str(mpath), ingested_at=now))
    for e in reg.get("noise_runs", []):
        m = manifest(Path(e["manifest"]))
        nz = m.get("noise", {})
        upsert(con, "noise_runs", dict(
            name=e["name"], sim_run_id=ref(con, "sim_runs", e.get("sim_run")), dir=e["dir"], tool=nz.get("tool"),
            gain=nz.get("gain"), readout=nz.get("readout"), calib=nz.get("calib"), psf_mm=nz.get("psf_mm"),
            adc=nz.get("adc"), seeds=nz.get("seeds"), detector=e.get("detector"),
            tool_version=(m.get("code", {}) or {}).get("nanoBragg_noise"), manifest=e["manifest"], ingested_at=now))
    for e in reg.get("integration_runs", []):
        n_refl, n_img = mtz_counts(Path(e["dir"]) / e["mtz"]) if e.get("mtz") else (None, None)
        upsert(con, "integration_runs", dict(
            name=e["name"], noise_run_id=ref(con, "noise_runs", e.get("noise_run")), dir=e["dir"],
            software=e.get("software"), version=e.get("version"), prediction=e.get("prediction"), mtz=e.get("mtz"),
            n_reflections=n_refl, n_images=n_img, ingested_at=now))
    for e in reg.get("datasets", []):
        row = dict(name=e["name"], path=e["path"], kind=e["kind"],
                   integration_run_id=ref(con, "integration_runs", e.get("integration_run")),
                   images=e.get("images"), cut_by=e.get("cut_by"), note=e.get("note"), ingested_at=now)
        row.update(dataset_fields(Path(e["path"]), rng))
        did = upsert(con, "datasets", row)
        con.execute("DELETE FROM dataset_configs WHERE dataset_id = ?", (did,))
        con.executemany("INSERT INTO dataset_configs VALUES (?, ?)", [(did, c) for c in configs_using(e["path"])])
        print(f"  {e['name']}: {row.get('status')}")
    con.commit()


def _epoch_of(path: Path):
    try:
        return int(path.name.split("_")[-1])
    except ValueError:
        return None


def locate_scoring(epoch_dir: Path):
    """(refinement log, peaks file, peak method, chain) of one scored checkpoint, or None.

    Mono: `dials/phenix_out/refine_001.log` and `rs.find_peaks`'s `peaks.csv`.
    Poly: `scaling/config4_refine/refine*/` (the last pass's log) and the per-site
    `peak_heights.csv`, else `peaks.csv`.
    """
    mono = epoch_dir / "dials" / "phenix_out"
    if (mono / "refine_001.log").exists():
        return mono / "refine_001.log", mono / "peaks.csv", "find_peaks", "dials_phenix"
    poly = epoch_dir / "scaling" / "config4_refine"
    if poly.is_dir():
        logs = sorted(poly.glob("refine*/*.log")) or sorted(poly.glob("*.log"))
        logs = [x for x in logs if "refine" in x.name or x.name.startswith("refined")]
        if logs:
            ph = poly / "peak_heights.csv"
            if ph.exists():
                return logs[-1], ph, "site_heights", "careless_phenix"
            return logs[-1], poly / "peaks.csv", "find_peaks", "careless_phenix"
    return None


def read_peaks(path: Path, method: str) -> dict[str, float]:
    """Site label -> peak height in sigma, by the one parser in `integrator.utils.metrics`."""
    from integrator.utils import metrics as mt

    if not path.exists():
        return {}
    rows = (mt.peak_heights_from_csv(path) if method == "site_heights"
            else mt.peaks_from_find_peaks_csv(path))
    out = {}
    for r in rows:
        z = r.get("peakz")
        if z is None:
            continue
        lab = f"{r.get('residue', '')} {r.get('seqid', '')}".strip() if r.get("residue") else (r.get("label") or r.get("site"))
        if lab and (lab not in out or z > out[lab]):
            out[lab] = float(z)
    return out


def ingest_scoring(con, run_id: int, root: Path, export: str, now: str) -> int:
    """Upsert every scored checkpoint under `root` (its `epoch_*` directories); returns how many."""
    from integrator.utils import metrics as mt

    n = 0
    for ep in sorted(root.glob("epoch_*")):
        epoch = _epoch_of(ep)
        found = locate_scoring(ep) if epoch is not None else None
        if found is None:
            continue
        log, pk, method, chain = found
        r = mt.refinement_from_phenix_log(log) or {}
        con.execute(
            "INSERT INTO scorings (run_id, epoch, export, chain, dir, r_work, r_free, peak_method, ingested_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT(run_id, epoch, export, chain) DO UPDATE SET "
            "dir = excluded.dir, r_work = excluded.r_work, r_free = excluded.r_free, "
            "peak_method = excluded.peak_method, ingested_at = excluded.ingested_at",
            (run_id, epoch, export, chain, str(ep), r.get("r_work"), r.get("r_free"), method, now))
        sid = con.execute("SELECT id FROM scorings WHERE run_id = ? AND epoch = ? AND export = ? AND chain = ?",
                          (run_id, epoch, export, chain)).fetchone()[0]
        con.execute("DELETE FROM peaks WHERE scoring_id = ?", (sid,))
        con.executemany("INSERT INTO peaks VALUES (?, ?, ?)",
                        [(sid, k, v) for k, v in read_peaks(pk, method).items()])
        n += 1
    return n


def build_runs(con, registry: Path) -> None:
    if not registry.exists():
        return
    reg = yaml.safe_load(registry.read_text()) or {}
    now = dt.datetime.now().isoformat(timespec="seconds")
    for e in reg.get("runs", []):
        rd = Path(e["run_dir"])
        cfg_path = rd / "config_log.yaml"
        cfg = yaml.safe_load(cfg_path.read_text()) if cfg_path.exists() else {}
        paths = yaml.safe_load((rd / "run_paths.yaml").read_text()) if (rd / "run_paths.yaml").exists() else {}
        ck = Path(paths["log_dir"]) / "checkpoints" if paths.get("log_dir") else rd / "files" / "checkpoints"
        cks = sorted(ck.glob("epoch=*.ckpt")) if ck.is_dir() else []
        epochs = [int(c.stem.split("=")[1]) for c in cks if c.stem.split("=")[1].isdigit()]
        lik = (((cfg.get("loss") or {}).get("args") or {}).get("count_likelihood") or {})
        row = dict(
            name=e["name"], dataset_id=ref(con, "datasets", e.get("dataset")), run_dir=str(rd),
            config=e.get("config"), integrator=(cfg.get("integrator") or {}).get("name"),
            profile=((cfg.get("surrogates") or {}).get("qp") or {}).get("name"),
            loss=(cfg.get("loss") or {}).get("name"),
            likelihood=lik.get("name", "poisson") if isinstance(lik, dict) else str(lik),
            last_epoch=max(epochs) if epochs else None, n_checkpoints=len(epochs),
            checkpoint_dir=str(ck), predictions_dir=paths.get("predictions_dir"), note=e.get("note"),
            ingested_at=now)
        rid = upsert(con, "training_runs", row)
        n = 0
        roots = []
        if paths.get("predictions_dir"):
            pd = Path(paths["predictions_dir"])
            roots += [(pd, "posterior"), (pd / "rb", "rb")]
        roots += [(Path(sc["root"]), sc.get("export", "posterior")) for sc in e.get("scorings", [])]
        for root, export in roots:
            if root.is_dir():
                n += ingest_scoring(con, rid, root, export, now)
        print(f"  {e['name']}: {row['integrator']} / {row['profile']}, last epoch {row['last_epoch']}, "
              f"{n} scored checkpoints")
    con.commit()


def report(con, out: Path) -> None:
    """Write `docs/results.md`: per dataset and export, each run's last scored checkpoint and its lowest R-free."""
    lines = ["# Results", "",
             "Generated by `scripts/datasets_db.py report` from the database; do not edit by hand.",
             "Each row is one training run and one export: its last scored checkpoint, and the checkpoint with the lowest R-free.",
             "Peaks are anomalous peak heights in sigma at the three iodide sites, from `rs.find_peaks` (mono) or the per-site heights (Laue).",
             "Single runs: training is unseeded and differences below about 0.005 in R-free or 0.9 sigma in a peak are within run-to-run spread.", ""]
    q = """SELECT dataset, export, chain, run, integrator, profile, epoch, r_free, iod204, iod206, iod205
           FROM results WHERE r_free IS NOT NULL ORDER BY dataset, export, run, epoch"""
    rows = con.execute(q).fetchall()
    from collections import defaultdict
    by = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by[(r[0] or "?", r[1], r[2])][r[3]].append(r)
    f = lambda v, n: "" if v is None else f"{v:.{n}f}"
    for (ds, export, chain), runs in sorted(by.items()):
        lines += [f"## {ds}, export `{export}` ({chain})", "",
                  "| run | integrator | profile | last epoch | R-free | IOD 204 / 206 / 205 | lowest R-free (epoch) |",
                  "|---|---|---|---|---|---|---|"]
        order = sorted(runs.items(), key=lambda kv: kv[1][-1][7])
        for run, rs_ in order:
            last = rs_[-1]
            best = min(rs_, key=lambda r: r[7])
            pk = " / ".join(f(v, 2) for v in last[8:11])
            lines.append(f"| {run} | {last[4]} | {last[5]} | {last[6]} | {f(last[7], 4)} | {pk} | "
                         f"{f(best[7], 4)} ({best[6]}) |")
        lines.append("")
    unscored = con.execute("""SELECT r.name, d.name, r.integrator, r.profile, r.last_epoch FROM training_runs r
                              LEFT JOIN datasets d ON r.dataset_id = d.id
                              WHERE r.id NOT IN (SELECT run_id FROM scorings) ORDER BY d.name, r.name""").fetchall()
    if unscored:
        lines += ["## Trained, not scored", "", "| run | dataset | integrator | profile | last epoch |", "|---|---|---|---|---|"]
        lines += [f"| {a} | {b} | {c} | {d} | {e} |" for a, b, c, d, e in unscored]
        lines.append("")
    out.write_text("\n".join(lines))
    print(f"wrote {out}")


def ref_dir_of(e: dict) -> Path:
    """Where a dataset's reference results live: `reference_dir`, else `<path>/reference`."""
    return Path(e.get("reference_dir") or Path(e["path"]) / "reference")


def copy_references(con, registry: Path, names: list[str], dry_run: bool) -> None:
    """Copy each dataset's registered reference results into its reference directory.

    A registry entry's `reference:` is a list of {as, src, what}: `src` a path or a
    list of paths (globs allowed), copied with `rsync -a` into `<ref_dir>/<as>/`.
    Datasets sharing a `reference_dir` (one laue-dials run, several shoebox cuts)
    copy once; each dataset directory that exists gets a `reference` link to it.
    `<ref_dir>/README.md` records what each subdirectory is and where it came from.
    Copying, never moving: the sources are left as they are.
    """
    import glob
    reg = yaml.safe_load(registry.read_text())
    now = dt.datetime.now().isoformat(timespec="seconds")
    done: dict[str, list] = {}
    for e in reg.get("datasets", []):
        if names and e["name"] not in names:
            continue
        rd = ref_dir_of(e)
        items = e.get("reference") or []
        if not items and str(rd) not in done:
            continue
        if str(rd) not in done:
            done[str(rd)] = []
            for it in items:
                srcs = it["src"] if isinstance(it["src"], list) else [it["src"]]
                paths = sorted({q for s in srcs for q in (glob.glob(s) or [s])})
                missing = [q for q in paths if not Path(q).exists()]
                dest = rd / it["as"]
                print(f"  {e['name']}: {it['as']} <- {', '.join(paths)}" + (f"  MISSING {missing}" if missing else ""))
                present = [q for q in paths if Path(q).exists()]
                if present and not dry_run:
                    dest.mkdir(parents=True, exist_ok=True)
                    srcs_rsync = [q.rstrip("/") + ("/" if len(present) == 1 and Path(q).is_dir() else "") for q in present]
                    subprocess.run(["rsync", "-a", *srcs_rsync, str(dest) + "/"], check=True)
                nbytes = sum(f.stat().st_size for f in dest.rglob("*") if f.is_file()) if dest.exists() else None
                done[str(rd)].append((it["as"], "; ".join(paths), it.get("what"), nbytes, "; ".join(missing)))
            if not dry_run and done[str(rd)]:
                L = ["# Reference results", "",
                     "Written by `scripts/datasets_db.py reference` from `docs/datasets.yaml`; copies, the sources were left in place.", "",
                     "| subdirectory | what it is | copied from | size |", "|---|---|---|---|"]
                for a, src, what, nb, miss in done[str(rd)]:
                    size = f"{nb / 1e9:.2f} GB" if nb else ("missing at the source" if miss else "")
                    L.append(f"| `{a}/` | {what or ''} | `{src}` | {size} |")
                L += ["", f"Copied {now}."]
                (rd / "README.md").write_text("\n".join(L) + "\n")
        if dry_run:
            continue
        p = Path(e["path"])
        if p.is_dir() and rd != p / "reference" and not (p / "reference").exists():
            (p / "reference").symlink_to(rd)
        did = con.execute("SELECT id FROM datasets WHERE name = ?", (e["name"],)).fetchone()
        if did:
            con.execute("DELETE FROM dataset_references WHERE dataset_id = ?", (did[0],))
            con.executemany("INSERT INTO dataset_references VALUES (?, ?, ?, ?, ?, ?, ?)",
                            [(did[0], a, str(rd), src, what, nb, now) for a, src, what, nb, _ in done[str(rd)]])
    con.commit()


def readme(con, out: Path) -> None:
    """Write the README of a data directory: every registered dataset, where it is, what it is, how it was cut."""
    rows = con.execute("""SELECT d.name, d.path, d.kind, d.mode, d.status, d.n_reflections,
                                 d.box_h, d.box_w, d.box_d, d.counts_dtype, d.counts_bytes, d.images, d.cut_by, d.note,
                                 (SELECT COUNT(*) FROM dataset_configs c WHERE c.dataset_id = d.id),
                                 (SELECT COUNT(*) FROM training_runs r WHERE r.dataset_id = d.id)
                          FROM datasets d ORDER BY d.kind DESC, d.mode, d.name""").fetchall()
    root = str(out.parent)
    def where(p):
        return p.replace(root + "/", "./") if p.startswith(root + "/") else p
    present = [r for r in rows if r[4] == "ok"]
    gone = [r for r in rows if r[4] != "ok"]
    L = ["# Shoebox datasets", "",
         "Generated by `scripts/datasets_db.py readme` in the integrator repository from the database",
         "(`datasets.sqlite`) and the registry `docs/datasets.yaml`; edit the registry, not this file.", "",
         "Each dataset directory holds `counts.npy`, `masks.npy`, `metadata.pt` (or `.npy`) and `dataset.yaml`,",
         "the format `PolychromaticDataModule` / the mono data module read; a config points at it with `data_dir`.",
         "Raw images are not kept here: they are downloaded to netscratch, which purges files by age;",
         "everything under this directory is meant to survive.", "",
         "## Present", "",
         "| dataset | location | kind | mode | reflections | box | dtype | GB | configs | runs |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for r in present:
        box = "x".join(str(v) for v in (r[6], r[7], r[8]) if v) or ""
        gb = f"{r[10] / 1e9:.2f}" if r[10] else ""
        L.append(f"| {r[0]} | `{where(r[1])}` | {r[2]} | {r[3] or ''} | {r[5] or '':,} | {box} | {r[9] or ''} | {gb} | {r[14]} | {r[15]} |"
                 if isinstance(r[5], int) else
                 f"| {r[0]} | `{where(r[1])}` | {r[2]} | {r[3] or ''} | | {box} | {r[9] or ''} | {gb} | {r[14]} | {r[15]} |")
    L += ["", "## What each is and how it was cut", ""]
    for r in present:
        L += [f"**{r[0]}**  ", f"images: {r[11] or ''}  ", f"cut by: {r[12] or ''}" + ("  " if r[13] else "")]
        if r[13]:
            L.append(f"note: {r[13]}")
        L.append("")
    refs = con.execute("""SELECT d.name, r.ref_dir, GROUP_CONCAT(r.as_name, ', ') FROM dataset_references r
                              JOIN datasets d ON r.dataset_id = d.id GROUP BY d.name ORDER BY d.name""").fetchall()
    if refs:
        L += ["## Reference results", "",
              "Each dataset's reference processing (the established software's integration, merge and refinement,",
              "and for simulations the ground truth), copied by `scripts/datasets_db.py reference`.",
              "A `reference/README.md` in each says what every subdirectory is and where it was copied from.", "",
              "| dataset | reference directory | contents |", "|---|---|---|"]
        L += [f"| {a} | `{where(b)}` | {c} |" for a, b, c in refs]
        L.append("")
    if gone:
        L += ["## Registered but not present", "",
              "| dataset | recorded location | status | note |", "|---|---|---|---|"]
        L += [f"| {r[0]} | `{r[1]}` | {r[4]} | {r[13] or ''} |" for r in gone]
        L.append("")
    out.write_text("\n".join(L))
    print(f"wrote {out}: {len(present)} present, {len(gone)} not")


def show(con, sql: str) -> None:
    cur = con.execute(sql)
    cols = [c[0] for c in cur.description]
    rows = [["" if v is None else str(v) for v in r] for r in cur.fetchall()]
    w = [max(len(c), *(len(r[i]) for r in rows)) if rows else len(c) for i, c in enumerate(cols)]
    print("  ".join(c.ljust(w[i]) for i, c in enumerate(cols)))
    for r in rows:
        print("  ".join(v.ljust(w[i]) for i, v in enumerate(r)))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--db", default=DEFAULT_DB)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="upsert the registry and every manifest it names")
    b.add_argument("--registry", default=str(ROOT / "docs" / "datasets.yaml"))
    b.add_argument("--runs", default=str(ROOT / "docs" / "runs.yaml"),
                   help="registry of training runs; skipped if absent")
    q = sub.add_parser("query", help="run one SQL statement and print the result")
    q.add_argument("sql")
    sub.add_parser("schema", help="print the schema")
    rp = sub.add_parser("report", help="write the results tables as markdown")
    rp.add_argument("--out", default=str(ROOT / "docs" / "results.md"))
    rf = sub.add_parser("reference", help="copy each dataset's reference results into its reference directory")
    rf.add_argument("--registry", default=str(ROOT / "docs" / "datasets.yaml"))
    rf.add_argument("--name", action="append", default=[], help="only this dataset (repeatable)")
    rf.add_argument("--dry-run", action="store_true")
    rd = sub.add_parser("readme", help="write the README of the shoebox data directory")
    rd.add_argument("--out", default="/n/holylabs/hekstra_lab/Users/laldama/data/README.md")
    a = ap.parse_args()
    con = connect(a.db)
    if a.cmd == "build":
        build(con, Path(a.registry))
        build_runs(con, Path(a.runs))
        show(con, "SELECT dataset, kind, mode, n_reflections, box, integer_valued, integration_run, noise_tool, "
                  "gain, sim_run FROM lineage ORDER BY kind DESC, dataset")
    elif a.cmd == "query":
        show(con, a.sql)
    elif a.cmd == "report":
        report(con, Path(a.out))
    elif a.cmd == "reference":
        copy_references(con, Path(a.registry), a.name, a.dry_run)
    elif a.cmd == "readme":
        readme(con, Path(a.out))
    else:
        print(SCHEMA)


if __name__ == "__main__":
    main()
