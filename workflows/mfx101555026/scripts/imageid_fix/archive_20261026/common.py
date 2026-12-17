"""Shared paths/helpers for the full-data image_id fix (no production code touched)."""

import hashlib
import os
from multiprocessing import Pool
from pathlib import Path

BASE = Path("/sdf/scratch/lcls/ds/prj/prjlumine22/scratch/thaoh/mfx101555026_cctbx")
OLD = BASE / "mfx_shoebox_allruns_269_289_no275_024_rg101"  # READ-ONLY
BACKUP = BASE / "mfx_old_metadata_backup"
NEW = BASE / "mfx_shoebox_allruns_269_289_no275_024_rg101_corrected_imageid"
WORK = BASE / "imageid_fix_fulldata"
CHUNK_DIRS = ("chunks", "chunks_sqrt_squareplus")
EXPECTED_ROWS = 115_146_952
EXPECTED_FRAMES = 124_975
OLD_N_IMAGES = 35_330

# Large pixel arrays: stat-only (size/mtime/inode) in the full snapshot,
# full sha256 only for a sample of chunks.
PIXEL_NAMES = {"counts.npy", "shoebox.npy", "mask.npy", "masks.npy"}
SAMPLE_CHUNKS = sorted(set(list(range(0, 2303, 50)) + [1, 1151, 2302]))


def sha256(path, bs=16 * 1024 * 1024):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(bs)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _sha_job(p):
    return str(p), sha256(p)


def sha_many(paths, procs=32):
    with Pool(procs) as pool:
        return dict(pool.map(_sha_job, [str(p) for p in paths], chunksize=4))


def walk_files(root):
    out = []
    for dp, dn, fn in os.walk(root):
        dn.sort()
        for f in sorted(fn):
            out.append(Path(dp) / f)
    return out


def stat_row(p):
    s = os.lstat(p)
    return dict(
        path=str(p),
        size=s.st_size,
        mtime_ns=s.st_mtime_ns,
        inode=s.st_ino,
        mode=oct(s.st_mode),
    )


def needs_full_hash(p: Path, root: Path):
    """Hash everything except big pixel arrays; pixel arrays only for sampled chunks."""
    if p.name not in PIXEL_NAMES:
        return True
    parent = p.parent.name
    if parent.startswith("chunk_"):
        return int(parent.split("_")[1]) in SAMPLE_CHUNKS
    return False  # top-level counts.npy / masks.npy (288 GB / 72 GB): stat only
