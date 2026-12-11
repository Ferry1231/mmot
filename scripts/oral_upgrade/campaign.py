"""Shared one-thread setup, audit snapshot, data persistence and independent workers."""

import os

for key in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[key] = "1"
import hashlib, json, subprocess, sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from fractions import Fraction as F

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/oral_upgrade"
sys.path[:0] = [str(ROOT), str(ROOT / "scripts/revision")]
import numpy as np
import pandas as pd

__all__ = ["F", "np", "pd", "OUT", "ROOT", "parallel", "save", "snapshot"]


def save(rows, name):
    dest = OUT / name
    temp = dest.with_suffix(".tmp")
    pd.DataFrame(rows).to_csv(temp, index=False)
    temp.replace(dest)


def baseline_path():
    return OUT / (
        "reproduction_snapshot.json"
        if os.environ.get("MMOT_ORAL_FRESH_CHECKOUT") == "1"
        else "archive_snapshot.json"
    )


def snapshot():
    OUT.mkdir(parents=True, exist_ok=True)
    original = json.loads(
        (ROOT / "results/revision/archive_audit_before.json").read_text()
    )
    files = [ROOT / f for f in original]
    files.extend(
        f
        for folder in ["results/revision", "paper"]
        for f in (ROOT / folder).rglob("*")
        if f.is_file()
    )
    data = {
        str(f.relative_to(ROOT)): [
            f.stat().st_mtime_ns,
            hashlib.sha256(f.read_bytes()).hexdigest(),
        ]
        for f in files
    }
    assert len(original) == 60 and all(data[k][1] == v[1] for k, v in original.items())
    p = baseline_path()
    if p.name == "archive_snapshot.json":
        assert all(data[k][0] == v[0] for k, v in original.items())
    else:
        historical = json.loads((OUT / "archive_snapshot.json").read_text())
        for k, v in data.items():
            if k.startswith("results/") and k in historical:
                assert historical[k][1] == v[1]
    git = subprocess.run(
        ["git", "diff", "--quiet", "4955f3d", "--", "results/revision"], cwd=ROOT
    )
    assert git.returncode == 0
    if p.exists():
        base = json.loads(p.read_text())
        assert {k: v for k, v in base.items() if k.startswith("results/")} == {
            k: v for k, v in data.items() if k.startswith("results/")
        }

    else:
        p.write_text(json.dumps(data, indent=2))
    return data


def parallel(fn, jobs, workers=20):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(fn, j): j for j in jobs}
        for f in as_completed(futures):
            yield f.result()


if __name__ == "__main__":
    print("protected", len(snapshot()))
