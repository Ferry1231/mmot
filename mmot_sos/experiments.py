"""Shared numerical reporting. Preserve failed and unbounded cells explicitly."""

import os, traceback
from pathlib import Path
from time import perf_counter
from fractions import Fraction as F
from concurrent.futures import ProcessPoolExecutor, as_completed
import pandas as pd
from .marginals import cheb_power
from .certifier import certify, derivative_norm, upper_float

ROOT = Path(__file__).resolve().parents[1] / "results"


def exact_law_moments(l, r):
    # Preserve exact atomic masses whenever the law supplies rational witnesses.
    mass = l.exact_p or [F(float(p)) for p in l.p]
    total = sum(mass)
    powers = [
        sum(p * F(x) ** j for x, p in zip(l.exact_x or l.x, mass)) / total
        for j in range(r + 1)
    ]
    return [sum(v * m for v, m in zip(poly, powers)) for poly in cheb_power(r)]


def solve_cell(model, mom, n=None, delta=0.05, holdout=None, n_eval=None, trace=False):
    raw, info = model.solve(mom, n, delta, trace=trace)
    if raw is None:
        return None, info
    tic = perf_counter()
    cert = certify(model, raw, mom, n_eval or n, delta, holdout)
    return cert, dict(
        **info,
        raw_value=float(
            model.moment_objective.value if model.tie_break else model.problem.value
        ),
        fit_objective=float(model.problem.value),
        cert_value=upper_float(F(cert["objective"])),
        certified_decimal=cert["objective"],
        repair=cert["repair"],
        l1=cert["l1"],
        derivative_norm=derivative_norm(cert),
        verify_seconds=perf_counter() - tic,
    )


def run_jobs(fn, jobs, path, key, workers):
    previous = (
        pd.read_csv(
            path, dtype={"certified_decimal": str}, float_precision="round_trip"
        ).to_dict("records")
        if path.exists()
        else []
    )
    done = {
        tuple(row[k] for k in key) for row in previous if row.get("status") != "error"
    }
    todo = [job for job in jobs if job not in done]
    path.parent.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(fn, *job): job for job in todo}
        for i, f in enumerate(as_completed(futures), 1):
            job = futures[f]
            try:
                result = f.result()
            except Exception:
                result = dict(status="error", error=traceback.format_exc())
            previous = [row for row in previous if tuple(row[k] for k in key) != job]
            previous.append(dict(zip(key, job)) | result)
            if (
                len(todo) > 500
                and i % 12
                and i < len(todo)
                and result.get("status") != "error"
            ):
                continue
            tmp = path.with_suffix(".tmp")
            pd.DataFrame(previous).sort_values(key).to_csv(tmp, index=False)
            os.replace(tmp, path)
            if len(previous) % 20 == 0:
                print(path.name, len(previous), flush=True)
    if any(row.get("status") == "error" for row in previous):
        raise RuntimeError(f"Solver or verification errors recorded in {path}")
