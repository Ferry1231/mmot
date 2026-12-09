import os, sys
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "results/revision"
OUT.mkdir(parents=True, exist_ok=True)
from fractions import Fraction as F
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter
import pandas as pd
from mmot_sos.certifier import certify, upper_float, derivative_norm


def pool(fn, jobs, workers):
    with ProcessPoolExecutor(
        min(int(os.environ.get("REVISION_WORKERS", workers)), len(jobs))
    ) as ex:
        yield from ex.map(fn, jobs)


def save(rows, name):
    path = OUT / name
    temp = path.with_suffix(".tmp")
    pd.DataFrame(rows).to_csv(temp, index=False)
    temp.replace(path)


def cap_fields(value, cap):
    return dict(
        cert_value=upper_float(F(value)),
        certified_decimal=str(value),
        capped_cert_value=upper_float(min(F(value), F(cap))),
        payoff_cap=float(cap),
    )


def fit(model, mom, cap, n=None, holdout=None, details=False, timeout=None):
    tic = perf_counter()
    raw, info = (
        model.solve(mom, n, timeout=timeout)
        if timeout is not None
        else model.solve(mom, n)
    )
    elapsed = perf_counter() - tic
    base = dict(
        status=info["status"],
        solver=info["solver"],
        solve_seconds=elapsed,
        variables=info["variables"],
        constraints=info.get("constraints"),
        control_points=info.get("control_points"),
        primal_residual=info.get("primal_residual"),
        dual_residual=info.get("dual_residual"),
    )
    if raw is None:
        return base, None, None
    tic = perf_counter()
    cert = certify(
        model, raw, mom, n, F(1, 20), holdout, details=details, strict_audit=True
    )
    base.update(verification=cert["status"], verify_seconds=perf_counter() - tic)
    if cert["status"] != "verified":
        return (
            base | dict(status="verification_failed", reason=cert["reason"]),
            raw,
            cert,
        )
    return (
        base
        | cap_fields(cert["objective"], cap)
        | dict(
            raw_value=float(F(cert["raw_exact"])),
            stat_margin=float(cert["stat_margin"]),
            repair=float(F(cert["repair_actual_exact"])),
            repair_actual_exact=cert["repair_actual_exact"],
            decimal_rounding_exact=cert["decimal_rounding_exact"],
            static_l1_norm=cert["l1"],
            deriv_norm=derivative_norm(cert),
        ),
        raw,
        cert,
    )
