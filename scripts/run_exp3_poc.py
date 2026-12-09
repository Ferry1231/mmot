from pathlib import Path
import sys, itertools, os
from fractions import Fraction

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from time import perf_counter
import numpy as np
import pandas as pd
from mmot_sos.experiments import ROOT, run_jobs, solve_cell
from mmot_sos.sdp_builder import ChainSDP
from mmot_sos.grid import state_grid
from mmot_sos.marginals import (
    family_a_moments,
    family_a_samples,
    sample_moments,
    STEP,
)
from mmot_sos.baselines import (
    neural,
    entropic,
    grid_expectation,
    audit_baseline,
    lp_strategy,
    fitted_grid,
    neural_expect,
)
from mmot_sos.certifier import audit_violation, certify_neural, upper_float
from reference_tables import read, save


BASELINES = ["Structured entropic", "Grid LP", "Neural MOT"]
CERT = {
    "SOS exact": "exact",
    "SOS Chebyshev L1": "cheb_l1_robust",
    "SOS Lipschitz W1": "lipschitz_w1",
}


def design():
    for t, n in itertools.product([3, 4], [0, 5000]):
        for method in BASELINES:
            yield t, n, method, 0
        for r in [6, 8]:
            for method in (
                ["SOS exact"] if not n else ["SOS Chebyshev L1", "SOS Lipschitz W1"]
            ):
                yield t, n, method, r


def cell(T, n, method, r):
    K = 0.0
    sample = family_a_samples(T, n, 2027) if n else None
    if method in CERT:
        mom = family_a_moments(T, r) if not n else sample_moments(sample, r)
        m = ChainSDP(T, r, K, mode=CERT[method], tie_break=0 if n else 1e-4)
        cert, info = solve_cell(m, mom, n or None)
        tic = perf_counter()
        raw = dict(w=m.w.value.copy(), model=m)
        audit = audit_violation(raw)
        gap = audit["global_path"]
        value = info["cert_value"]
        rawvalue = float(m.moment_objective.value)
        info["statistical_margin"] = value - rawvalue - info["repair"] if n else 0.0
        info["tie_break"] = m.tie_break
        info["verify_seconds"] += perf_counter() - tic
    else:
        if method == "Neural MOT":
            fit, info = neural(T, K, sample)
        else:
            grid = state_grid(fitted_grid(T, sample, stride=1), K)
            fit, info = (
                lp_strategy(grid, float(STEP))
                if method == "Grid LP"
                else entropic(grid)
            )
        tic = perf_counter()
        gap = audit_baseline(fit, T, K)
        value = np.nan
        if method == "Neural MOT":
            fixed = neural_expect(fit["phi"], sample)
            rawvalue = float(fixed)
            check = certify_neural(fit, fixed, T, K, n)
            info.update(check)
            value = upper_float(Fraction(check["certified_decimal"]))
        else:
            rawvalue = grid_expectation(grid, fit["phi"], sample)
        info["verify_seconds"] = perf_counter() - tic
    row = (
        pd.read_csv(ROOT / "exp1/references.csv", float_precision="round_trip")
        .query("family=='A' and K==0 and T==@T")
        .iloc[0]
    )
    ref, lo, hi = row.value, row.lower, row.upper
    return info | dict(
        raw_value=rawvalue,
        seed=2027 if n or method == "Neural MOT" else None,
        setting="n=5000, seed 2027" if n else "Exact marginals",
        grid_stride=1 if method in ["Grid LP", "Structured entropic"] else None,
        pgd_violation=gap,
        pgd_repaired=rawvalue + gap,
        pgd_status="uncertified lower bound on required repair",
        cert_value=value,
        certified="Yes" if np.isfinite(value) else "No",
        confidence=(0.95 if n else 1) if np.isfinite(value) else np.nan,
        poc=value - ref,
        poc_lower=value - float(hi),
        poc_upper=value - float(lo),
        reference=ref,
        reference_lower=lo,
        reference_upper=hi,
    )


def main():
    p = ROOT / "exp3/poc_table.csv"
    run_jobs(
        cell,
        list(design()),
        p,
        ["T", "n", "method", "r"],
        int(os.getenv("MMOT_WORKERS", "6")),
    )
    write_tex(p)


def write_tex(p):
    d = read(p)
    d["Method"] = [f"{m} (r={r})" if r else m for m, r in zip(d.method, d.r)]
    mapping = {
        "Setting": "setting",
        "V_raw": "raw_value",
        "Delta_PGD": "pgd_violation",
        "V_cert": "cert_value",
        "PoC": "poc",
        "Certified": "certified",
        "Solve_s": "wall_seconds",
        "Verify_s": "verify_seconds",
    }
    for name, col in mapping.items():
        d[name] = d[col]
    cols = ["Method", "T", *mapping]
    save(d[cols + [c for c in d if c not in cols]], p)
    p.with_suffix(".tex").write_text(
        d[cols].to_latex(index=False, float_format="%.6g", na_rep="--", escape=True)
    )


if __name__ == "__main__":
    main()
