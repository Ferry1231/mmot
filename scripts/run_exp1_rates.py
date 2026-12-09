from pathlib import Path
import sys, os, itertools

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fractions import Fraction as F
import numpy as np
import pandas as pd
from mmot_sos.experiments import ROOT, run_jobs, solve_cell, exact_law_moments
from mmot_sos.sdp_builder import ChainSDP
from mmot_sos.marginals import (
    family_a_moments,
    family_a_grid,
    moment_pair,
    component_asian,
    continuous_bracket,
)
from mmot_sos.grid import state_grid, grid_lp


def cell(T, r, K, family, cone):
    if family == "A":
        moments = family_a_moments(T, r)
    else:
        A, B, *_ = moment_pair(r, T)
        moments = [exact_law_moments(l, r) for l in (A if family == "B+" else B)]
    m = ChainSDP(T, r, K, cone)
    _, res = solve_cell(m, moments)
    refs = pd.read_csv(ROOT / "exp1/references.csv")
    ref = refs[
        (refs["T"] == T)
        & (refs.K == K)
        & (refs.family == family)
        & ((refs.r == r) | (refs.r == 0))
    ].iloc[0]
    return res | dict(
        reference=ref.value,
        reference_lower=ref.lower,
        reference_upper=ref.upper,
        excess=res.get("cert_value", np.nan) - ref.value,
        excess_lower=res.get("cert_value", np.nan) - ref.upper,
        excess_upper=res.get("cert_value", np.nan) - ref.lower,
    )


def reference(T, r, K, family):
    if family == "A":
        _, sol = grid_lp(state_grid(family_a_grid(T), K))
        low, high = continuous_bracket(T, K)
        return sol | dict(
            lower=np.nextafter(float(low), -np.inf),
            upper=np.nextafter(float(high), np.inf),
            bracket="continuous diffusion/Jensen",
        )
    A, B, *_ = moment_pair(r, T)
    sol = component_asian(A if family == "B+" else B, K)
    return sol | dict(
        lower=np.nextafter(float(F(sol["exact_lower"])), -np.inf),
        upper=np.nextafter(float(F(sol["exact_upper"])), np.inf),
        bracket="exact rational finite primal/dual witnesses",
    )


def main(path=None):
    orders = [2, 4, 6, 8, 10, 12]
    cases = list(itertools.product([2, 3, 4], orders, [0.0, 0.15], ["A", "B+", "B-"]))
    ref = sorted({(t, 0 if f == "A" else r, k, f) for t, r, k, f in cases})
    workers = int(os.getenv("MMOT_WORKERS", "12"))
    run_jobs(
        reference,
        ref,
        ROOT / "exp1/references.csv",
        ["T", "r", "K", "family"],
        min(6, workers),
    )
    from refine_references import main as refine
    from continuous_reference import main as continuous
    from reference_tables import update_reference

    refine()
    continuous()
    update_reference()
    path = path or ROOT / "exp1/rates.csv"
    # The two B laws have rationally identical objective vectors for every r.
    # One optimization and Gram verification serves both. Price gaps differ.
    run_jobs(
        cell,
        [
            x + (cone,)
            for x in cases
            if x[3] != "B-"
            for cone in ["schmudgen", "putinar"]
        ],
        path,
        ["T", "r", "K", "family", "cone"],
        workers,
    )
    frame = pd.read_csv(
        path, dtype={"certified_decimal": str}, float_precision="round_trip"
    )
    frame = frame[frame.family != "B-"]
    other = frame[frame.family == "B+"].copy()
    other["family"] = "B-"
    ref = pd.read_csv(ROOT / "exp1/references.csv").query("family=='B-'")
    other = (
        other.drop(columns=["reference", "reference_lower", "reference_upper"])
        .merge(
            ref[["T", "r", "K", "family", "value", "lower", "upper"]],
            on=["T", "r", "K", "family"],
        )
        .rename(
            columns={
                "value": "reference",
                "lower": "reference_lower",
                "upper": "reference_upper",
            }
        )
    )
    other["excess"] = other.cert_value - other.reference
    other["excess_lower"] = other.cert_value - other.reference_upper
    other["excess_upper"] = other.cert_value - other.reference_lower
    other["shared_solve"] = "B+ identical exact moments"
    pd.concat([frame, other]).sort_values(["T", "r", "K", "family", "cone"]).to_csv(
        path, index=False
    )


if __name__ == "__main__":
    main()
