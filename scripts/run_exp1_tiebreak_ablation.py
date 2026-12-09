"""Fit regularized exact-moment portfolios and price their repaired unpenalized cash flows."""

from pathlib import Path
import os, sys
from itertools import product

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mmot_sos.sdp_builder import ChainSDP
from mmot_sos.marginals import family_a_moments
from mmot_sos.experiments import ROOT, run_jobs, solve_cell
from reference_tables import read


def cell(T, K, r, weight):
    model = ChainSDP(T, r, K, tie_break=weight)
    _, info = solve_cell(model, family_a_moments(T, r))
    ref = (
        read(ROOT / "exp1/references.csv")
        .query("family=='A' and T==@T and K==@K")
        .iloc[0]
    )
    return info | dict(
        reference=ref.value,
        excess=info["cert_value"] - ref.value,
        excess_lower=info["cert_value"] - ref.upper,
        excess_upper=info["cert_value"] - ref.lower,
        source="tie-break solve",
        family="A",
        cone="schmudgen",
    )


def main():
    path = ROOT / "exp1/tiebreak_ablation.csv"
    if not path.exists():
        baseline = (
            read(ROOT / "exp1/rates.csv")
            .query("family=='A' and cone=='schmudgen' and T<=3 and r>=4")
            .copy()
        )
        baseline["lambda"] = 0.0
        baseline["fit_objective"] = baseline.raw_value
        baseline["source"] = "existing unpenalized solve"
        baseline.to_csv(path, index=False)
    jobs = list(product([2, 3], [0.0, 0.15], [4, 6, 8, 10, 12], [1e-5, 1e-4]))
    jobs.sort(key=lambda v: (-v[2], -v[0]))
    run_jobs(
        cell, jobs, path, ["T", "K", "r", "lambda"], int(os.getenv("MMOT_WORKERS", "6"))
    )


if __name__ == "__main__":
    main()
