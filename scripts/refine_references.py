"""Refine the continuous-family grid and retain the independent continuous bracket."""

import itertools, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mmot_sos.experiments import run_jobs, ROOT
from mmot_sos.grid import state_grid, refined_lp
from mmot_sos.marginals import family_a_grid, STEP, continuous_bracket
import numpy as np


def cell(T, K, subdiv):
    settle = T >= 4
    g = state_grid(family_a_grid(T, subdiv), K, settle_affine=settle)
    res = refined_lp(g, float(STEP), primal_pricing=settle)
    low, high = continuous_bracket(T, K)
    return res | dict(
        affine_settlement=settle,
        h=float(STEP) / subdiv,
        continuous_lower=np.nextafter(float(low), -np.inf),
        continuous_upper=np.nextafter(float(high), np.inf),
    )


def main():
    jobs = [
        (t, k, n)
        for t, k in itertools.product([2, 3, 4], [0.0, 0.15])
        for n in ([2, 4, 8] if t == 2 else [2])
    ]
    run_jobs(cell, jobs, ROOT / "exp1/grid_refinement.csv", ["T", "K", "subdiv"], 8)


if __name__ == "__main__":
    main()
