"""Construct a continuous feasible-price lower witness from positive Beta components."""

from pathlib import Path
import sys, itertools, os

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mmot_sos.experiments import ROOT, run_jobs
from fractions import Fraction as F
from mmot_sos.reference import component_lower
from mmot_sos.marginals import continuous_bracket
import pandas as pd
import numpy as np


def main():
    orders = {2: 4, 3: 1, 4: 1}
    jobs = [
        (T, K, n, b, j)
        for T, n in orders.items()
        for K, b, j in itertools.product([0.0, 0.15], range(3), range(9))
    ]
    out = ROOT / "exp1/continuous_components.csv"
    run_jobs(
        component_lower,
        jobs,
        out,
        ["T", "K", "subdiv", "band", "k"],
        int(os.getenv("MMOT_REFERENCE_WORKERS", "12")),
    )
    summary = []
    for (T, K), g in pd.read_csv(out).groupby(["T", "K"]):
        lower = sum(F(x) for x in g.exact_lower)
        assert sum(F(x) for x in g.exact_mass) == 1
        independent, upper = continuous_bracket(T, K)
        assert lower <= upper
        summary.append(
            dict(
                T=T,
                K=K,
                lower=np.nextafter(float(max(lower, independent)), -np.inf),
                upper=np.nextafter(float(upper), np.inf),
                exact_lower=str(lower),
                exact_upper=str(upper),
            )
        )
    pd.DataFrame(summary).to_csv(ROOT / "exp1/continuous_brackets.csv", index=False)


if __name__ == "__main__":
    main()
