"""Paired Monte Carlo with independent marginal samples and held-out evaluation."""

import sys, os, itertools
from pathlib import Path
from functools import lru_cache
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from mmot_sos.experiments import ROOT, run_jobs, solve_cell
from mmot_sos.sdp_builder import ChainSDP
from mmot_sos.marginals import family_a_samples, sample_moments


@lru_cache(1)
def model_for(T, r, mode):
    return ChainSDP(T, r, 0, mode=mode)


def cell(T, r, n, seed, mode):
    samples = family_a_samples(T, n, seed)
    refrow = (
        pd.read_csv(ROOT / "exp1/references.csv", float_precision="round_trip")
        .query("family=='A' and T==@T and K==0")
        .iloc[0]
    )
    low, high, ref = refrow.lower, refrow.upper, refrow.value
    base = dict(reference=ref, reference_lower=float(low), reference_upper=float(high))
    if mode == "empirical_unreg":
        # Add cx to phi_1 and v_2, subtract cx from phi_2, and add c to h_1.
        # Every local residual is unchanged.
        tic = perf_counter()
        means = sample_moments(samples[:, :2], 1)[:, 1]
        mismatch = means[0] - means[1]
        if mismatch:
            return base | dict(
                status="unbounded",
                solver="analytic recession direction",
                mean_difference=float(mismatch),
                recession_slope_exact=str(-abs(mismatch)),
                verify_seconds=perf_counter() - tic,
                raw_value=-np.inf,
                l1=np.nan,
                derivative_norm=np.nan,
                cert_value=np.nan,
                coverage=0,
                coverage_lower=0,
                coverage_upper=0,
            )
    train = samples[: n // 2] if mode == "sample_split" else samples
    mom = sample_moments(train, r)
    test = sample_moments(samples[n // 2 :], r) if mode == "sample_split" else None
    _, info = solve_cell(
        model_for(T, r, mode),
        mom,
        len(train),
        holdout=test,
        n_eval=n - len(train) if test is not None else n,
    )
    obj = info.get("cert_value", np.nan)
    return (
        info
        | base
        | dict(
            excess=obj - ref,
            excess_lower=obj - float(high),
            excess_upper=obj - float(low),
            coverage=int(obj >= ref),
            coverage_lower=int(obj >= float(high)),
            coverage_upper=int(obj >= float(low)),
        )
    )


def summarize(path):
    d = pd.read_csv(path)
    grouped = d.groupby(["T", "n", "r", "mode"])

    def agg(k):
        finite = k.excess.dropna()
        ci = (np.nan, np.nan)
        if len(finite) >= 2:
            from scipy.stats import t

            band = t.ppf(0.95, len(finite) - 1) * finite.std() / np.sqrt(len(finite))
            ci = (finite.mean() - band, finite.mean() + band)
        from scipy.stats import binomtest

        coverage_ci = binomtest(int(k.coverage_lower.sum()), len(k)).proportion_ci(
            confidence_level=0.95
        )
        return pd.Series(
            dict(
                seeds=len(k),
                finite=len(finite),
                mean=finite.mean(),
                median=finite.median(),
                ci90_lo=ci[0],
                ci90_hi=ci[1],
                q05=finite.quantile(0.05),
                q95=finite.quantile(0.95),
                coverage_exact95_lo=coverage_ci.low,
                coverage_exact95_hi=coverage_ci.high,
                coverage=k.coverage.mean(),
                coverage_lower=k.coverage_lower.mean(),
                coverage_upper=k.coverage_upper.mean(),
                l1=k.l1.mean(),
                derivative_norm=k.derivative_norm.mean(),
            )
        )

    grouped.apply(agg).to_csv(ROOT / "exp2/summary.csv")


def empirical_order_checks(path):
    """Compare empirical call curves at every knot and save the exact recession slope."""
    records = []
    for T, n, seed in itertools.product([3, 4], [200, 1000, 5000, 20000], range(30)):
        samples = family_a_samples(T, n, seed)
        means = sample_moments(samples[:, :2], 1)[:, 1]
        knots = np.unique(np.r_[-1.0, samples.ravel(), 1.0])
        previous = None
        smallest = np.inf
        for column in samples.T:
            x = np.sort(column)
            index = np.searchsorted(x, knots, side="right")
            tail = np.r_[np.cumsum(x[::-1])[::-1], 0.0]
            call = (tail[index] - (n - index) * knots) / n
            if previous is not None:
                smallest = min(smallest, float(min(call - previous)))
            previous = call
        slope = -abs(means[0] - means[1])
        records.append(
            dict(
                T=T,
                n=n,
                seed=seed,
                support_min=samples.min(),
                support_max=samples.max(),
                mean_range=np.ptp(samples.mean(axis=0)),
                minimum_call_gap=smallest,
                shared_mean_first_two=bool(slope == 0),
                recession_slope_exact=str(slope),
            )
        )
    pd.DataFrame(records).to_csv(path, index=False)


def main():
    empirical_order_checks(ROOT / "exp2/empirical_order.csv")
    keys = ["T", "r", "n", "seed", "mode"]
    tasks = list(
        itertools.product(
            [3, 4],
            [4, 6, 8, 10, 12],
            [200, 1000, 5000, 20000],
            range(30),
            ["empirical_unreg", "cheb_l1_robust", "lipschitz_w1", "sample_split"],
        )
    )
    # Shorter fits first, both horizons represented at each degree.
    tasks.sort(key=lambda job: (job[1], job[3], job[2], job[4], job[0]))
    path = ROOT / "exp2/stats.csv"
    run_jobs(cell, tasks, path, keys, int(os.getenv("MMOT_WORKERS", "12")))
    from sync_exp2_references import sync, paired_counts

    paired_counts(sync(path))
    summarize(path)


if __name__ == "__main__":
    main()
