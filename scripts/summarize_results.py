"""Summarize the full design, checking keys and certification fields before publication."""

from pathlib import Path
from itertools import product
import json
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parents[1] / "results"


def require_design(frame, keys, levels):
    expected = set(product(*levels))
    actual = set(frame[keys].itertuples(index=False, name=None))
    if actual != expected or len(frame) != len(expected):
        raise ValueError(
            f"Incomplete or duplicated design for {keys}: missing {expected - actual}"
        )


def table(d, cols):
    # Use a local formatter so results do not depend on an optional Markdown package.
    def cell(x):
        if pd.isna(x):
            return "—"
        if isinstance(x, (float, np.floating)):
            return f"{x:.6g}"
        return str(x)

    return [
        "| " + " | ".join(cols) + " |",
        "|" + "|".join(["---"] * len(cols)) + "|",
        *[
            "| " + " | ".join(cell(v) for v in row) + " |"
            for row in d[cols].itertuples(index=False, name=None)
        ],
        "",
    ]


def main():
    rates = pd.read_csv(
        root / "exp1/rates.csv",
        float_precision="round_trip",
        dtype={"certified_decimal": str},
    )
    st = pd.read_csv(
        root / "exp2/stats.csv",
        float_precision="round_trip",
        dtype={"certified_decimal": str},
    )
    poc = pd.read_csv(root / "exp3/poc_table.csv")
    scale = pd.read_csv(root / "exp4/scaling.csv")
    sumstat = pd.read_csv(root / "exp2/summary.csv")
    ref = pd.read_csv(root / "exp1/references.csv")
    witness = json.loads((root / "exp1/witness_verification.json").read_text())
    require_design(
        rates,
        ["T", "r", "K", "family", "cone"],
        [
            [2, 3, 4],
            [2, 4, 6, 8, 10, 12],
            [0, 0.15],
            ["A", "B+", "B-"],
            ["schmudgen", "putinar"],
        ],
    )
    modes = ["cheb_l1_robust", "empirical_unreg", "lipschitz_w1", "sample_split"]
    require_design(
        st,
        ["T", "r", "n", "seed", "mode"],
        [[3, 4], [4, 6, 8, 10, 12], [200, 1000, 5000, 20000], range(30), modes],
    )
    from run_exp3_poc import design as poc_design
    from run_exp4_scaling import METHODS as scale_methods
    from sync_exp2_references import paired_counts

    assert paired_counts(st) == 1200
    assert len(poc) == len(set(poc_design())) and set(
        poc[["T", "n", "method", "r"]].itertuples(index=False, name=None)
    ) == set(poc_design())
    require_design(
        scale, ["T", "r", "method"], [[2, 3, 4, 6, 8, 12, 16], [4, 6], scale_methods]
    )
    ab = pd.read_csv(root / "exp1/tiebreak_ablation.csv")
    require_design(
        ab,
        ["T", "K", "r", "lambda"],
        [[2, 3], [0, 0.15], [4, 6, 8, 10, 12], [0, 1e-5, 1e-4]],
    )
    assert np.allclose(
        ab.raw_value + ab["lambda"] * ab.l1, ab.fit_objective, atol=1e-10, rtol=0
    )
    assert np.allclose(ab.raw_value + ab.repair, ab.cert_value, atol=1e-9, rtol=0)
    chains = scale[scale.method.str.startswith("Chain SOS")]
    finite = st[st["mode"] != "empirical_unreg"]
    for frame in [rates, finite, chains]:
        assert (
            frame[["cert_value", "repair", "primal_residual", "dual_residual"]]
            .notna()
            .all()
            .all()
        )
    assert (st.loc[st["mode"] == "empirical_unreg", "status"] == "unbounded").all()
    assert (poc.certified.eq("Yes") == poc.cert_value.notna()).all()
    assert (sumstat.seeds == 30).all()
    fitted = []
    for keys, k in rates.groupby(["T", "K", "family", "cone"]):
        k = k.sort_values("r")
        x = np.log(k.r)
        coef = -(x - x.mean()) / sum((x - x.mean()) ** 2)
        fit = coef @ np.log(k.excess) if (k.excess > 0).all() else np.nan
        lower = upper = np.nan
        if (k.excess_lower > 0).all():
            lo = np.log(k.excess_lower)
            hi = np.log(k.excess_upper)
            lower = (coef * np.where(coef > 0, lo, hi)).sum()
            upper = (coef * np.where(coef > 0, hi, lo)).sum()
        fitted.append(
            dict(
                zip(["T", "K", "family", "cone"], keys),
                eta=fit,
                eta_lower=lower,
                eta_upper=upper,
            )
        )
    pd.DataFrame(fitted).to_csv(root / "exp1/slopes.csv", index=False)
    fits = pd.DataFrame(fitted)
    lines = [
        "# Certified path-dependent MMOT study",
        "",
        "## Direct SOS gates",
        "",
        "Bernstein has an exact factor-one coefficient dominance identity. Its affine-transfer exponents for the C¹,¹ probe are 0.909 and 0.990. For the Lipschitz probe they are 0.472 and 0.262. The Jackson coefficient exponents for the Lipschitz probe are 0.342 and 0.524. The first-order proof track is supported empirically for the smoother Bernstein transfer. These tests leave first-order decay for general kinked payoffs unresolved. The finite-sweep Asian moment-separation exponents are 0.937 and 0.935 at two and three periods. [Full gate results](stage0_report.md)",
        "",
        "## Exact moments and reference accuracy",
        "",
        "Each fixed-family fit uses all six degrees. The rate interval propagates the rigorous uncertainty in the continuous price. Both moment-matched alternatives at a given degree share the same SDP objective. Their exact reference prices differ. Across degrees the alternative distributions themselves change.",
        "",
    ]
    lines += table(
        fits[(fits.family == "A") & (fits.cone == "schmudgen")],
        ["T", "K", "eta", "eta_lower", "eta_upper"],
    )
    lines += table(
        ref[ref.family == "A"].rename(
            columns={
                "value": "reference",
                "lower": "continuous lower",
                "upper": "continuous upper",
            }
        ),
        ["T", "K", "reference", "continuous lower", "continuous upper"],
    )
    paired = rates.pivot(
        index=["T", "r", "family", "K"], columns="cone", values="cert_value"
    )
    difference = paired.putinar - paired.schmudgen
    lines += [
        f"Across matched cells the repaired Putinar price minus the repaired Schmüdgen price ranged from {difference.min():.4g} to {difference.max():.4g}. The mathematical ordering applies to the exact cone optima. The table reports independently repaired feasible objectives.",
        "",
    ]
    unique = rates[rates.family != "B-"]
    lines += [
        f"The maximum nonconstant static coefficient ℓ₁ norm among the exact-moment solutions was {unique.l1.max():.6g}. The observed optimizer sequence provides no uniform regularity certificate.",
        "",
        f"CLARABEL returned {sum(unique.status == 'optimal')} optimal and {sum(unique.status == 'optimal_inaccurate')} optimal-inaccurate statuses across {len(unique)} distinct exact-moment fits. MOSEK was unavailable. The largest exact-study local repair sum was {unique.repair.max():.6g}. The saved three-period witness needed {witness['repair']:.4g} and returned zero observed local and trajectory violation. Independent verification uses exact rational coefficient residuals, Gram shifts and local cash additions. [Rates](exp1/rates.csv) · [Witness verification](exp1/witness_verification.json)",
        "",
        "## Independent marginal samples",
        "",
        "Each setting uses 30 seeds and δ = 0.05. The unregularized estimator has an unbounded empirical objective in all 1,200 fits because unequal sample means allow cash-neutral linear positions with a negative objective slope. The sample-split estimator uses robust fitting on its training half. A 90% Student interval accompanies each mean excess. Coverage below uses the continuous upper reference, so a successful comparison also covers the unknown population value.",
        "",
    ]
    split = lines.index("## Independent marginal samples")
    abtext = [
        "## Support-exterior tie-break ablation",
        "",
        "The initial support radius is 0.4 and the date-t radius is 0.4 + (t−1)/32. The ℓ₁ penalty controls coefficients over the full certified box. It enters training only. Both prices use true unpenalized population moments. The repaired price includes the independently verified local cash corrections. Strict decrease is checked at every adjacent pair from r=4 through r=12 for each horizon and strike.",
        "",
    ]
    summaries = []
    for weight, g in ab.groupby("lambda"):
        g12 = g[g.r == 12]
        down = sum(
            (k.sort_values("r").cert_value.diff().dropna() < 0).all()
            for _, k in g.groupby(["T", "K"])
        )
        summaries.append(
            {
                "lambda": weight,
                "r12 max l1": g12.l1.max(),
                "r12 max repair": g12.repair.max(),
                "r12 optimal of 4": g12.status.eq("optimal").sum(),
                "optimal of 20": g.status.eq("optimal").sum(),
                "strictly decreasing of 4": down,
            }
        )
    abtext += table(pd.DataFrame(summaries), list(summaries[0]))
    abtext += [
        "[All 60 ablation rows](exp1/tiebreak_ablation.csv) · [Interim diagnostics with Family A raw slopes and Family B information gaps](interim_summary.md)",
        "",
    ]
    lines[split:split] = abtext
    coverage = (
        sumstat.groupby("mode")
        .agg(
            minimum_coverage=("coverage_lower", "min"),
            maximum_coverage=("coverage_lower", "max"),
            groups=("coverage", "size"),
        )
        .reset_index()
    )
    lines += table(coverage, ["mode", "minimum_coverage", "maximum_coverage", "groups"])
    for mode in ["cheb_l1_robust", "lipschitz_w1", "sample_split"]:
        groups = sumstat.loc[sumstat["mode"] == mode]
        norms = groups.pivot(index=["T", "n"], columns="r", values="l1")
        ratios = norms[12] / norms[4]
        curve = groups.pivot(index=["T", "n"], columns="r", values="mean")
        monotone = (curve.diff(axis=1).iloc[:, 1:] <= 0).all(axis=1).sum()
        lines += [
            f"For {mode}, the ratio of the mean coefficient ℓ₁ norm at degree 12 to its value at degree 4 ranged from {ratios.min():.3g} to {ratios.max():.3g} across horizons and sample sizes. Mean excess was nonincreasing across all five degrees in {monotone}/8 settings.",
            "",
        ]
    original = pd.read_csv(root / "exp2/stats.csv.bak", float_precision="round_trip")
    old_prices = original.groupby("T").reference.nunique()
    sync_report = [
        "# Experiment 2 final pairing and reference audit",
        "",
        "The 90-minute rule selected the complete design. Every one of the 40 horizon/degree/sample-size configurations contains seeds 0 through 29. Each of the 1,200 seed groups has all four modes. In particular, T=3, r=12 has all four modes for seeds 16 and 17 at each of the four sample sizes.",
        "",
        "The original merged table is preserved in stats.csv.bak. The deterministic synchronization used the Family A strike-zero rows of exp1/rates.csv. All price, error and coverage comparisons in the final table use those brackets.",
        "",
    ]
    canon = (
        st[["T", "reference", "reference_lower", "reference_upper"]]
        .drop_duplicates()
        .copy()
    )
    canon["distinct references before sync"] = canon["T"].map(old_prices)
    sync_report += table(canon, list(canon.columns))
    sync_report += table(
        coverage, ["mode", "minimum_coverage", "maximum_coverage", "groups"]
    )
    (root / "exp2/summary.md").write_text("\n".join(sync_report) + "\n")
    selected = sumstat[
        (sumstat["T"] == 3)
        & (sumstat.r.isin([4, 12]))
        & (sumstat.n.isin([200, 20000]))
        & (sumstat["mode"] != "empirical_unreg")
    ]
    lines += table(
        selected,
        [
            "n",
            "r",
            "mode",
            "mean",
            "median",
            "ci90_lo",
            "ci90_hi",
            "l1",
            "derivative_norm",
        ],
    )
    lines += [
        f"The {len(finite)} finite fits had maximum repair {finite.repair.max():.6g}. A sign-preserving two-component martingale family gives a separate fixed-horizon Le Cam lower bound of order n⁻¹ᐟ² under independent marginal sampling. [Construction](../README.md#mathematical-scope) Even 30 successes in 30 trials have a two-sided exact 95% binomial lower endpoint of about 0.884. [All statistical cells](exp2/stats.csv) · [Grouped estimates](exp2/summary.csv)",
        "",
        "## Price of certification",
        "",
        "PGD reports an observed lower bound on the repair required. The neural certificate separately covers the full path box with a dyadic grid and spectral-norm bounds. Finite-sample certificates include their statistical allowance.",
        "",
    ]
    lines += table(
        poc,
        [
            "T",
            "n",
            "Method",
            "raw_value",
            "pgd_violation",
            "cert_value",
            "poc",
            "certified",
        ],
    )
    lines += [
        "The CSV includes separate solve and verification times and continuous-reference uncertainty in PoC. [Full comparison](exp3/poc_table.csv)",
        "",
        "## Horizon scaling",
        "",
        "The dense run has a 120-second end-to-end deadline and an 8 GiB per-process memory limit. Packed storage counts independent Gram entries. Zero-dimensional product slots below their generator degree contribute no entries. The order convention caps the local certificate degree at the next even integer at least r. The split terminal blocks share one cash repair.",
        "",
    ]
    lines += table(
        chains[chains["T"].isin([2, 4, 8, 16])],
        [
            "T",
            "r",
            "cone",
            "variables",
            "max_psd",
            "gram_floats",
            "wall_seconds",
            "iteration_seconds",
            "verify_seconds",
            "repair",
        ],
    )
    for r, g in scale[scale.method == "Dense SOS"].groupby("r"):
        exits = g[~g.status.isin(["optimal", "optimal_inaccurate"])]
        labels = ", ".join(
            f"T={t} ({st})"
            for t, st in exits[["T", "status"]].itertuples(index=False, name=None)
        )
        lines += [f"Dense degree {r} resource or solver exits: {labels or 'none'}.", ""]
    counts = scale.groupby(["method", "status"]).size().rename("cells").reset_index()
    lines += table(counts, ["method", "status", "cells"])
    lines += [
        "The chain shares value-polynomial coefficients only between neighboring dates. Its local Schur block graph has temporal bandwidth one. A fixed-order interior date adds a fixed number of Gram entries. The order dependence of that count is O(r⁶). [Complete scaling data and solver iteration logs](exp4/scaling.csv)",
        "",
        "## Figures",
        "",
        "[Certificate rates](figures/fig1_rates.pdf) · [Statistical rates and regularity](figures/fig2_stats_decoupling.pdf) · [Four-period statistical results](figures/fig2_stats_decoupling_T4.pdf) · [Price of certification](figures/fig3_poc.pdf) · [Horizon scaling](figures/fig4_scaling.pdf)",
    ]
    import platform
    from importlib.metadata import version
    import sys

    sys.path.insert(0, str(root.parent))
    from mmot_sos.marginals import family_a_order, RADIUS, STEP

    check = family_a_order(16)
    metadata = dict(
        python=platform.python_version(),
        system=platform.platform(),
        packages={
            p: version(p)
            for p in [
                "numpy",
                "scipy",
                "pandas",
                "cvxpy",
                "clarabel",
                "highspy",
                "sympy",
                "matplotlib",
            ]
        },
        solver="CLARABEL",
        solver_fallback="MOSEK unavailable",
        confidence_delta=0.05,
        family_a_initial_radius=str(RADIUS),
        family_a_increment=str(STEP),
        family_a_support_radius_t16=str(RADIUS + 15 * STEP),
        minimum_call_gap=check[0],
        smallest_strict_order_witness=check[1],
        statistical_seeds=list(range(30)),
        audit_seed=2027,
        poc_sample_seed=2027,
        poc_orders=[6, 8],
        exact_tie_break=1e-4,
        scaling_orders=[4, 6],
        certificate_precision_decimal_digits=55,
        dense_deadline_seconds=120,
        dense_address_limit_gib=8,
    )
    (root / "run_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    (root / "final_report.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
