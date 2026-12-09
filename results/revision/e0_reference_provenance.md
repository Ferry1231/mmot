# Family A reference provenance

The initial Beta(5,5) density on the unit interval is 630 u⁴(1−u)⁴. Its affine image has radius 2/5. Date t is its convolution with t−1 symmetric increments of size 1/32. beta_call integrates the positive part exactly on each shifted polynomial piece. expected_abs uses two calls minus the mean displacement. Averaging over dates gives the full-marginal Jensen upper bound. Revision strikes use 3/20 exactly. Archived 0.15 inputs passed through Fraction(binary64); the final binary upper endpoint includes outward rounding.

scripts/refine_references.py optimizes the discrete (price, running sum) grid by column generation and checks all reduced costs. scripts/reference_tables.py selects the finest successful subdivision per horizon/strike and clips its estimated value to the continuous bracket. A discrete optimum alone does not bracket the continuous model. scripts/continuous_reference.py and mmot_sos/reference.py decompose the initial Beta density into positive cell components, lift integer mean-preserving subflows with a common independent offset, and certify the residual laws in convex order. Conditional Jensen gives a lower bound for the residual coupling. The sum yields a feasible continuous lower guarantee. The upper endpoint is the independent pointwise Jensen majorant. results/exp1/continuous_brackets.csv retains the rational endpoints. scripts/sync_exp2_references.py copies the strike-zero Family A triple uniformly from rates.csv by T; the experimental reference column is a point estimate.

Only T≤4 has archived exp1 reference prices. T=8,16 additionally use the sealed exp4/scaling.csv exact-moment chain certificates at r=4,6 (training-only tie-break 1e-4). Higher-order long-horizon chain results are unavailable in the sealed sweeps. Each separable baseline has its own two 1D interval constraints and cash account per date, assembled as a block diagonal optimization of the sum. Statistical objectives use the original joint confidence radii and split. Archived chain rows retain their original certificates and numerical status. All newly solved rows use strict rational verification.

## Verbatim implementation excerpts

scripts/reference_tables.py

```python
            raw = fine[(fine["T"] == t) & (fine.K == k)].iloc[0].to_dict()
            box = intervals.loc[t, k]
            estimate = np.clip(raw["value"], box.lower, box.upper)
            rows.append(
                old
                | raw
                | dict(
                    value=estimate,
                    grid_value=raw["value"],
                    lower=box.lower,
                    upper=box.upper,
                    exact_lower=box.exact_lower,
                    exact_upper=box.exact_upper,
                    bracket="rational continuous martingale lower witness / Jensen upper bound",
                )
            )
```

scripts/sync_exp2_references.py

```python
    canonical = (
        read(ROOT / "exp1/rates.csv")
        .query("family=='A' and K==0")[["T", *COLS]]
        .drop_duplicates()
    )
    if not canonical["T"].is_unique:
        raise ValueError("Conflicting reference brackets in Exp 1")
    refs = canonical.set_index("T")
    d = old.copy()
    for col in COLS:
        d[col] = d["T"].map(refs[col])
    assert d[COLS].notna().all().all()
    for suffix, ref in [
        ("", "reference"),
        ("_lower", "reference_upper"),
        ("_upper", "reference_lower"),
    ]:
        d["excess" + suffix] = d.cert_value - d[ref]
        d["coverage" + suffix] = (d.cert_value >= d[ref]).astype(int)
    assert d.groupby("T")[COLS].nunique().eq(1).all().all()
```

mmot_sos/marginals.py

```python
def beta_call(shift, strike):
    """Exact E[(X+shift-K)+] for compact scaled Beta(5,5)."""
    strike = F(strike)
    u = max(F(0), min(F(1), (strike - shift + RADIUS) / (2 * RADIUS)))
    return 630 * sum(
        (-1) ** j
        * comb(4, j)
        * (
            (shift - RADIUS - strike) * (1 - u ** (5 + j)) / (5 + j)
            + 2 * RADIUS * (1 - u ** (6 + j)) / (6 + j)
        )
        for j in range(5)
    )


def expected_abs(shift, K):
    return 2 * beta_call(shift, K) - shift + F(K)


@lru_cache(None)
def continuous_bracket(T, K):
    """Feasible diffusion below, Jensen's triangle majorant above, in exact rationals."""
    lower = sum(
        expected_abs(
            sum((T - i - 1) * sign * STEP for i, sign in enumerate(path)) / T, K
        )
        for path in product([-1, 1], repeat=T - 1)
    ) / 2 ** (T - 1)
    upper = (
        sum(p * expected_abs(s, K) for t in range(1, T + 1) for s, p in shifts(t)) / T
    )
    return lower, upper
```

mmot_sos/reference.py

```python
    theta = valid_fraction(weights, q)
    if not 0 <= theta <= 1:
        raise ArithmeticError("infeasible residual sublaw")
    lower = theta * price + sum(
        (p - theta * q[0].get(j, 0)) * abs_cost(j * h - F(K))
        for j, p in weights[0].items()
    )
```
