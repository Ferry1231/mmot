"""E0. Full information, empirical raw samples, and matched moment baselines."""

from common import OUT, ROOT, cap_fields, fit, pool, save, F, pd
from functools import lru_cache
from itertools import product
from mmot_sos.revision_math import jensen_a, sample_jensen
from mmot_sos.revision_models import MomentStaticSOS
from mmot_sos.marginals import family_a_samples, family_a_moments, sample_moments
from mmot_sos.certifier import upward

orders = (4, 6, 8, 10, 12)


@lru_cache(40)
def model(T, r, K, mode):
    return MomentStaticSOS(T, r, K, mode=mode)


def batch(config):
    T, K, n, seed = config
    meta = dict(family="A", T=T, K=float(K), n=n, seed=seed)
    if n:
        x = family_a_samples(T, n, seed)
        half = n // 2
        raw, slack, price = sample_jensen(x, K)
        rows = [
            meta
            | dict(
                method="Sample Jensen",
                information="raw samples",
                mode="hoeffding",
                r=0,
                raw_exact=str(raw),
                stat_margin=str(slack),
                status="analytic",
            )
            | cap_fields(price, 1 + abs(K))
        ]
        full, train, test = [sample_moments(a, 12) for a in [x, x[:half], x[half:]]]
        modes = ["cheb_l1_robust", "lipschitz_w1", "sample_split"]
    else:
        v = jensen_a(T, K)
        rows = [
            meta
            | dict(
                method="Exact Jensen",
                information="full marginals",
                r=0,
                mode="exact",
                raw_exact=str(v),
                status="analytic",
            )
            | cap_fields(upward(v), 1 + abs(K))
        ]
        full = family_a_moments(T, 12)
        modes = ["exact"]
    for r, mode in product(orders, modes):
        split = mode == "sample_split"
        record, _, _ = fit(
            model(T, r, K, mode),
            (train if split else full)[:, : r + 1],
            1 + abs(K),
            half if split else (n or None),
            test[:, : r + 1] if split else None,
        )
        rows.append(
            meta
            | dict(
                method="Univariate static SOS",
                mode=mode,
                r=r,
                information="sample moments" if n else "population moments",
            )
            | record
        )
    return rows


def long_horizon_archive():
    scaling = pd.read_csv(
        ROOT / "results/exp4/scaling.csv",
        dtype={"certified_decimal": str},
        float_precision="round_trip",
    )
    return [
        dict(
            family="A",
            T=d["T"],
            K=0,
            r=d["r"],
            n=0,
            seed=-1,
            method="Archived Chain SOS",
            mode="exact",
            cone=d["cone"],
            source="exp4/scaling.csv (training-only tie-break 1e-4)",
            status=d["status"],
            information="population moments (archive)",
        )
        | cap_fields(d["certified_decimal"], 1)
        for d in scaling[
            scaling["T"].isin([8, 16]) & scaling.method.str.startswith("Chain SOS")
        ].to_dict("records")
    ]


def main():
    refs = pd.read_csv(
        ROOT / "results/exp1/rates.csv",
        float_precision="round_trip",
        dtype={"certified_decimal": str},
    ).query("family=='A'")
    cases = list(product([2, 3, 4], [F(0), F(3, 20)], [0], [-1])) + [
        (t, F(0), 0, -1) for t in [8, 16]
    ]
    cases += list(product([3, 4], [F(0)], [200, 1000, 5000, 20000], range(30)))
    rows = []
    for group in pool(batch, cases, 32):
        rows.extend(group)
    for d in refs.to_dict("records"):
        rows.append(
            dict(
                T=d["T"],
                K=d["K"],
                r=d["r"],
                mode="exact",
                method="Archived Chain SOS",
                n=0,
                seed=-1,
                cone=d["cone"],
                status=d["status"],
                information="population moments (archive)",
                source="exp1/rates.csv",
            )
            | cap_fields(d["certified_decimal"], 1 + F(str(d["K"])))
        )
    stats = pd.read_csv(
        ROOT / "results/exp2/stats.csv",
        float_precision="round_trip",
        dtype={"certified_decimal": str},
    )
    for d in stats.to_dict("records"):
        row = {k: d[k] for k in ["T", "n", "seed", "r", "mode", "status"]}
        rows.append(
            row
            | dict(
                K=0,
                method="Archived Chain SOS",
                cone="schmudgen",
                source="exp2/stats.csv",
                information="sample moments (archive)",
            )
            | (
                cap_fields(d["certified_decimal"], 1)
                if pd.notna(d["certified_decimal"])
                else {}
            )
        )
    rows.extend(long_horizon_archive())
    for d in rows:
        d["family"] = "A"
        sub = refs[(refs["T"] == d["T"]) & (refs.K == d["K"])]
        if len(sub):
            for k in ["reference", "reference_lower", "reference_upper"]:
                d[k] = sub[k].iloc[0]
    save(rows, "e0_familyA_baselines.csv")
    snippets = []
    for file, start, end in [
        ("scripts/reference_tables.py", "            raw = fine[", "        else:"),
        (
            "scripts/sync_exp2_references.py",
            "    canonical =",
            "    assert np.array_equal",
        ),
        ("mmot_sos/reference.py", "    theta =", "    return info | dict"),
        ("mmot_sos/marginals.py", "def beta_call", "def family_a_order"),
    ]:
        source = (ROOT / file).read_text()
        a = source.find(start)
        b = source.find(end, a + 1)
        if a >= 0 and b >= 0:
            snippets.append(file + "\n\n```python\n" + source[a:b].rstrip() + "\n```")
    (OUT / "e0_reference_provenance.md").write_text(
        """# Family A reference provenance

The initial Beta(5,5) density on the unit interval is 630 u⁴(1−u)⁴. Its affine image has radius 2/5. Date t is its convolution with t−1 symmetric increments of size 1/32. beta_call integrates the positive part exactly on each shifted polynomial piece. expected_abs uses two calls minus the mean displacement. Averaging over dates gives the full-marginal Jensen upper bound. Revision strikes use 3/20 exactly. Archived 0.15 inputs passed through Fraction(binary64); the final binary upper endpoint includes outward rounding.

scripts/refine_references.py optimizes the discrete (price, running sum) grid by column generation and checks all reduced costs. scripts/reference_tables.py selects the finest successful subdivision per horizon/strike and clips its estimated value to the continuous bracket. A discrete optimum alone does not bracket the continuous model. scripts/continuous_reference.py and mmot_sos/reference.py decompose the initial Beta density into positive cell components, lift integer mean-preserving subflows with a common independent offset, and certify the residual laws in convex order. Conditional Jensen gives a lower bound for the residual coupling. The sum yields a feasible continuous lower guarantee. The upper endpoint is the independent pointwise Jensen majorant. results/exp1/continuous_brackets.csv retains the rational endpoints. scripts/sync_exp2_references.py copies the strike-zero Family A triple uniformly from rates.csv by T; the experimental reference column is a point estimate.

Only T≤4 has archived exp1 reference prices. T=8,16 additionally use the sealed exp4/scaling.csv exact-moment chain certificates at r=4,6 (training-only tie-break 1e-4). Higher-order long-horizon chain results are unavailable in the sealed sweeps. Each separable baseline has its own two 1D interval constraints and cash account per date, assembled as a block diagonal optimization of the sum. Statistical objectives use the original joint confidence radii and split. Archived chain rows retain their original certificates and numerical status. All newly solved rows use strict rational verification.

## Verbatim implementation excerpts

"""
        + "\n\n".join(snippets)
        + "\n"
    )
    print("E0", len(rows), flush=True)


if __name__ == "__main__":
    main()
