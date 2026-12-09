"""Matched-seed E3 estimator, with separate projected plug-in and population prices."""

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from decimal import localcontext, ROUND_CEILING
from functools import lru_cache
from itertools import product, combinations
from time import perf_counter
import json, sys, os
from common import OUT, F, cap_fields, fit, pd, save
from r3_laws import case, moments, samples, jensen
from mmot_sos.sdp_builder import ChainSDP
from mmot_sos.revision_models import ChainBernsteinLP, MomentStaticSOS
from mmot_sos.marginals import cheb_power, sample_moments
from mmot_sos.revision_math import sample_jensen, convex_order_proj
from mmot_sos.certifier import upward, coefficients, audit_function
from mmot_sos.revision_witness import export_witness
from scipy.stats import beta
import numpy as np
from numpy.polynomial import chebyshev as C

DEGREES = (6, 8)
FAMILIES = ("H1", "H1-cont", "H2a", "A")
KEYS = ["family", "T", "r", "n", "method"]
PARTS = OUT / "r3_stat_parts"
PARETO_N = 5000


@lru_cache(None)
def refs(f, t):
    c = (
        case(f, t)
        if f != "H1-cont"
        else next(
            x
            for x in json.loads((OUT / "e1_h1_cont_references.json").read_text())
            if x["T"] == t
        )
    )
    return F(c["ref_lower"]), F(c["ref_upper"])


def rational_moments(cols, r):
    rows = []
    for col in cols:
        groups = defaultdict(list)
        for v in col:
            groups[v.denominator].append(v.numerator)
        sums = [F(len(col))] + [F(0)] * r
        for d, nums in groups.items():
            x = np.array(nums, dtype=object)
            power = x
            for j in range(1, r + 1):
                sums[j] += F(sum(power), d**j)
                if j < r:
                    power = power * x
        rows.append(
            [sum(a * v for a, v in zip(p, sums)) / len(col) for p in cheb_power(r)]
        )
    return np.array(rows, dtype=object)


@lru_cache(maxsize=18)
def model_for(kind, t, r, method, n):
    mode = (
        method
        if method in ("sample_split", "lipschitz_w1", "cheb_l1_robust")
        else ("cheb_l1_robust" if n else "exact")
    )
    if method in ("convex_order_proj_plugin", "common_mean_plugin"):
        mode = "exact"
    if method.startswith("chain_bernstein"):
        return ChainBernsteinLP(t, r, payoff=kind, mode=mode)
    cls = MomentStaticSOS if method.startswith("moment_static") else ChainSDP
    return cls(
        t, r, payoff=kind, mode=mode, static_only=method.startswith("static_only")
    )


def global_audit(model, raw):
    st = dict(model=model, w=raw["w"])
    ph = [coefficients(st, "phi", j + 1) for j in range(model.T)]
    hs = (
        []
        if model.univariate or model.static_only
        else [coefficients(st, "h", j + 1) for j in range(model.T - 1)]
    )

    def gap(z):
        s = z.cumsum(axis=1) / np.arange(1, model.T + 1)
        a = np.abs(s[:, -1])
        out = a if model.payoff == "straddle" else np.maximum(0, 0.25 - a)
        for j, p in enumerate(ph):
            out -= C.chebval(z[:, j], p)
        for j, h in enumerate(hs):
            hval = (
                C.chebval(z[:, j], h)
                if h.ndim == 1
                else C.chebval2d(z[:, j], s[:, j], h)
            )
            out -= hval * (z[:, j + 1] - z[:, j])
        return out

    return audit_function(
        gap, [-1] * model.T, [1] * model.T, np.random.default_rng(2027), 100000, 200
    )


def compute(job):
    f, t, n, seed = job
    kind = case(f, t)["kind"]
    cap = 1 if kind == "straddle" else F(1, 4)
    lo, hi = refs(f, t)
    rows = []
    data = samples(f, t, n, seed) if n else None
    maxr = max(DEGREES)
    if n:
        empirical = sample_moments(data, maxr)
        train = sample_moments(data[: n // 2], maxr)
        hold = 2 * empirical - train
        proj, dist = convex_order_proj(data)
        projected = rational_moments(proj.T, maxr)
        target = sum(empirical[:, 1]) / t
        shifted = [
            [F(v) + target - m[1] for v in col] for col, m in zip(data.T, empirical)
        ]
        assert all(min(x) >= -1 and max(x) <= 1 for x in shifted)
        common = rational_moments(shifted, maxr)
    for r in DEGREES:
        header = dict(
            family=f,
            T=t,
            r=r,
            n=n,
            seed=seed,
            ref_lower=float(lo),
            ref_upper=float(hi),
            payoff_cap=float(cap),
        )
        methods = ["cheb_l1_robust", "lipschitz_w1", "sample_split"] if n else ["exact"]
        methods += ["chain_bernstein_lp_l1", "static_only_sos_l1"]
        if kind == "straddle":
            methods += [
                "moment_static_sos_l1",
                "sample_jensen" if n else "exact_jensen",
            ]
        if n:
            methods += ["common_mean_plugin", "convex_order_proj_plugin"]
        for method in methods:
            head = header | dict(method=method)
            if method.endswith("jensen"):
                tic = perf_counter()
                raw, slack, bound = (
                    sample_jensen(data)
                    if n
                    else (jensen(f, t), 0, upward(jensen(f, t)))
                )
                rows.append(
                    head
                    | cap_fields(bound, cap)
                    | dict(
                        raw_value=float(raw),
                        stat_margin=float(slack),
                        status="analytic",
                        solve_seconds=perf_counter() - tic,
                        verify_seconds=0,
                        repair_delta_actual=0,
                        repair_delta_theoretical=0,
                        observed_max_pgd_violation=0,
                        verification="exact_inequality",
                    )
                )
                continue
            src = (
                (
                    train
                    if method == "sample_split"
                    else projected
                    if method == "convex_order_proj_plugin"
                    else common
                    if method == "common_mean_plugin"
                    else empirical
                )[:, : r + 1]
                if n
                else moments(f, t, r)
            )
            model = model_for(kind, t, r, method, bool(n))
            model.problem._solver_cache.clear()
            split = method == "sample_split"
            witness = (f, t, r, n, seed, method) == (
                "H1-cont",
                3,
                6,
                5000,
                0,
                "cheb_l1_robust",
            )
            try:
                tic = perf_counter()
                rec, raw, cert = fit(
                    model,
                    src,
                    cap,
                    n // 2 if split else n or None,
                    hold[:, : r + 1] if split else None,
                    details=witness,
                )
            except Exception as exc:
                rec = dict(
                    status="solver_error",
                    reason=repr(exc),
                    solve_seconds=perf_counter() - tic,
                )
                raw = cert = None
            if cert is not None and cert.get("status") == "verified":
                rec["repair_delta_actual"] = float(F(cert["repair_actual_exact"]))
                rec["repair_delta_theoretical"] = float(
                    sum(
                        F(q["delta"])
                        for q in cert["repair_ledger"]
                        if q["field"] == "phi"
                    )
                )
                if (not n or (n == PARETO_N and seed < 10)) and not method.endswith(
                    "_plugin"
                ):
                    rec["observed_max_pgd_violation"] = global_audit(model, raw)
                if witness:
                    doc = export_witness(model, raw, cert, src, [], data)
                    doc["population"] = (
                        "H1 with independent shared centered Beta(5,5) radius 1/25"
                    )
                    (OUT / "witness_h1_cont_sample.json").write_text(
                        json.dumps(doc, separators=(",", ":")) + "\n"
                    )
            if method.endswith("_plugin"):
                plug = rec.pop("cert_value", None)
                rec.pop("capped_cert_value", None)
                decimal = rec.pop("certified_decimal", None)
                rec.update(
                    plugin_value=plug,
                    plugin_covered_ref_upper=int(F(decimal) >= hi) if decimal else 0,
                )
                if method == "convex_order_proj_plugin":
                    adjusted = rec.copy()
                    if decimal is not None:
                        lips = [
                            sum(
                                j * j * abs(F(raw["w"][idx]))
                                for j, idx in enumerate(model.fields["phi", i + 1][0])
                            )
                            for i in range(t)
                        ]
                        with localcontext() as ctx:
                            ctx.prec = 55
                            ctx.rounding = ROUND_CEILING
                            radius = (
                                (2 * upward(40 * t).ln().next_plus() / n)
                                .sqrt()
                                .next_plus()
                            )
                            margin = upward(
                                sum(a * b for a, b in zip(lips, dist))
                            ) + radius * upward(sum(lips))
                            adjusted.update(
                                cap_fields(upward(F(decimal)) + margin, cap),
                                stat_margin=float(margin),
                                projection_w1=json.dumps(list(map(str, dist))),
                            )
                    rows.append(head | adjusted | dict(method="convex_order_proj_cert"))
            rows.append(head | rec)
    for row in rows:
        if row.get("certified_decimal"):
            row["covered_ref_upper"] = int(F(row["certified_decimal"]) >= hi)
    return rows


def filename(job):
    return PARTS / ("%s_T%d_n%d_s%d.csv" % job)


def persist(job):
    name = filename(job)
    if not name.exists():
        data = compute(job)
        tmp = name.with_suffix(".tmp")
        pd.DataFrame(data).to_csv(tmp, index=False)
        tmp.replace(name)
    return str(name)


def summarize(d):
    base = d[d.method == "cheb_l1_robust"][KEYS[:-1] + ["seed", "cert_value"]].rename(
        columns={"cert_value": "anchor"}
    )
    rows = []
    for key, g in d.merge(
        base, on=KEYS[:-1] + ["seed"], how="left", validate="many_to_one"
    ).groupby(KEYS):
        values = g["plugin_value"] if key[-1].endswith("_plugin") else g.cert_value
        coverage = (
            g.plugin_covered_ref_upper
            if key[-1].endswith("_plugin")
            else g.covered_ref_upper
        )
        count = len(g)
        x = int(coverage.fillna(0).sum())
        diff = (values - g.anchor).dropna()
        rows.append(
            dict(zip(KEYS, key))
            | dict(
                seeds=count,
                available=values.count(),
                covered=x,
                coverage=x / count,
                cp95_low=beta.ppf(0.025, x, count - x + 1) if x else 0,
                cp95_high=beta.ppf(0.975, x + 1, count - x) if x < count else 1,
                mean_value=values.mean(),
                median_value=values.median(),
                paired_valid=len(diff),
                paired_mean_minus_cheb=diff.mean(),
                paired_median_minus_cheb=diff.median(),
                status_counts=json.dumps(
                    g.status.value_counts().to_dict(), sort_keys=True
                ),
            )
        )
    return rows


def jobs():
    return [
        (f, t, n, i)
        for n in (0, 5000, 200, 1000, 20000)
        for i in range(30 if n else 1)
        for f, t in product(FAMILIES, (3, 4))
        if (n == 0 or i < (30 if f == "A" and t == 3 else 20))
        and (f != "A" or t == 3 or n in (0, 5000) and i < 10)
    ]


def main():
    started = perf_counter()
    PARTS.mkdir(exist_ok=True)
    with ProcessPoolExecutor(int(os.getenv("R3_STAT_WORKERS", "48"))) as pool:
        futures = [pool.submit(persist, j) for j in jobs() if not filename(j).exists()]
        for i, fut in enumerate(as_completed(futures), 1):
            fut.result()
            if i % 30 == 0:
                print(i, len(futures), perf_counter() - started, flush=True)
    aggregate()
    print("wall_seconds", perf_counter() - started, flush=True)


def aggregate():
    refs.cache_clear()
    d = pd.concat(
        [
            pd.read_csv(
                filename(j),
                dtype={"certified_decimal": str},
                float_precision="round_trip",
            )
            for j in jobs()
        ],
        ignore_index=True,
    )
    for (f, t), g in d.groupby(["family", "T"]):
        lo, hi = refs(f, t)
        d.loc[g.index, "ref_lower"] = float(lo)
        d.loc[g.index, "ref_upper"] = float(hi)
        for idx, val in g.certified_decimal.dropna().items():
            d.at[idx, "covered_ref_upper"] = int(F(val) >= hi)
        for idx, val in g.plugin_value.dropna().items():
            d.at[idx, "plugin_covered_ref_upper"] = int(F(val) >= hi)
    d["n_holdout"] = np.where(d.method == "sample_split", d.n // 2, 0)
    d["price_type"] = np.where(
        d.method.str.endswith("_plugin"), "uncertified_plugin", "population_upper"
    )
    d["verification_scope"] = np.where(
        d.method.str.endswith("_plugin"), "pathwise_only", "population_and_pathwise"
    )
    d.loc[d.cert_value.isna() & d.plugin_value.isna(), "verification_scope"] = (
        "no_price"
    )

    floors = d[d.method == "exact"][["family", "T", "r", "cert_value"]].rename(
        columns={"cert_value": "exact_moment_r_value"}
    )
    d = d.merge(floors, on=["family", "T", "r"], validate="many_to_one")
    main = d[(d.n > 0) & ~((d.family == "A") & (d["T"] == 4))]
    save(main, "e3_stats_upgraded.csv")
    save(summarize(main), "e3_stats_summary.csv")
    pairs = []
    for key, g in main.groupby(KEYS[:-1]):
        prices = g.assign(value=g.cert_value.fillna(g.plugin_value)).pivot(
            index="seed", columns="method", values="value"
        )
        for first, second in combinations(prices.columns, 2):
            diff = (prices[first] - prices[second]).dropna()
            pairs.append(
                dict(zip(KEYS[:-1], key))
                | dict(
                    first=first,
                    second=second,
                    n_planned=len(prices),
                    n_matched=len(diff),
                    mean_first_minus_second=diff.mean(),
                    median_first_minus_second=diff.median(),
                )
            )
    save(pairs, "e3_paired_differences.csv")


if __name__ == "__main__":
    aggregate() if "aggregate" in sys.argv else main()
