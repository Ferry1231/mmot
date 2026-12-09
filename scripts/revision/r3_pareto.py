"""Neural tuning on exact populations; full-marginal/observation Pareto comparators."""

from bisect import bisect_right
from itertools import product
from time import perf_counter
import sys, os
from concurrent.futures import as_completed, ProcessPoolExecutor
from common import OUT, F, pd, save, cap_fields
from r3_laws import case, samples, mixture, call
from r3_stats import refs, FAMILIES, filename
from r3_neural import train, neural_bound
from mmot_sos.baselines import fitted_grid, lp_strategy, entropic
from mmot_sos.grid import state_grid
from mmot_sos.marginals import Law
from mmot_sos.certifier import audit_function
from mmot_sos.revision_math import payoff_value
import numpy as np

PARTS = OUT / "r3_pareto_parts"


def exact_call(f, t, j, k):
    laws, b = mixture(f, t)
    return sum(w * call(x, k, b) for x, w in laws[j])


def empirical_call(col):
    xs = sorted(map(F, col))
    sums = [F(0)]
    for x in xs:
        sums.append(sums[-1] + x)

    def ev(k):
        i = bisect_right(xs, k)
        return (sums[-1] - sums[i] - (len(xs) - i) * k) / len(xs)

    return ev, sums[-1] / len(xs)


def static_price(f, t, net, data):
    out = F(0)
    for j, nn in enumerate(net["phi"]):
        A, b, c, e = nn.par
        out += F(e[0])
        cal, mean = (
            empirical_call(data[:, j])
            if data is not None
            else (lambda k: exact_call(f, t, j, k), F(0))
        )
        for a, d, w in zip(A[0], b, c):
            a, d, w = map(F, (a, d, w))
            if not a:
                v = max(0, d)
            else:
                k = -d / a
                v = a * cal(k) if a > 0 else -a * (cal(k) + k - mean)
            out += w * v
    return out


def audit(st, kind, t):
    return audit_function(
        lambda z: payoff_value(z.mean(axis=1), kind) - st["price"](z),
        [-1] * t,
        [1] * t,
        np.random.default_rng(2027),
        100000,
        200,
    )


def grid_laws(f, t, data):
    if f == "A":
        return fitted_grid(t, data, stride=2)
    laws, b = mixture(f, t)
    offsets = [F(0)] if not b else [F(-1, 32), F(0), F(1, 32)]
    if b:
        # Nearest-bin Beta masses (polynomial CDF), pooled and symmetrized for samples.
        if data is None:
            from math import comb

            u = (F(-1, 64) + b) / (2 * b)
            left = sum(
                630 * (-1) ** i * comb(4, i) * u ** (5 + i) / (5 + i) for i in range(5)
            )
            pzero = float(1 - 2 * left)
        else:
            noise = []
            for j, l in enumerate(laws):
                centers = np.array([float(x) for x, w in l])
                noise.extend(np.min(abs(data[:, j, None] - centers), axis=1))
            pzero = float(np.mean(np.array(noise) < 1 / 64))
        noise_p = [(1 - pzero) / 2, pzero, (1 - pzero) / 2]
    else:
        noise_p = [1.0]
    out = []
    for j, l in enumerate(laws):
        if j == t - 1 and data is not None:
            a = float(l[-1][0])
            p = np.mean(abs(data[:, j]) > a / 2)
            l = [(l[0][0], p / 2), (F(0), 1 - p), (l[-1][0], p / 2)]
        pts = sorted(
            (float(x + u), float(w) * p) for x, w in l for u, p in zip(offsets, noise_p)
        )
        out.append(Law(np.array([x for x, _ in pts]), np.array([w for _, w in pts])))
    return out


def grid_price(f, t, g, st, data):
    if data is not None:
        return sum(
            np.mean(np.interp(data[:, j], l.x, p))
            for j, (l, p) in enumerate(zip(g.laws, st["phi"]))
        )
    total = 0.0
    for j, (l, p) in enumerate(zip(g.laws, st["phi"])):
        slopes = np.r_[0, np.diff(p) / np.diff(l.x), 0]
        total += p[0] + np.diff(slopes) @ np.array(
            [float(exact_call(f, t, j, F(k))) for k in l.x]
        )
    return total


def neural_cell(f, t, n, seed, penalty, steps, tuning=False):
    kind = case(f, t)["kind"]
    data = samples(f, t, n, seed) if n else None
    obs = samples(f, t, 32768, 2028) if data is None else data
    tic = perf_counter()
    net, meta = train(t, 0, obs, kind, penalty, 2027 + max(seed, 0), steps)
    train_sec = perf_counter() - tic
    tic = perf_counter()
    raw = static_price(f, t, net, data)
    pgd = audit(net, kind, t)
    cert = neural_bound(net, raw, t, 0, kind, n=n or None)
    lip = float(cert["lipschitz_bound"])
    return dict(
        family=f,
        T=t,
        n=n,
        seed=seed,
        r=0,
        method="neural_mot",
        penalty=penalty,
        steps=steps,
        status="trained",
        verification="interval_and_spectral",
        raw_value=float(raw),
        observed_max_pgd_violation=pgd,
        solve_seconds=train_sec,
        verify_seconds=perf_counter() - tic,
        lipschitz_bound=lip,
        selection_score=pgd + lip / (int(cert["grid_size"]) - 1),
        grid_repair=float(cert["grid_repair"]),
        stat_margin=float(cert["statistical_margin"]),
    ) | cap_fields(cert["certified_decimal"], 1 if kind == "straddle" else F(1, 4))


def tune(job):
    f, t, p, s = job
    name = PARTS / f"tune_{f}_{t}_{p}_{s}.csv"
    if not name.exists():
        save([neural_cell(f, t, 0, -1, p, s, True)], name.relative_to(OUT))
    return (
        pd.read_csv(
            name, dtype={"certified_decimal": str}, float_precision="round_trip"
        )
        .iloc[0]
        .to_dict()
    )


def full(job):
    f, t, n, seed, p, steps = job
    name = PARTS / f"full_{f}_{t}_{n}_{seed}.csv"
    if name.exists():
        return
    kind = case(f, t)["kind"]
    cap = 1 if kind == "straddle" else F(1, 4)
    head = dict(family=f, T=t, n=n, seed=seed, r=0)
    if n:
        rows = [neural_cell(*job)]
    else:
        row = (
            pd.read_csv(
                PARTS / f"tune_{f}_{t}_{p}_{steps}.csv",
                dtype={"certified_decimal": str},
                float_precision="round_trip",
            )
            .iloc[0]
            .to_dict()
        )
        row.update(head)
        rows = [row]
    rows.append(
        head
        | dict(
            method="trivial_constant",
            status="analytic",
            verification="exact_inequality",
            solve_seconds=0,
            verify_seconds=0,
            raw_value=float(cap),
            observed_max_pgd_violation=0,
        )
        | cap_fields(cap, cap)
    )
    data = samples(f, t, n, seed) if n else None
    tic = perf_counter()
    g = state_grid(grid_laws(f, t, data), 0)
    g.cost[g.slices[-1]] = payoff_value(g.states[-1][g.edges[-1][2], 1] / t, kind)
    setup = perf_counter() - tic
    for method, fn in [("grid_lp", lp_strategy), ("structured_entropic", entropic)]:
        tic = perf_counter()
        st, info = fn(g)
        raw = grid_price(f, t, g, st, data)
        solve = perf_counter() - tic + setup
        tic = perf_counter()
        pgd = audit(st, kind, t)
        rows.append(
            head
            | dict(
                method=method,
                raw_value=raw,
                observed_max_pgd_violation=pgd,
                status=info["status"],
                primal_residual=info["primal_residual"],
                solve_seconds=solve,
                verify_seconds=perf_counter() - tic,
            )
        )
    save(rows, name.relative_to(OUT))


def main():
    start = perf_counter()
    PARTS.mkdir(exist_ok=True)
    with ProcessPoolExecutor(int(os.getenv("R3_POC_WORKERS", "20"))) as pool:
        records = list(
            pool.map(tune, product(FAMILIES, [3, 4], [10, 50, 200, 1000], [2000, 6000]))
        )
        d = pd.DataFrame(records)
        d["selected"] = False
        d.loc[d.groupby(["family", "T"]).selection_score.idxmin(), "selected"] = True
        save(d, "e3_neural_tuning.csv")
        jobs = [
            (
                row.family,
                int(row["T"]),
                5000 if i >= 0 else 0,
                i,
                int(row.penalty),
                int(row.steps),
            )
            for _, row in d[d.selected].iterrows()
            for i in range(-1, 10)
        ]
        for i, res in enumerate(as_completed([pool.submit(full, j) for j in jobs]), 1):
            res.result()
            if i % 10 == 0:
                print(i, len(jobs), flush=True)
    print("wall_seconds", perf_counter() - start, flush=True)


def combine():
    # Restore the exact decimal serialization of reused tuning solutions.
    tuning = pd.concat(
        [
            pd.read_csv(
                p, dtype={"certified_decimal": str}, float_precision="round_trip"
            )
            for p in sorted(PARTS.glob("tune_*.csv"))
        ],
        ignore_index=True,
    )
    tuning["selected"] = False
    tuning.loc[tuning.groupby(["family", "T"]).selection_score.idxmin(), "selected"] = (
        True
    )
    save(tuning, "e3_neural_tuning.csv")
    datasets = []
    for f, t in product(FAMILIES, [3, 4]):
        for i in range(-1, 10):
            n = 5000 if i >= 0 else 0
            full = pd.read_csv(
                PARTS / f"full_{f}_{t}_{n}_{i}.csv",
                dtype={"certified_decimal": str},
                float_precision="round_trip",
            )
            full["budget"] = "full_marginals" if not n else "raw_sample"
            if not n:
                selected = tuning[
                    (tuning.family == f) & (tuning["T"] == t) & tuning.selected
                ]
                full = pd.concat(
                    [
                        full[full.method != "neural_mot"],
                        selected.assign(budget="full_marginals"),
                    ],
                    ignore_index=True,
                )
            d = pd.read_csv(
                filename((f, t, n, max(i, 0))),
                dtype={"certified_decimal": str},
                float_precision="round_trip",
            )
            d = d[~d.method.str.contains("plugin|proj_cert")].copy()
            d["seed"] = i
            j = d.method.str.endswith("jensen")
            d = d[~j | (d.r == 6)].copy()
            d["budget"] = np.where(
                d.method.str.endswith("jensen"),
                "raw_sample" if n else "full_marginals",
                "degree_r_moments",
            )
            d.loc[d.method.str.endswith("jensen"), "r"] = 0
            lo, hi = refs(f, t)
            v = pd.concat([d, full], ignore_index=True)
            v["ref_lower"] = float(lo)
            v["ref_upper"] = float(hi)
            datasets.append(v)
    d = pd.concat(datasets, ignore_index=True)
    d["covered_ref_upper"] = [
        int(F(v) >= refs(f, t)[1]) if isinstance(v, str) else np.nan
        for v, f, t in zip(d.certified_decimal, d.family, d["T"])
    ]
    d["certified"] = d.cert_value.notna()
    d["cert_overhead"] = d.cert_value - d.raw_value
    d["total_excess_bracket_lower"] = (d.cert_value - d.ref_upper).clip(lower=0)
    d["total_excess_bracket_upper"] = d.cert_value - d.ref_lower
    d["raw_plus_pgd_violation"] = d.raw_value + d.observed_max_pgd_violation
    save(d, "e3_poc_pareto_raw.csv")
    keys = ["family", "T", "n", "budget", "r", "method"]
    numeric = [
        "raw_value",
        "cert_value",
        "capped_cert_value",
        "cert_overhead",
        "total_excess_bracket_lower",
        "total_excess_bracket_upper",
        "observed_max_pgd_violation",
        "raw_plus_pgd_violation",
        "solve_seconds",
        "verify_seconds",
    ]
    g = d.groupby(keys)
    summary = (
        g[numeric]
        .median()
        .add_prefix("median_")
        .join(g.status.size().rename("count"))
        .join(g.certified.sum().rename("certified"))
    )
    save(summary.reset_index(), "e3_poc_pareto_summary.csv")


if __name__ == "__main__":
    combine() if "combine" in sys.argv else main()
