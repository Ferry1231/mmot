from campaign import F, np, pd, OUT, ROOT, save, parallel
from bench import atomic, model, population
from common import fit
from support_grid_upper import upper
from continuous_lift import solve_bin
from mmot_sos.marginals import cheb_power
from r3_scaling import witness_stats
from collections import defaultdict
from itertools import product
from concurrent.futures import ThreadPoolExecutor, as_completed
from time import perf_counter
import resource, json, subprocess, sys
from functools import lru_cache


@lru_cache(None)
def long_law(t):
    half = t // 2
    radii = np.rint(
        np.r_[
            np.linspace(73, 87, half) if half > 1 else [87],
            np.linspace(189, 215, half) if half > 1 else [215],
        ]
    ).astype(int)
    p = F(255, 256)
    laws = []
    for j, r in enumerate(radii):
        a = F(int(r), 256)
        laws.append(
            atomic([-a, a], [F(1, 2)] * 2)
            if j < t - 1
            else atomic([-a, F(0), a], [p / 2, 1 - p, p / 2])
        )
    return laws


def long_truth(t):
    tic = perf_counter()
    laws = long_law(t)
    # Exact forward occupation propagation. First sign retained only for the crossing statistic.
    states = {(x, x, x < 0, False): p for x, p in zip(laws[0].exact_x, laws[0].exact_p)}
    for l in laws[1:-1]:
        nxt = defaultdict(F)
        for (x, s, first, cross), w in states.items():
            for y in l.exact_x:
                nxt[y, s + y, first, cross or ((y < 0) != first)] += w * (1 + x / y) / 2
        states = nxt
    a = laws[-1].exact_x[-1]
    avail = 1 - laws[-1].exact_p[1]
    value = F(0)
    choices = []
    crossing = F(0)
    for (x, s, first, cross), w in states.items():
        pmin = abs(x / a)
        ratio = x / a
        mid, left, right = abs(s) / t, abs(s - a) / t, abs(s + a) / t
        slope = (left + right) / 2 - mid
        value += w * (mid + ratio * (right - left) / 2 + pmin * slope)
        avail -= w * pmin
        # Crossing reported for the explicit p=255/256 generating kernel.
        pn = 1 - laws[-1].exact_p[1]
        crossing += w * (
            1 if cross else (pn + ratio) / 2 if first else (pn - ratio) / 2
        )
        choices.append((slope, w * (1 - pmin)))
    assert avail >= 0
    for slope, room in sorted(choices, reverse=True):
        add = min(room, avail)
        value += add * slope
        avail -= add
    assert avail == 0
    static = sum(abs(x) * p for l in laws for x, p in zip(l.exact_x, l.exact_p)) / t
    # The comonotone allocation preserves the sign except at the terminal zero.
    return dict(
        T=t,
        lower=str(value),
        upper=str(value),
        static_value=str(static),
        gap=float(static / value - 1),
        zero_crossing=float(crossing),
        support=str(a),
        states_penultimate=len(states),
        truth_seconds=perf_counter() - tic,
    )


def scale_cell(t, r, method):
    tic = perf_counter()
    laws = long_law(t)
    mom = np.array(
        [
            [
                sum(
                    w * sum(a * x**i for i, a in enumerate(poly))
                    for x, w in zip(l.exact_x, l.exact_p)
                )
                for poly in cheb_power(r)
            ]
            for l in laws
        ],
        object,
    )
    m = model(t, r, "straddle", method, weight=0 if method == "lp0" else 1e-5)
    rec, raw, cert = fit(m, mom, 1, details=True)
    if cert:
        rec["witness_bytes"], rec["max_rational_bitlen"] = witness_stats(
            m, raw, cert, mom, "H1-long"
        )
    return dict(
        T=t,
        r=r,
        method=method,
        **rec,
        total_seconds=perf_counter() - tic,
        peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    )


def child(job):
    t, r, m = job
    proc = subprocess.run(
        [sys.executable, __file__, "cell", str(t), str(r), m],
        capture_output=True,
        text=True,
    )
    if proc.returncode:
        raise RuntimeError(proc.stderr[-2000:])
    return json.loads(proc.stdout)


def brackets():
    # The full r=12 price is strictly audited; report the grid upper independently.
    lower_rows = list(
        parallel(solve_bin, list(product([3, 4], [8], range(8), ["straddle"], [2])), 12)
    )
    save(lower_rows, "continuous_lift_straddle.csv")
    ref = json.loads((ROOT / "results/revision/e1_h1_cont_references.json").read_text())
    sols = list(
        parallel(
            cont_sos, list(product([3, 4], [0, 1e-5], ["schmudgen", "putinar"])), 8
        )
    )
    save(sols, "o5_cont_r12.csv")
    grid = list(parallel(upper, list(product([3, 4], ["straddle"], [64, 128])), 4))
    save(grid, "support_grid_upper_straddle.csv")
    out = []
    for t in (3, 4):
        l = sum(F(x["weight"]) * F(x["lower"]) for x in lower_rows if x["T"] == t)
        l = max(l, F(ref[t - 3]["ref_lower"]))
        l = F((l * 10**20).__floor__(), 10**20)
        su = min(
            F(x["certified_decimal"])
            for x in sols
            if x["T"] == t and x.get("certified_decimal")
        )
        gu = min(F(x["upper"]) for x in grid if x["T"] == t)
        u = min(su, gu, F(ref[t - 3]["ref_upper"]))
        assert u >= l
        out.append(
            dict(
                T=t,
                lower=str(l),
                r12_sos_upper=str(su),
                grid_upper=str(gu),
                upper=str(u),
                relative_width=float(u / l - 1),
                r12_only_width=float(su / l - 1),
                passed=u / l - 1 < F(3, 1000),
                r12_pair_passed=su / l - 1 < F(3, 1000),
            )
        )
    (OUT / "o5_h1_cont_tight_bracket.json").write_text(json.dumps(out, indent=2))
    finish_brackets()


def finish_brackets():
    """Resume an initial coarse reference using cross-stratum exact flows."""
    path = OUT / "o5_h1_cont_tight_bracket.json"
    out = json.loads(path.read_text())
    for result in out:
        t = result["T"]
        l = F(result["lower"])
        su = F(result["r12_sos_upper"])
        u = F(result["upper"])
        for g in [4, 6] if t == 3 else [3, 4]:
            file = OUT / f"continuous_lift_straddle_T{t}_g{g}.csv"
            if file.exists():
                rows = pd.read_csv(file, dtype=str).to_dict("records")
            elif g == 6 and su / l - 1 < F(3, 1000):
                continue
            else:
                rows = list(
                    parallel(solve_bin, [(t, 6, i, "straddle", g) for i in range(6)], 6)
                )
                save(rows, file.name)
            assert len(rows) == 6 and sum(F(x["weight"]) for x in rows) == 1
            cand = sum(F(x["weight"]) * F(x["lower"]) for x in rows)
            l = max(l, F((cand * 10**20).__floor__(), 10**20))
        assert u >= l
        result.update(
            lower=str(l),
            relative_width=float(u / l - 1),
            r12_only_width=float(su / l - 1),
            passed=u / l - 1 < F(3, 1000),
            r12_pair_passed=su / l - 1 < F(3, 1000),
        )
    path.write_text(json.dumps(out, indent=2))


def cont_sos(job):
    t, w, cone = job
    m = model(t, 12, "straddle", cone, weight=w)
    rec, _, _ = fit(m, population("H1-cont", t, 12), 1)
    return dict(T=t, weight=w, method=cone, **rec)


def slopes():
    rev = pd.read_csv(
        ROOT / "results/revision/e3_stats_upgraded.csv", float_precision="round_trip"
    )
    prev = pd.read_csv(ROOT / "results/exp2/stats.csv", float_precision="round_trip")
    modes = ["sample_split", "cheb_l1_robust", "lipschitz_w1"]
    d = rev[rev.method.isin(modes)].copy()
    rows = []
    # Cross-audit archived Family A repeated observations and publish a second fit with
    # the same directly observed population floors. Other archived degrees lack a floor in these two files.
    floors = d[d.family == "A"].groupby(["T", "r"]).exact_moment_r_value.first()
    arch = prev.merge(floors, on=["T", "r"])
    arch = arch[arch["mode"].isin(modes)].rename(columns={"mode": "method"})
    arch["family"] = "A"
    d["source"] = "revision"
    arch["source"] = "exp2"
    for ix, (key, g) in enumerate(
        pd.concat([d, arch]).groupby(["source", "family", "T", "r", "method"])
    ):
        g = g.copy()
        g["pure"] = g.cert_value - g.exact_moment_r_value
        x = g.pivot(index="seed", columns="n", values="pure").dropna()
        assert list(x.columns) == [200, 1000, 5000, 20000]
        rng = np.random.default_rng(26519 + ix)
        n = x.shape[0]
        boot = x.to_numpy()[rng.integers(n, size=(5000, n))].mean(axis=1)
        valid = np.all(boot > 0, axis=1)
        xx = np.log(x.columns.to_numpy())
        vec = (xx - xx.mean()) / sum((xx - xx.mean()) ** 2)
        mean = x.mean().to_numpy()
        slope = float(np.log(mean) @ vec) if min(mean) > 0 else None
        lo, hi = (
            np.quantile(np.log(boot[valid]) @ vec, [0.025, 0.975])
            if valid.any()
            else (None, None)
        )
        rows.append(
            dict(zip(["source", "family", "T", "r", "method"], key))
            | dict(
                seeds=n,
                slope=slope,
                ci_lower=lo,
                ci_upper=hi,
                includes_minus_half=lo <= -0.5 <= hi if lo is not None else False,
                valid_boot=int(valid.sum()),
                bootstrap=5000,
                **{f"excess_n{k}": a for k, a in zip(x.columns, mean)},
            )
        )
    save(rows, "o5_pure_stat_slopes.csv")


def main():
    truth = list(parallel(long_truth, [2, 4, 8, 12, 16, 32], 6))
    save(truth, "o5_h1_long_reference.csv")
    jobs = list(
        product([2, 4, 8, 12, 16], [2, 4, 6, 8, 10], ["putinar", "schmudgen", "lp0"])
    ) + list(product([32], [4, 6], ["putinar", "schmudgen", "lp0"]))
    jobs.sort(key=lambda v: -v[0] * v[1])
    rows = []
    with ThreadPoolExecutor(20) as ex:
        for f in as_completed([ex.submit(child, j) for j in jobs]):
            rows.append(f.result())
    data = pd.DataFrame(rows).merge(pd.DataFrame(truth), on="T")
    data["relative_gap"] = [
        float(F(a) / F(b) - 1) for a, b in zip(data.certified_decimal, data.lower)
    ]
    save(data, "o5_h1_long_degrees.csv")
    out = []
    for (t, m), g in data[data["T"] < 32].groupby(["T", "method"]):
        g = g.sort_values("r")
        for eps in [0.05, 0.02, 0.01]:
            hits = g[g.relative_gap <= eps]
            r = hits.r.min()
            used = g[g.r <= r] if len(hits) else g
            out.append(
                dict(
                    T=t,
                    method=m,
                    epsilon=eps,
                    r_star=r,
                    hit=bool(len(hits)),
                    best_gap=g.relative_gap.min(),
                    wall_seconds=used.total_seconds.sum(),
                    verify_seconds=used.verify_seconds.sum(),
                    peak_rss_mb=used.peak_rss_mb.max(),
                    max_rational_bitlen=used.max_rational_bitlen.max(),
                )
            )
    save(out, "o5_h1_long_equal_accuracy.csv")
    slopes()
    brackets()


if __name__ == "__main__":
    if len(sys.argv) > 1:
        print(json.dumps(scale_cell(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4])))
    else:
        main()
