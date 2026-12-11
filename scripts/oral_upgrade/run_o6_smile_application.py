"""Stopped monthly Heston asset martingale on a finite joint spot/variance lattice."""

from campaign import F, np, pd, OUT, save, parallel
from bench import atomic, model, payoff
from chain_neural import train, local_bound
from r3_pareto import static_price
from r3_stats import rational_moments
from common import fit
from mmot_sos.marginals import cheb_power, sample_moments
from mmot_sos.revision_math import sample_jensen, convex_order_proj
from mmot_sos.revision_witness import export_witness
from mmot_sos.certifier import upper_float
from functools import lru_cache
from collections import defaultdict
from itertools import product
from time import perf_counter
from scipy.special import ndtr
from scipy.optimize import brentq
from math import sqrt, log
import json

DEN = 40 * 256**2


@lru_cache(None)
def moves(x, v):
    # x is the centered discounted asset in 1/64 units and v in 1/100 units.
    # Weak Euler step dt=1/48, exact martingale recentering and symmetric stopping.
    root = sqrt(v / 100 / 48)
    ax = min(round((64 + x) * root * 256), (56 - abs(x)) * 256)
    q, fr = divmod(ax, 256)
    acc = defaultdict(int)
    for sign, vol_sign in product([-1, 1], repeat=2):
        corr = 10 - 7 * sign * vol_sign
        av = max(
            0, min(40 * 256, round((v + 2 * (4 - v) / 48 + 50 * root * vol_sign) * 256))
        )
        j, fv = divmod(av, 256)
        for h, p in [(q, 256 - fr), (q + 1, fr)]:
            for vv, w in [(j, 256 - fv), (j + 1, fv)]:
                if p * w:
                    acc[x + sign * h, vv] += p * w * corr
    assert sum(acc.values()) == DEN and sum(k[0] * p for k, p in acc.items()) == x * DEN
    return list(acc.items())


@lru_cache(None)
def smile(t):
    path = {(0, 4): 1}
    laws = []
    for step in range(4 * t):
        out = defaultdict(int)
        for (x, v), p in path.items():
            for dest, w in moves(x, v):
                out[dest] += p * w
        path = out
        if (step + 1) % 4 == 0:
            counts = defaultdict(int)
            for (x, v), p in path.items():
                counts[x] += p
            den = DEN ** (step + 1)
            xs = sorted(counts)
            laws.append(atomic([F(k, 64) for k in xs], [F(counts[x], den) for x in xs]))
    return laws


def shadow_transition(a, b):
    # Successive shadows of increasing source atoms in the remaining target quantiles.
    masses = list(b.exact_p)
    ys = b.exact_x
    matrix = []
    for x, p in zip(a.exact_x, a.exact_p):
        prefix = [F(0)]
        for m in masses:
            prefix.append(prefix[-1] + m)
        limit = prefix[-1] - p
        knots = sorted(
            {F(0), limit} | {z for v in prefix for z in (v, v - p) if 0 < z < limit}
        )

        def slice_(z):
            return [
                max(0, min(z + p, c) - max(z, d)) for d, c in zip(prefix, prefix[1:])
            ]

        def first(z):
            return sum(v * m for v, m in zip(ys, slice_(z)))

        left, right = 0, len(knots) - 1
        while left < right:
            mid = (left + right) // 2
            if first(knots[mid]) < p * x:
                left = mid + 1
            else:
                right = mid
        hi = knots[left]
        v = first(hi)
        if v == p * x:
            z = hi
        else:
            lo = knots[left - 1]
            v0 = first(lo)
            z = lo + (hi - lo) * (p * x - v0) / (v - v0)
        q = slice_(z)
        assert sum(q) == p and sum(w * y for w, y in zip(q, ys)) == p * x
        matrix.append([(j, w / p) for j, w in enumerate(q) if w])
        masses = [d - w for d, w in zip(masses, q)]
    assert not any(masses)
    return matrix


def feasible(laws):
    unit = 2**88
    t = len(laws)
    path = {
        (i, int(x * 64)): int(w * unit)
        for i, (x, w) in enumerate(zip(laws[0].exact_x, laws[0].exact_p))
    }
    for a, b in zip(laws, laws[1:]):
        mat = shadow_transition(a, b)
        new = defaultdict(int)
        for (i, s), num in path.items():
            for j, w in mat[i]:
                n = num * w.numerator // w.denominator
                if n:
                    new[j, s + int(b.exact_x[j] * 64)] += n
        path = new
    prices = {
        kind: sum(
            F(num, unit) * payoff(kind, 0, F(s, 64 * t), t)
            for (_, s), num in path.items()
        )
        for kind in ("straddle", "band")
    }
    return prices, 1 - F(sum(path.values()), unit)


def diagnostics(t):
    laws = smile(t)
    rows = []
    for i, l in enumerate(laws):
        ex = lambda j: sum(w * x**j for w, x in zip(l.exact_p, l.exact_x))
        m2 = ex(2)
        skew = float(ex(3)) / float(m2) ** 1.5
        kurt = float(ex(4) / m2**2 - 3)

        def call(l, k):
            return sum(w * max(x - k, 0) for x, w in zip(l.exact_x, l.exact_p))

        prev = laws[i - 1] if i else atomic([F(0)], [F(1)])
        diffs = [call(l, k) - call(prev, k) for k in set(l.exact_x) | set(prev.exact_x)]
        assert ex(1) == 0 and min(diffs) >= 0 and max(diffs) > 0
        vals = {}
        for strike in (0.90, 0.95, 1.0, 1.05, 1.1):
            c = float(call(l, F(str(strike)) - 1))
            mat = (i + 1) / 12

            def bs(sig):
                w = sig * sqrt(mat)
                d = (-log(strike) + w * w / 2) / w
                return ndtr(d) - strike * ndtr(d - w) - c

            vals[f"iv_K{strike}"] = brentq(bs, 1e-6, 5)
        rows.append(
            dict(
                T=t,
                date=i + 1,
                mean_exact=str(ex(1)),
                skew=skew,
                excess_kurtosis=kurt,
                support=float(max(map(abs, l.exact_x))),
                convex_order_min_exact=str(min(diffs)),
                convex_order_max=float(max(diffs)),
                **vals,
            )
        )
    return rows


def population(laws, r):
    return np.array(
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


def reference(t):
    l = smile(t)
    pr, loss = feasible(l)
    out = []
    for kind in ("straddle", "band"):
        cap = F(1) if kind == "straddle" else F(3, 20)
        m = model(t, 6, kind, "schmudgen", weight=1e-5)
        rec, _, _ = fit(m, population(l, 6), cap)
        jensen = (
            sum(w * abs(x) for law in l for x, w in zip(law.exact_x, law.exact_p)) / t
        )
        u = min(F(rec["certified_decimal"]), jensen if kind == "straddle" else cap)
        out.append(
            dict(
                T=t,
                payoff=kind,
                lower=str(pr[kind]),
                upper=str(u),
                sos_upper=rec["certified_decimal"],
                discarded_mass=str(loss),
            )
        )
    return out


def cell(job):
    t, n, seed, kind, lo, hi, pen, width = job
    r = 6
    l = smile(t)
    cap = F(1) if kind == "straddle" else F(3, 20)
    data = np.column_stack(
        [
            np.random.default_rng(z).choice(law.x, size=n, p=law.p)
            for z, law in zip(np.random.SeedSequence(60201 + seed).spawn(t), l)
        ]
    )
    mom = sample_moments(data, r)
    half = sample_moments(data[: n // 2], r)
    hold = 2 * mom - half
    rows = []
    for method, structure, mode in [
        ("sample_split", "schmudgen", "sample_split"),
        ("cheb_l1", "schmudgen", "cheb_l1_robust"),
        ("chain_bernstein", "lp0", "cheb_l1_robust"),
        ("static_only", "static", "cheb_l1_robust"),
        ("projected_plugin", "schmudgen", "exact"),
    ]:
        src = mom
        if method == "projected_plugin":
            projected, _ = convex_order_proj(data)
            src = rational_moments(projected.T, r)
        split = method == "sample_split"
        witness = (t, n, seed, kind, method) == (4, 1000, 0, "straddle", "cheb_l1")
        m = model(t, r, kind, structure, mode)
        rec, raw, cert = fit(
            m,
            half if split else src,
            cap,
            n // 2 if split else n,
            hold if split else None,
            details=witness,
        )
        if witness:
            doc = export_witness(m, raw, cert, src, l, data)
            (OUT / "witness_smile_sample.json").write_text(
                json.dumps(doc, separators=(",", ":")) + "\n"
            )
        if method == "projected_plugin":
            rec["plugin_value"] = rec.pop("cert_value", None)
            rec.pop("certified_decimal", None)
            rec.pop("capped_cert_value", None)
        rows.append(rec | dict(method=method, r=r))
    if kind == "straddle":
        tic = perf_counter()
        raw, margin, cert = sample_jensen(data)
        rows.append(
            dict(
                method="sample_jensen",
                r=0,
                status="analytic",
                raw_value=float(raw),
                stat_margin=float(margin),
                cert_value=upper_float(F(cert)),
                capped_cert_value=min(1, upper_float(F(cert))),
                certified_decimal=str(cert),
                solve_seconds=perf_counter() - tic,
                verify_seconds=0,
            )
        )
    tic = perf_counter()
    net = train(t, kind, None, 0, data, seed, pen, width)
    raw = static_price("sample", t, net, data)
    solve = perf_counter() - tic
    tic = perf_counter()
    rec = local_bound(net, raw, t, kind, n)
    rec.pop("blocks")
    rows.append(
        rec
        | dict(
            method="chain_neural",
            r=0,
            solve_seconds=solve,
            verify_seconds=perf_counter() - tic,
            status="trained",
            capped_cert_value=min(upper_float(cap), rec["cert_value"]),
        )
    )
    for row in rows:
        val = row.get("certified_decimal") or row.get("plugin_value")
        row.update(
            T=t,
            n=n,
            seed=seed,
            payoff=kind,
            ref_lower=lo,
            ref_upper=hi,
            certified="certified_decimal" in row,
            covered_ref_upper=int(F(val) >= F(hi)) if val is not None else None,
            below_primal=int(F(val) < F(lo)) if val is not None else None,
        )
    return rows


if __name__ == "__main__":
    d = [row for t in (4, 6) for row in diagnostics(t)]
    save(d, "o6_smile_marginals.csv")
    ref = [r for group in parallel(reference, [4, 6], 2) for r in group]
    save(ref, "o6_reference.csv")
    selection = pd.read_csv(OUT / "o4_chain_neural_tuning.csv")
    sel = selection[selection.selected]
    jobs = []
    for r in ref:
        q = sel[
            (sel.family == ("H2a" if r["payoff"] == "band" else "H1-cont"))
            & (sel["T"] == 4)
        ].iloc[0]
        jobs.extend(
            (
                r["T"],
                n,
                i,
                r["payoff"],
                r["lower"],
                r["upper"],
                int(q.penalty),
                int(q.width),
            )
            for n, i in product([1000, 5000], range(10))
        )
    rows = []
    for group in parallel(cell, jobs, 24):
        rows += group
        if len(rows) % 13 == 0:
            save(rows, "o6_smile_benchmark.csv")
    save(rows, "o6_smile_benchmark.csv")
