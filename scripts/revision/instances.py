"""Predeclared dyadic candidate order. Select first gating pass in each family/horizon."""

from fractions import Fraction as F
from itertools import product
import numpy as np
from mmot_sos.revision_math import atomic_family, payoff_value
from mmot_sos.marginals import rational_path_bracket, check_order
from mmot_sos.experiments import exact_law_moments

# Radius numerators on the 1/64 lattice; ordered before inspecting any SDP value.
CANDIDATES = {
    ("H1", 3): [(8, 23, 55), (10, 20, 48), (6, 14, 30)],
    ("H1", 4): [(6, 13, 27, 55), (8, 16, 27, 48), (5, 10, 20, 40)],
    ("H1", 6): [(3, 6, 10, 16, 28, 55), (4, 8, 12, 18, 30, 52)],
    ("H2a", 3): [(18, 21, 28), (16, 20, 30), (12, 18, 35)],
    ("H2a", 4): [(15, 18, 21, 28), (17, 20, 24, 34), (12, 16, 22, 36)],
    ("H2b", 3): [(10, 15, 32), (7, 12, 32), (8, 18, 34), (12, 16, 28), (7, 13, 28)],
    ("H2b", 4): [(6, 10, 16, 38), (8, 12, 18, 35), (6, 11, 19, 34), (10, 13, 17, 28)],
}
KINDS = {"H1": "straddle", "H2a": "butterfly", "H2b": "capped"}


def witness_path_stats(laws, kind):
    atoms = [l.exact_x for l in laws]
    cross = F(0)
    active = F(0)
    value = F(0)
    for path in product(*atoms):
        prob = F(1, 2)
        for x, y, law in zip(path, path[1:], laws[1:]):
            p = 1 - law.exact_p[1] if len(law.x) == 3 else F(1)
            prob *= 1 - p if y == 0 else (p + x / y) / 2
        if min(path) < 0 < max(path):
            cross += prob
        s = sum(path) / len(path)
        value += prob * payoff_value(s, kind)
        if abs(s) > F(1, 4):
            active += prob
    return cross, active, value


def screen(key):
    family, T = key
    kind = KINDS[family]
    rows = []
    for i, radii in enumerate(CANDIDATES[key]):
        p = F(7, 8)
        laws = atomic_family([F(k, 64) for k in radii], p)
        price = lambda z: payoff_value(z, kind)
        low, high = rational_path_bracket(laws, 0, price)
        nlow, nhigh = rational_path_bracket(laws, 0, lambda v: -price(v))
        sl, su = rational_path_bracket(laws, 0, price, martingale=False)
        jensen = (
            sum(sum(abs(x) * w for x, w in zip(l.exact_x, l.exact_p)) for l in laws) / T
        )
        var = [sum(x * x * w for x, w in zip(l.exact_x, l.exact_p)) for l in laws]
        cross, active, feasible = witness_path_stats(laws, kind)
        gap = (sl - high) / high
        valid = (
            bool(check_order(laws))
            and all(a < b for a, b in zip(var, var[1:]))
            and all(max(map(abs, l.exact_x)) < F(95, 100) for l in laws)
        )
        passed = (
            valid
            and low + nlow > F(1, 10**6)
            and (high - low) / low <= F(15, 1000)
            and gap >= F(15, 100)
        )
        rows.append(
            dict(
                family=family,
                T=T,
                index=i,
                radii_64=list(radii),
                p=str(p),
                kind=kind,
                ref_lower=str(low),
                ref_upper=str(high),
                inf_lower=str(-nhigh),
                inf_upper=str(-nlow),
                static_lower=str(sl),
                static_upper=str(su),
                jensen=str(jensen) if family == "H1" else None,
                explicit_price=str(feasible),
                strict_variance_gap=str(min(b - a for a, b in zip(var, var[1:]))),
                support_radius=str(laws[-1].exact_x[-1]),
                cross_probability=str(cross),
                outer_payoff_probability=str(active),
                nonuniqueness_spread=str(low + nlow),
                relative_width=float((high - low) / low),
                static_gap=float(gap),
                feasibility=valid,
                passed=passed,
            )
        )
    return rows


def get_laws(case):
    return atomic_family([F(k, 64) for k in case["radii_64"]], F(case["p"]))


def population(case, r):
    return np.array([exact_law_moments(l, r) for l in get_laws(case)], dtype=object)


def observations(case, n, seed):
    return np.column_stack(
        [
            np.random.default_rng(s).choice(l.x, size=n, p=l.p)
            for s, l in zip(
                np.random.SeedSequence(seed).spawn(case["T"]), get_laws(case)
            )
        ]
    )
