"""Exact baseline integration, compact atomic martingales and empirical convex order."""

from decimal import localcontext, ROUND_CEILING
from fractions import Fraction as F
import numpy as np
from .marginals import expected_abs, shifts, Law
from .certifier import upward


def payoff_value(x, kind="straddle", K=0):
    a = abs(x - K)
    if kind == "straddle":
        return a
    if kind == "butterfly":
        return (
            np.maximum(F(1, 4) - a, 0)
            if isinstance(a, np.ndarray) and a.dtype == object
            else (
                np.maximum(0.25 - a, 0)
                if isinstance(a, np.ndarray)
                else max(F(1, 4) - a, 0)
            )
        )
    if kind == "capped":
        return np.minimum(0.25, a) if isinstance(a, np.ndarray) else min(a, F(1, 4))
    raise ValueError(kind)


def jensen_a(T, K=F(0)):
    return (
        sum(p * expected_abs(x, K) for t in range(1, T + 1) for x, p in shifts(t)) / T
    )


def sample_jensen(samples, K=F(0), delta=F(1, 20)):
    n, T = samples.shape
    raw = sum(abs(F(float(x)) - K) for x in samples.flat) / (n * T)
    with localcontext() as ctx:
        ctx.prec = 60
        ctx.rounding = ROUND_CEILING
        slack = (
            upward(1 + abs(K))
            * (upward(1 / F(delta)).ln().next_plus() / (2 * n * T)).sqrt().next_plus()
        )
        return raw, slack, upward(raw) + slack


def barycentric_projection(source, target):
    """W2 projection onto laws dominated by target, for equal-weight sorted quantiles."""
    x, y = sorted(map(F, source)), sorted(map(F, target))
    if not x or len(x) != len(y):
        raise ValueError("equal nonempty sample sizes required")
    pools = []
    for a, b in zip(x, y):
        pools.append((a - b, 1))
        while (
            len(pools) > 1 and pools[-2][0] * pools[-1][1] > pools[-1][0] * pools[-2][1]
        ):
            q, n = pools.pop()
            p, m = pools.pop()
            pools.append((p + q, n + m))
    slopes = [p / n for p, n in pools for _ in range(n)]
    return [a - s for a, s in zip(x, slopes)]


def convex_order_proj(samples):
    cols = [sorted(F(float(x)) for x in c) for c in np.asarray(samples).T]
    projected = cols.copy()
    for i in range(len(cols) - 2, -1, -1):
        projected[i] = barycentric_projection(cols[i], projected[i + 1])
    distances = [
        sum(abs(a - b) for a, b in zip(x, y)) / len(x) for x, y in zip(cols, projected)
    ]
    return np.asarray(projected, dtype=object).T, distances


def atomic_family(radii, terminal_nonzero=F(4, 5)):
    """Binary intermediate dates; last transition to -a,0,+a preserves x in expectation."""
    radii = list(map(F, radii))
    p = F(terminal_nonzero)
    if not (
        0 < radii[0]
        and all(x < y for x, y in zip(radii, radii[1:]))
        and radii[-1] < F(95, 100)
        and radii[-2] / radii[-1] <= p < 1
    ):
        raise ValueError("invalid transition")
    out = []
    for t, a in enumerate(radii):
        x = (-a, a) if t < len(radii) - 1 else (-a, F(0), a)
        mass = (F(1, 2),) * 2 if len(x) == 2 else (p / 2, 1 - p, p / 2)
        out.append(Law(np.asarray(x, float), np.asarray(mass, float), x, mass))
    return out
