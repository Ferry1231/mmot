"""Continuous lower reference from a feasible, quantized grid martingale.

Positive Bernstein coefficients decompose the initial Beta density into a finite
mixture of lattice laws with independent bounded offsets. Rational call-curve
checks validate the residual martingale marginals in every component. No numerical LP feasibility tolerance enters the lower bound.
"""

from fractions import Fraction as F
from math import comb, gcd
import numpy as np
from .grid import state_grid, refined_lp
from .marginals import RADIUS, STEP, Law


def integer_flow(g, primal, weights, h, K, abs_cost):
    """Realize an exact integer martingale, rounding two-successor mean-zero trades."""
    scale = 2**48
    sites = [np.rint(l.x / float(h)).astype(int) for l in g.laws]
    flow = np.array([int(weights[0][j] * scale) for j in sites[0]], dtype=np.int64)
    marg = [dict(zip(sites[0], map(int, flow)))]
    for t, sl in enumerate(g.slices):
        y = sites[t + 1]
        parent = np.rint(g.states[t][:, 0] / float(h)).astype(int)
        dst = g.edges[t][2].reshape(-1, len(y))
        edges = primal[sl].reshape(dst.shape)
        nxt = np.zeros(len(g.states[t + 1]), dtype=np.int64)
        for k in np.flatnonzero(flow):
            x = parent[k]
            anchor = np.searchsorted(y, x)
            if y[anchor] != x:
                raise ValueError("holding node absent")
            mass = int(flow[k])
            row = edges[k].clip(min=0)
            if row.sum() > 0:
                wanted = row * (mass / row.sum())
                left = np.flatnonzero((y < x) & (wanted >= 1)).tolist()
                right = np.flatnonzero((y > x) & (wanted >= 1)).tolist()
                while left and right:
                    i, j = left[-1], right[-1]
                    dl, dr = int(x - y[i]), int(y[j] - x)
                    div = gcd(dl, dr)
                    a, b = dr // div, dl // div
                    lots = min(
                        int(wanted[i] // a), int(wanted[j] // b), mass // (a + b)
                    )
                    nxt[dst[k, i]] += a * lots
                    nxt[dst[k, j]] += b * lots
                    wanted[i] -= a * lots
                    wanted[j] -= b * lots
                    mass -= (a + b) * lots
                    if wanted[i] < a:
                        left.pop()
                    if wanted[j] < b:
                        right.pop()
                    if mass < a + b:
                        break
            nxt[dst[k, anchor]] += mass
        flow = nxt
        agg = {}
        for (x, _), v in zip(g.states[t + 1], flow):
            j = round(x / float(h))
            agg[j] = agg.get(j, 0) + int(v)
        marg.append(agg)
    value = sum(
        F(int(v), scale) * abs_cost(F(float(total)) / len(g.laws) - K)
        for (_, total), v in zip(g.states[-1], flow)
        if v
    )
    return [{j: F(v, scale) for j, v in m.items()} for m in marg], value


def valid_fraction(weights, marg):
    theta = F(1)
    knots = sorted(set().union(*[set(w) for w in weights]))

    def call(w, k):
        return sum(p * max(j - k, 0) for j, p in w.items())

    for w, q in zip(weights, marg):
        for j, p in q.items():
            if p:
                theta = min(theta, w[j] / p)
    for t in range(len(weights) - 1):
        for k in knots:
            diff = call(marg[t + 1], k) - call(marg[t], k)
            if diff > 0:
                theta = min(
                    theta, (call(weights[t + 1], k) - call(weights[t], k)) / diff
                )
    return theta


def beta_component(t, h, band, k):
    """Bernstein expansion of the compact Beta density on congruent lattice cells."""
    cuts = sorted({F(0), (-RADIUS) % h, RADIUS % h, h})
    lo, hi = cuts[band : band + 2]
    joint = {}
    for j in range(-int(RADIUS / h) - 2, int(RADIUS / h) + 2):
        left, right = j * h + lo, j * h + hi
        if left < -RADIUS or right > RADIUS:
            continue
        coeff = sum(
            comb(4, i)
            * comb(4, k - i)
            * (left + RADIUS) ** (4 - i)
            * (right + RADIUS) ** i
            * (RADIUS - left) ** (4 - k + i)
            * (RADIUS - right) ** (k - i)
            for i in range(max(0, k - 4), min(k, 4) + 1)
        ) / comb(8, k)
        mass = (hi - lo) * 630 * coeff / (9 * (2 * RADIUS) ** 9)
        if mass:
            joint[j] = mass
    if STEP % h:
        raise ValueError("increments must lie on the lattice")
    weights = []
    for i in range(t):
        row = {}
        for j, mass in joint.items():
            for l in range(i + 1):
                site = j + int(STEP / h) * (2 * l - i)
                row[site] = row.get(site, 0) + mass * F(comb(i, l), 2**i)
        weights.append(row)
    from functools import lru_cache

    @lru_cache(None)
    def abs_cost(z):
        mean = z + lo + (hi - lo) * F(k + 1, 10)
        if z + lo >= 0 or z + hi <= 0:
            return abs(mean)
        u = -(z + lo) / (hi - lo)
        call = (
            9
            * comb(8, k)
            * sum(
                (-1) ** i
                * comb(8 - k, i)
                * (
                    (z + lo) * (1 - u ** (k + i + 1)) / (k + i + 1)
                    + (hi - lo) * (1 - u ** (k + i + 2)) / (k + i + 2)
                )
                for i in range(9 - k)
            )
        )
        return 2 * call - mean

    return weights, abs_cost


def component_lower(T, K, subdiv, band, k):
    h = STEP / subdiv
    weights, abs_cost = beta_component(T, h, band, k)
    mass = sum(weights[0].values())
    laws = [
        Law(
            np.array([float(j * h) for j in sorted(w)]),
            np.array([float(w[j] / mass) for j in sorted(w)]),
        )
        for w in weights
    ]
    g = state_grid(laws, K)
    values, ids = np.unique(g.states[-1][g.edges[-1][2], 1], return_inverse=True)
    costs = [float(abs_cost(F(v) / T - F(K))) for v in values]
    g.cost[g.slices[-1]] = np.array(costs)[ids]
    primal, info = refined_lp(g, float(STEP), return_flow=True)
    q, price = integer_flow(g, primal, weights, h, F(K), abs_cost)
    theta = valid_fraction(weights, q)
    if not 0 <= theta <= 1:
        raise ArithmeticError("infeasible residual sublaw")
    lower = theta * price + sum(
        (p - theta * q[0].get(j, 0)) * abs_cost(j * h - F(K))
        for j, p in weights[0].items()
    )
    return info | dict(
        lower=float(lower),
        exact_lower=str(lower),
        mass=float(mass),
        exact_mass=str(mass),
        fraction=float(theta),
    )
