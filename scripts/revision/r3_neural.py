"""Matched-payoff neural training and interval/spectral certification adapted from the Stage 0 implementation."""

from common import F
from decimal import Decimal, localcontext, ROUND_CEILING
from time import perf_counter
import numpy as np
from mmot_sos.baselines import Net
from mmot_sos.revision_math import payoff_value
from mmot_sos.certifier import upward


def train(T, K, obs, kind, penalty, seed, steps, width=16):

    rng = np.random.default_rng(seed)
    phi = [Net(1, width, rng) for _ in range(T)]
    hedge = [Net(1 if j == 0 else 2, width, rng) for j in range(T - 1)]
    vs = [Net(2, width, rng) for _ in range(1, T)]

    tic = perf_counter()
    for it in range(1, steps + 1):
        n = 192
        x = rng.uniform(-1, 1, (n, T))
        # Oversample the region carrying marginal mass and trajectories near a kink.
        x[: n // 2] = obs[rng.integers(len(obs), size=n // 2)]
        s = x.cumsum(axis=1) / np.arange(1, T + 1)
        args = [x[:, 0, None]] + [np.stack([x[:, j], s[:, j]], 1) for j in range(1, T)]
        v = (
            [0]
            + [net(z) for net, z in zip(vs, args[1:])]
            + [payoff_value(s[:, -1], kind, K)]
        )
        h = [net(z) for net, z in zip(hedge, args)]
        obj = obs[rng.integers(len(obs), size=n)]
        ds = []
        for j, p in enumerate(phi):
            gap = v[j + 1] - v[j] - p(x[:, j, None])
            if j < T - 1:
                gap -= h[j] * (x[:, j + 1] - x[:, j])
            d = penalty * np.maximum(gap, 0) / n
            ds.append(d)
            p.step(
                np.r_[x[:, j], obj[:, j]][:, None], np.r_[-d, np.ones(n) / n], 0.002, it
            )
            if j < T - 1:
                hedge[j].step(args[j], -d * (x[:, j + 1] - x[:, j]), 0.002, it)
        for j, net in enumerate(vs, 1):
            net.step(args[j], ds[j - 1] - ds[j], 0.002, it)

    def price(x):
        s = x.cumsum(axis=1) / np.arange(1, T + 1)
        val = sum(p(x[:, j, None]) for j, p in enumerate(phi))
        for j, net in enumerate(hedge):
            z = x[:, j, None] if j == 0 else np.stack([x[:, j], s[:, j]], 1)
            val += net(z) * (x[:, j + 1] - x[:, j])
        return val

    return dict(price=price, phi=phi, h=hedge, v=vs), dict(
        status="trained", iterations=steps, wall_seconds=perf_counter() - tic
    )


def neural_bound(net, raw, T, K, kind, n=None, delta=F(1, 20), grid_size=17):
    """Spectral-norm Lipschitz cover. Evaluate the cover using interval operations."""

    if grid_size < 2 or (grid_size - 1) & (grid_size - 2):
        raise ValueError("use a dyadic covering grid")

    def up(x):
        return np.nextafter(x, np.inf)

    def down(x):
        return np.nextafter(x, -np.inf)

    def times(x, y):
        four = np.array([x[i] * y[j] for i in (0, 1) for j in (0, 1)])
        return down(four.min(axis=0)), up(four.max(axis=0))

    def plus(x, y):
        return down(x[0] + y[0]), up(x[1] + y[1])

    def negate(x):
        return -x[1], -x[0]

    def fixed_product(bounds, w):
        lo, hi = bounds if w >= 0 else bounds[::-1]
        return down(lo * w), up(hi * w)

    def evalnet(nn, args):
        A, b, c, e = nn.par
        out = (e[0], e[0])
        for j, w in enumerate(c):
            z = (b[j], b[j])
            for i, arg in enumerate(args):
                z = plus(z, fixed_product(arg, A[i, j]))
            out = plus(
                out, fixed_product((np.maximum(0, z[0]), np.maximum(0, z[1])), w)
            )
        return out

    def spectral(nn):
        A, b, c, e = nn.par
        A = np.vectorize(F, otypes=[object])(A)
        G = A @ A.T
        if len(G) == 1:
            largest = upward(G[0, 0])
        elif len(G) == 2:
            disc = (G[0, 0] - G[1, 1]) ** 2 + 4 * G[0, 1] ** 2
            largest = (upward(G[0, 0] + G[1, 1]) + upward(disc).sqrt().next_plus()) / 2
        else:
            raise ValueError("expected one or two network inputs")
        return (largest * upward(sum(F(v) ** 2 for v in c))).sqrt().next_plus()

    with localcontext() as ctx:
        ctx.prec = 55
        ctx.rounding = ROUND_CEILING
        lip = sum(spectral(p) for p in net["phi"])
        gain = lip + 1
        for j, h in enumerate(net["h"]):
            L = spectral(h)
            radius = Decimal(1 if j == 0 else 2).sqrt().next_plus()
            center = F(h.par[3][0]) + sum(
                max(F(b), 0) * F(c) for b, c in zip(h.par[1], h.par[2])
            )
            gain += 2 * radius * L + 2 * (upward(abs(center)) + radius * L)
        points = np.linspace(-1, 1, grid_size)
        worst = -np.inf
        size = grid_size**T
        for start in range(0, size, 16384):
            idx = np.arange(start, min(size, start + 16384))
            z = points[np.asarray(np.unravel_index(idx, (grid_size,) * T))]
            total = (np.zeros(z.shape[1]), np.zeros(z.shape[1]))
            wealth = total
            for j in range(T):
                x = (z[j], z[j])
                total = plus(total, x)
                avg = (down(total[0] / (j + 1)), up(total[1] / (j + 1)))
                wealth = plus(wealth, evalnet(net["phi"][j], [x]))
                if j + 1 < T:
                    h = evalnet(net["h"][j], [x] if j == 0 else [x, avg])
                    dx = plus((z[j + 1], z[j + 1]), negate(x))
                    wealth = plus(wealth, times(h, dx))
            s = plus(avg, (-K, -K))
            upper_payoff = np.maximum(-s[0], s[1])
            if kind == "butterfly":
                lower_abs = np.maximum(0, np.maximum(s[0], -s[1]))
                upper_payoff = np.maximum(0, up(0.25 - lower_abs))
            worst = max(worst, float(np.max(up(upper_payoff - wealth[0]))))
        repair = max(
            Decimal(0), Decimal.from_float(float(worst)) + gain / (grid_size - 1)
        )
        stat = Decimal(0)
        if n:
            stat = (
                2 * (2 * T * upward(1 / F(delta))).ln().next_plus() / n
            ).sqrt().next_plus() * lip
        return dict(
            certified_decimal=str(upward(raw) + repair + stat),
            grid_repair=str(repair),
            statistical_margin=str(stat),
            grid_size=grid_size,
            grid_points=size,
            grid_max_upper=worst,
            lipschitz_bound=str(gain),
        )
