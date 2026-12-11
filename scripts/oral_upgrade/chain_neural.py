"""Local ReLU training with exact-law static gradients and rational local grid replay."""

from campaign import F, np
from bench import payoff
from mmot_sos.baselines import Net
from mmot_sos.certifier import audit_function, upward, upper_float
from scipy.special import betainc
from math import isqrt, lcm
from decimal import localcontext, ROUND_CEILING


def branches(kind):
    q = F(3, 20) if kind in ("huber", "band") else F(1, 4)
    knots = (
        [-1, -q, q, 1]
        if kind == "huber"
        else [-1, -q, 0, q, 1]
        if kind in ("band", "butterfly")
        else [-1, 0, 1]
    )
    return list(zip(map(F, knots), map(F, knots[1:])))


def boxes(t, kind):
    return [(j, None) for j in range(1, t)] + [(t, b) for b in branches(kind)]


def sqrt_up(q):
    q = F(q)
    n = q.numerator * 2**144
    d = q.denominator
    k = isqrt(n // d)
    return F(k + int(k * k * d < n), 2**72)


def spectral(net):
    a, _, w, _ = net.par
    a = np.vectorize(F, otypes=[object])(a)
    g = a @ a.T
    e = (
        g[0, 0]
        if len(g) == 1
        else (g.trace() + sqrt_up((g[0, 0] - g[1, 1]) ** 2 + 4 * g[0, 1] ** 2)) / 2
    )
    return sqrt_up(e * sum(F(x) ** 2 for x in w))


def static_gradient(net, measure):
    a, b, c, _ = net.par
    a = a[0]
    threshold = -b / np.where(a != 0, a, 1.0)
    centers, weights, radius, prefix = measure
    if radius:
        q = np.clip((threshold[:, None] - centers + radius) / (2 * radius), 0, 1)
        prob = betainc(5, 5, q) @ weights
        first = (
            betainc(5, 5, q) * (centers - radius) + radius * betainc(6, 5, q)
        ) @ weights
    else:
        ids = np.searchsorted(centers, threshold)
        prob = prefix[0][ids]
        first = prefix[1][ids]
    mean = prefix[1][-1]
    prob = np.where(a > 0, 1 - prob, prob)
    first = np.where(a > 0, mean - first, first)
    prob = np.where(a == 0, b > 0, prob)
    first = np.where(a == 0, mean * (b > 0), first)
    return [(c * first)[None, :], c * prob, a * first + b * prob, np.ones(1)]


def adam_phi(net, x, d, measure, it):
    A, b, c, e = net.par
    z = x @ A + b
    dz = (d[:, None] * c) * (z > 0)
    g = [x.T @ dz, dz.sum(0), np.maximum(z, 0).T @ d, np.array([sum(d)])]
    for par, m, v, u, s in zip(net.par, net.m, net.v, g, static_gradient(net, measure)):
        val = u + s
        m *= 0.9
        m += 0.1 * val
        v *= 0.999
        v += 0.001 * val**2
        par -= 0.002 * m / (1 - 0.9**it) / (np.sqrt(v / (1 - 0.999**it)) + 1e-8)


def train(t, kind, law, radius, data, seed, penalty, width, steps=2000):
    rng = np.random.default_rng(67001 + seed)
    phi = [Net(1, width, rng) for _ in range(t)]
    v = [None] + [Net(2, width, rng) for _ in range(1, t)]
    h = [Net(1 if j == 0 else 2, width, rng) for j in range(t - 1)]
    measures = []
    for j in range(t):
        if data is not None:
            x, w = np.unique(data[:, j], return_counts=True)
            w = w / len(data)
            b = 0.0
        else:
            x = np.array([float(q) for q, p in law[j]])
            w = np.array([float(p) for q, p in law[j]])
            b = float(radius)
        measures.append((x, w, b, (np.r_[0, w.cumsum()], np.r_[0, (x * w).cumsum()])))
    for it in range(1, steps + 1):
        gp = [[] for _ in phi]
        gv = [[] for _ in v]
        gh = [[] for _ in h]
        for date, seg in boxes(t, kind):
            j = date - 1
            n = 96
            x = rng.uniform(-1, 1, n)
            s = x if j == 0 else rng.uniform(*(map(float, seg) if seg else (-1, 1)), n)
            args = x[:, None] if j == 0 else np.column_stack([x, s])
            gap = -phi[j](x[:, None])
            if j:
                gap -= v[j](args)
            if seg:
                gap += payoff(kind, x, s, t)
            else:
                y = rng.uniform(-1, 1, n)
                nxt = np.column_stack([y, (date * s + y) / (date + 1)])
                gap += v[j + 1](nxt) - h[j](args) * (y - x)
            d = 2 * penalty * np.maximum(gap, 0) / n
            gp[j].append((x[:, None], -d))
            if j:
                gv[j].append((args, -d))
            if not seg:
                gv[j + 1].append((nxt, d))
                gh[j].append((args, -d * (y - x)))

        def packed(entries):
            return [np.concatenate(q) for q in zip(*entries)]

        for j, net in enumerate(phi):
            adam_phi(net, *packed(gp[j]), measures[j], it)
        for net, items in zip(v[1:], gv[1:]):
            net.step(*packed(items), 0.002, it)
        for net, items in zip(h, gh):
            net.step(*packed(items), 0.002, it)
    return dict(phi=phi, v=v[1:], h=h)


def integer_net(net, args, den):
    # Arithmetic on exact integer numerators. Cache repeated grid coordinates.
    points, idx = np.unique(
        np.stack(args, axis=1).astype(np.int64), axis=0, return_inverse=True
    )
    rat = [np.vectorize(F, otypes=[object])(a) for a in net.par]
    w = max(v.denominator for mat in rat for v in mat.flat)
    A, b, c, e = [
        np.array([int(v * w) for v in mat.flat], object).reshape(mat.shape)
        for mat in rat
    ]
    hidden = np.maximum(points.astype(object) @ A + den * b, 0)
    return (hidden @ c + e[0] * w * den)[idx], den * w * w


def gap_function(net, t, kind, j, seg):
    def fn(z):
        x = z[:, 0]
        s = x if j == 1 else z[:, 1]
        a = x[:, None] if j == 1 else np.column_stack([x, s])
        val = -net["phi"][j - 1](x[:, None])
        if j > 1:
            val -= net["v"][j - 2](a)
        if seg:
            return val + payoff(kind, x, s, t)
        y = z[:, -1]
        nxt = np.column_stack([y, (j * s + y) / (j + 1)])
        return val + net["v"][j - 1](nxt) - net["h"][j - 1](a) * (y - x)

    return fn


def local_bound(net, raw, t, kind, n=0, grid=33, pgd=True):
    cash = []
    logs = []
    static = sum(spectral(p) for p in net["phi"])
    for j, seg in boxes(t, kind):
        bounds = (
            [(F(-1), F(1))]
            + ([] if j == 1 else [seg or (F(-1), F(1))])
            + ([] if seg else [(F(-1), F(1))])
        )
        axes = [[a + (b - a) * i / (grid - 1) for i in range(grid)] for a, b in bounds]
        den = lcm(*(v.denominator for a in axes for v in a))
        points = [
            q.ravel()
            for q in np.meshgrid(
                *[[int(x * den) for x in axis] for axis in axes], indexing="ij"
            )
        ]
        x = points[0]
        s = x if j == 1 else points[1]
        a = [x] if j == 1 else [x, s]
        terms = []
        L = spectral(net["phi"][j - 1])

        def term(nn, args, d, sign):
            v, k = integer_net(nn, args, d)
            terms.append((v * sign, k))

        term(net["phi"][j - 1], [x], den, -1)
        if j > 1:
            term(net["v"][j - 2], a, den, -1)
            L += spectral(net["v"][j - 2])
        if seg:
            vals = {int(i): payoff(kind, F(0), F(int(i), den), t) for i in np.unique(s)}
            d = lcm(*(v.denominator for v in vals.values()))
            terms.append((np.array([int(vals[int(i)] * d) for i in s], object), d))
            L += 1
        else:
            y = points[-1]
            term(net["v"][j - 1], [y * (j + 1), j * s + y], den * (j + 1), 1)
            L += spectral(net["v"][j - 1]) * sqrt_up(1 + F(j * j + 1, (j + 1) ** 2))
            hedge = net["h"][j - 1]
            v, d = integer_net(hedge, a, den)
            terms.append((-v * (y - x), d * den))
            origin, od = integer_net(hedge, [np.array([0])] * len(a), 1)
            lh = spectral(hedge)
            L += 2 * lh + sqrt_up(2) * (abs(F(origin[0], od)) + sqrt_up(len(a)) * lh)
        d = lcm(*(k for _, k in terms))
        worst = F(max(sum(v * (d // k) for v, k in terms)), d)
        rad = sqrt_up(sum((b - a) ** 2 for a, b in bounds)) / (2 * (grid - 1))
        repair = max(F(0), worst + L * rad)
        if len(cash) < j:
            cash.append(repair)
        else:
            cash[j - 1] = max(cash[j - 1], repair)
        obs = (
            audit_function(
                gap_function(net, t, kind, j, seg),
                [float(a) for a, b in bounds],
                [float(b) for a, b in bounds],
                np.random.default_rng(761 + j),
                100000,
                200,
            )
            if pgd
            else None
        )
        logs.append(
            dict(
                date=j,
                branch=str(seg),
                nodes=grid ** len(bounds),
                spectral=float(L),
                max_grid_exact=str(worst),
                cover_half_diagonal=str(rad),
                repair_exact=str(repair),
                observed=obs,
            )
        )
    with localcontext() as ctx:
        ctx.prec = 55
        ctx.rounding = ROUND_CEILING
        stat = (
            (2 * upward(F(40 * t)).ln().next_plus() / n).sqrt().next_plus()
            * upward(static)
            if n
            else 0
        )
        price = upward(raw + sum(cash)) + stat
    return dict(
        raw_value=float(raw),
        local_pgd=max(
            (v["observed"] for v in logs if v["observed"] is not None), default=None
        ),
        local_spectral=max(v["spectral"] for v in logs),
        repair=upper_float(sum(cash)),
        stat_margin=float(stat),
        cert_value=upper_float(F(price)),
        certified_decimal=str(price),
        grid_nodes=sum(r["nodes"] for r in logs),
        blocks=logs,
    )


def full_payoff_upper(kind, lo, hi):
    a = np.maximum(-lo, hi)
    if kind in ("band", "butterfly"):
        b = upper_float(F(3, 20)) if kind == "band" else 0.25
        return np.maximum(
            0, np.nextafter(b - np.maximum(0, np.maximum(lo, -hi)), np.inf)
        )
    if kind == "huber":
        # Huber is the minimum of neither branch globally. Evaluate piecewise
        # on an upper-rounded radius; the quadratic extension is always a majorant.
        q = np.nextafter(
            np.nextafter(a * a, np.inf) / np.nextafter(0.3, -np.inf), np.inf
        )
        return np.where(
            a > upper_float(F(3, 20)),
            np.nextafter(a - np.nextafter(0.075, -np.inf), np.inf),
            q,
        )
    return a
