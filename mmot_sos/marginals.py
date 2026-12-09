"""Compact atomic laws, moment-matched alternatives and finite support MMOT."""

from dataclasses import dataclass
from itertools import product
from time import perf_counter
import numpy as np
from numpy.polynomial import Chebyshev
from numpy.polynomial.chebyshev import chebvander
from scipy.optimize import linprog
from scipy.sparse import coo_matrix


@dataclass
class Law:
    x: np.ndarray
    p: np.ndarray
    exact_x: tuple = ()
    exact_p: tuple = ()

    def __post_init__(self):
        if (
            len(self.x) != len(self.p)
            or not np.all(abs(self.x) <= 1)
            or not np.all(self.p >= 0)
            or abs(sum(self.p) - 1) > 1e-12
        ):
            raise ValueError("invalid compact probability law")

    def moments(self, r):
        return self.p @ chebvander(self.x, r)

    def call(self, k):
        return np.maximum(self.x[:, None] - k, 0).T @ self.p


def check_order(laws):
    report = []
    for a, b in zip(laws, laws[1:]):
        knots = np.unique(np.r_[a.x, b.x, -1, 1])
        gap = b.call(knots) - a.call(knots)
        mean = abs(a.p @ a.x - b.p @ b.x)
        if mean > 1e-12 or min(gap) < -1e-12 or max(gap) <= 1e-12:
            raise ValueError("strict convex order failed")
        report.append((float(mean), float(min(gap)), float(max(gap))))
    return report


def remez_pair(r):
    """Even minimax approximation. Alternating extrema certify optimality."""
    if r < 2 or r % 2:
        raise ValueError("positive even degree required")
    m = r // 2
    x = np.sin(np.linspace(0, np.pi / 2, m + 2))
    signs = (-1.0) ** np.arange(m + 2)
    for _ in range(50):
        fit = np.linalg.solve(np.column_stack([chebvander(x, r)[:, ::2], signs]), x)
        coeff = np.zeros(r + 1)
        coeff[::2] = fit[:-1]
        roots = (Chebyshev(coeff).deriv() - 1).roots()
        ext = np.sort(
            roots.real[(abs(roots.imag) < 1e-11) & (roots.real > 0) & (roots.real < 1)]
        )
        new = np.r_[0, ext, 1]
        if len(new) != len(x):
            raise ArithmeticError("wrong extrema")
        if max(abs(new - x)) < 1e-13:
            break
        x = new
    else:
        raise ArithmeticError("Remez did not converge")
    nodes = np.r_[-x[:0:-1], x][:-1]
    from math import prod

    atoms = tuple(F(float(x)) for x in nodes)
    weights = [1 / prod(x - y for y in atoms if x != y) for x in atoms]

    def part(positive):
        subset = [(x, p) for x, p in zip(atoms, weights) if (p > 0) == positive]
        x, p = zip(*subset)
        p = tuple(v / sum(p) for v in p)
        return Law(np.array(x, float), np.array(p, float), x, p)

    return part(True), part(False), abs(fit[-1]), coeff


def moment_pair(r, T, rho=0.75):
    a, b, error, _ = remez_pair(r)
    noise = min((1 - rho) / max(1, T - 1), rho / (16 * r))

    def spread(law):
        laws = []
        from math import comb

        for t in range(T):
            xs = tuple(
                F(rho) * x + (2 * j - t) * F(noise)
                for x in law.exact_x
                for j in range(t + 1)
            )
            ps = tuple(
                p * F(comb(t, j), 2**t) for p in law.exact_p for j in range(t + 1)
            )
            laws.append(Law(np.array(xs, float), np.array(ps, float), xs, ps))
        check_order(laws)
        return laws

    return spread(a), spread(b), error, noise


def finite_asian(laws, K=0):
    """HiGHS LP with a separate martingale row for every price history."""
    T = len(laws)
    shape = tuple(len(l.x) for l in laws)
    ids = np.indices(shape).reshape(T, -1)
    prices = np.array([l.x[i] for l, i in zip(laws, ids)])
    cost = abs(prices.mean(axis=0) - K)
    cols = np.arange(len(cost))
    rows, vals, rhs = [], [], []
    for t, l in enumerate(laws):
        rows.append(len(rhs) + ids[t])
        vals.append(np.ones_like(cost))
        rhs.extend(l.p)
    for t in range(T - 1):
        prefix = np.ravel_multi_index(ids[: t + 1], shape[: t + 1])
        rows.append(len(rhs) + prefix)
        vals.append(prices[t + 1] - prices[t])
        rhs.extend(np.zeros(prefix.max() + 1))
    A = coo_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.tile(cols, len(rows)))),
        shape=(len(rhs), len(cost)),
    ).tocsr()
    tic = perf_counter()
    sol = linprog(
        -cost,
        A_eq=A,
        b_eq=rhs,
        method="highs",
        options={
            "dual_feasibility_tolerance": 1e-10,
            "primal_feasibility_tolerance": 1e-10,
        },
    )
    elapsed = perf_counter() - tic
    if not sol.success:
        raise RuntimeError(sol.message)
    dual = -sol.eqlin.marginals
    return dict(
        value=-sol.fun,
        dual_value=float(dual @ rhs),
        solver="HiGHS",
        status=sol.message,
        primal_residual=float(max(abs(A @ sol.x - rhs))),
        wall_seconds=elapsed,
        dual_residual=float(np.maximum(cost - A.T @ dual, 0).max()),
    )


# A constant 1/32 step stays inside the box through T=16. All marginals are
# finite mixtures of translations of one continuous, compact Beta(5,5) law.
from fractions import Fraction as F
from math import comb
from functools import lru_cache

STEP = F(1, 32)
RADIUS = F(2, 5)


def shifts(t):
    if not 1 <= t <= 16:
        raise ValueError("Family A supports horizons 1..16")
    return [
        ((2 * j - (t - 1)) * STEP, F(comb(t - 1, j), 2 ** (t - 1))) for j in range(t)
    ]


@lru_cache(None)
def beta_power(j):
    return F(comb(4 + j, j), comb(9 + j, j))


@lru_cache(None)
def a_power(t, j):
    return sum(
        w
        * sum(
            comb(j, k) * (2 * RADIUS) ** k * (s - RADIUS) ** (j - k) * beta_power(k)
            for k in range(j + 1)
        )
        for s, w in shifts(t)
    )


@lru_cache(None)
def cheb_power(r):
    polys = [[1], [0, 1]]
    for k in range(2, r + 1):
        p = [0] + [2 * v for v in polys[-1]]
        for i, v in enumerate(polys[-2]):
            p[i] -= v
        polys.append(p)
    return polys[: r + 1]


def family_a_moments(T, r):
    return np.array(
        [
            [sum(v * a_power(t, i) for i, v in enumerate(p)) for p in cheb_power(r)]
            for t in range(1, T + 1)
        ],
        dtype=object,
    )


def family_a_samples(T, n, seed):
    streams = np.random.SeedSequence(seed).spawn(T)
    columns = []
    for t, stream in enumerate(streams):
        rng = np.random.default_rng(stream)
        columns.append(
            (2 * rng.beta(5, 5, n) - 1) * float(RADIUS)
            + (2 * rng.binomial(t, 0.5, n) - t) * float(STEP)
        )
    return np.column_stack(columns)


def sample_moments(samples, r):
    """Exact dyadic input values and integer summation, including the division by n."""
    rows = []
    for column in samples.T:
        pairs = [float(v).as_integer_ratio() for v in column]
        den = max(d for _, d in pairs)
        x = np.array([i * (den // j) for i, j in pairs], dtype=object)
        powers = np.ones(len(x), dtype=object)
        means = [F(1)]
        for j in range(1, r + 1):
            powers = powers * x
            means.append(F(sum(powers), len(x) * den**j))
        rows.append([sum(v * m for v, m in zip(p, means)) for p in cheb_power(r)])
    return np.array(rows, dtype=object)


def beta_call(shift, strike):
    """Exact E[(X+shift-K)+] for compact scaled Beta(5,5)."""
    strike = F(strike)
    u = max(F(0), min(F(1), (strike - shift + RADIUS) / (2 * RADIUS)))
    return 630 * sum(
        (-1) ** j
        * comb(4, j)
        * (
            (shift - RADIUS - strike) * (1 - u ** (5 + j)) / (5 + j)
            + 2 * RADIUS * (1 - u ** (6 + j)) / (6 + j)
        )
        for j in range(5)
    )


def expected_abs(shift, K):
    return 2 * beta_call(shift, K) - shift + F(K)


@lru_cache(None)
def continuous_bracket(T, K):
    """Feasible diffusion below, Jensen's triangle majorant above, in exact rationals."""
    lower = sum(
        expected_abs(
            sum((T - i - 1) * sign * STEP for i, sign in enumerate(path)) / T, K
        )
        for path in product([-1, 1], repeat=T - 1)
    ) / 2 ** (T - 1)
    upper = (
        sum(p * expected_abs(s, K) for t in range(1, T + 1) for s, p in shifts(t)) / T
    )
    return lower, upper


def family_a_order(T):
    from scipy.special import betainc

    k = np.linspace(-1, 1, 4097)
    calls = []
    for t in range(1, T + 1):
        c = np.zeros_like(k)
        for s, p in shifts(t):
            b = float(s - RADIUS)
            u = np.clip((k - b) / float(2 * RADIUS), 0, 1)
            c += float(p) * (
                (b - k) * (1 - betainc(5, 5, u))
                + float(RADIUS) * (1 - betainc(6, 5, u))
            )
        calls.append(c)
    gap = np.diff(calls, axis=0)
    if gap.min() < -2e-13 or np.any(gap.max(axis=1) < 1e-8):
        raise ValueError("convex order failed")
    return float(gap.min()), float(gap.max(axis=1).min())


def family_a_grid(T, subdiv=1):
    """Round X1 to its nearest lattice site, then apply the same independent spreads."""
    from scipy.special import betainc

    h = float(STEP) / subdiv
    j0 = int(np.ceil(float(RADIUS) / h))
    j = np.arange(-j0, j0 + 1)
    cdf = lambda x: betainc(5, 5, np.clip((x / float(RADIUS) + 1) / 2, 0, 1))
    p = cdf((j + 0.5) * h) - cdf((j - 0.5) * h)
    laws = []
    for t in range(T):
        x = np.arange(-j0 - t * subdiv, j0 + t * subdiv + 1)
        probs = np.zeros(len(x))
        for i in range(t + 1):
            start = 2 * i * subdiv
            probs[start : start + len(j)] += p * comb(t, i) / 2**t
        mask = probs > 0
        laws.append(Law(x[mask] * h, probs[mask]))
    check_order(laws)
    return laws


def component_asian(laws, K=0):
    """Split at common zero-potential barriers. Jensen equality for (x-b)+
    prevents every admissible martingale from crossing such a barrier b.
    """
    if not all(l.exact_x and l.exact_p for l in laws):
        return finite_asian(laws, K)
    base = len(laws[0].x)
    if any(len(l.x) != base * t for t, l in enumerate(laws, 1)):
        return finite_asian(laws, K)
    ranges = sorted(
        (
            min(laws[-1].exact_x[i * len(laws) : (i + 1) * len(laws)]),
            max(laws[-1].exact_x[i * len(laws) : (i + 1) * len(laws)]),
            i,
        )
        for i in range(base)
    )
    groups = []
    for lo, hi, i in ranges:
        if not groups or lo <= groups[-1][1]:
            if not groups:
                groups.append([lo, hi, [i]])
            else:
                groups[-1][1] = max(hi, groups[-1][1])
                groups[-1][2].append(i)
        else:
            groups.append([lo, hi, [i]])
    total = F(0)
    dual = F(0)
    pres = dres = 0.0
    tic = perf_counter()
    for lo, hi, group in groups:
        mass = sum(laws[0].exact_p[i] for i in group)
        if hi <= F(K) or lo >= F(K):
            part = sum(
                laws[0].exact_p[i] * abs(laws[0].exact_x[i] - F(K)) for i in group
            )
            total += part
            dual += part
            continue
        sub = []
        for t, l in enumerate(laws, 1):
            ids = [t * i + j for i in group for j in range(t)]
            p = np.array([float(l.exact_p[k] / mass) for k in ids])
            sub.append(
                Law(
                    l.x[ids],
                    p,
                    tuple(l.exact_x[k] for k in ids),
                    tuple(l.exact_p[k] / mass for k in ids),
                )
            )
        sol = finite_asian(sub, K)
        lower, upper = rational_path_bracket(sub, K)
        total += mass * lower
        dual += mass * upper
        pres = max(pres, sol["primal_residual"])
        dres = max(dres, sol["dual_residual"])
    return dict(
        value=float(total),
        dual_value=float(dual),
        exact_lower=str(total),
        exact_upper=str(dual),
        primal_residual=pres,
        dual_residual=dres,
        solver="HiGHS / affine component integration",
        status="optimal",
        wall_seconds=perf_counter() - tic,
    )


def rational_path_bracket(laws, K, payoff=None, martingale=True):
    """Recover exact rational primal/dual witnesses from a finite simplex basis."""
    import highspy
    import sympy as sp
    from scipy.sparse import csc_matrix

    paths = list(product(*(range(len(l.x)) for l in laws)))
    rows = []
    rhs = []
    for t, l in enumerate(laws):
        for j, p in enumerate(l.exact_p):
            rows.append([int(path[t] == j) for path in paths])
            rhs.append(p)
    for t in range(len(laws) - 1) if martingale else ():
        for past in sorted({path[: t + 1] for path in paths}):
            rows.append(
                [
                    laws[t + 1].exact_x[path[t + 1]] - laws[t].exact_x[path[t]]
                    if path[: t + 1] == past
                    else 0
                    for path in paths
                ]
            )
            rhs.append(0)
    A = sp.Matrix(rows)
    if payoff is None:
        payoff = lambda avg: abs(avg - F(K))
    c = sp.Matrix(
        [
            payoff(sum(l.exact_x[j] for l, j in zip(laws, path)) / len(laws))
            for path in paths
        ]
    )
    b = sp.Matrix(rhs)
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("threads", 1)
    h.setOptionValue("presolve", "off")
    ix = np.array(rhs, float)
    mat = csc_matrix(np.array(A, float))
    h.addRows(len(b), ix, ix, 0, [], [], [])
    h.addCols(
        len(c),
        -np.array(c, float).ravel(),
        np.zeros(len(c)),
        np.full(len(c), highspy.kHighsInf),
        mat.nnz,
        mat.indptr,
        mat.indices,
        mat.data,
    )
    h.run()
    if h.getModelStatus() != highspy.HighsModelStatus.kOptimal:
        raise RuntimeError(h.modelStatusToString(h.getModelStatus()))
    _, basic = h.getBasicVariables()
    identity = sp.eye(len(b))
    basis = sp.Matrix.hstack(
        *(A[:, int(j)] if j >= 0 else identity[:, -int(j) - 1] for j in basic)
    )
    inv = basis.inv()
    basic_x = inv * b
    x = sp.zeros(len(c), 1)
    for j, v in zip(basic, basic_x):
        if j >= 0:
            x[int(j)] = v
    if min(x) < 0 or A * x != b:
        raise ValueError("simplex basis failed exact primal verification")
    y = inv.T * sp.Matrix([c[int(j)] if j >= 0 else 0 for j in basic])
    debt = max(0, max(c - A.T * y))
    lower = F(c.dot(x))
    upper = F(b.dot(y) + debt)
    if not upper >= lower:
        raise ArithmeticError("inverted rational price interval")
    return lower, upper
