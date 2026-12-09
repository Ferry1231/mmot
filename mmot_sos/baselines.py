"""Continuous evaluations of grid duals, path-space entropic projections, and neural duals."""

from time import perf_counter
import numpy as np
from scipy.special import logsumexp
from scipy.optimize import nnls
from .marginals import Law, family_a_grid, check_order, STEP, shifts, beta_call
from .grid import grid_lp, refined_lp
from .certifier import audit_function
from fractions import Fraction as F


def fitted_grid(T, samples=None, stride=2):
    """Estimate the initial lattice mass using all marginal histograms and the known kernel."""
    source = family_a_grid(T)[0]
    h = float(STEP)
    bins = np.unique(np.round(source.x / (stride * h)).astype(int)) * stride
    if len(bins) < 2:
        raise ValueError("grid too coarse")
    nearest = np.argmin(abs(source.x[:, None] - h * bins), axis=1)
    p = np.bincount(nearest, weights=source.p, minlength=len(bins))
    matrices = []
    supports = []
    hist = []
    for t in range(T):
        js = np.array([2 * i - t for i in range(t + 1)])
        allx = bins[:, None] + js
        x, ids = np.unique(allx, return_inverse=True)
        ids = ids.reshape(allx.shape)
        A = np.zeros((len(x), len(p)))
        for i, (_, mass) in enumerate(shifts(t + 1)):
            A[ids[:, i], np.arange(len(p))] += float(mass)
        matrices.append(A)
        supports.append(h * x)
        if samples is not None:
            k = np.searchsorted(h * (x[1:] + x[:-1]) / 2, samples[:, t])
            hist.append(np.bincount(k, minlength=len(x)) / len(k))
    if samples is not None:
        p = nnls(np.vstack(matrices), np.concatenate(hist))[0]
        p /= sum(p)
    laws = []
    for x, A in zip(supports, matrices):
        mass = A @ p
        laws.append(Law(x[mass > 0], mass[mass > 0]))
    check_order(laws)
    return laws


def interp_state(states, values):
    """Linear interpolation along sum and price, with constant extension at the grid boundary."""
    axis = np.unique(states[:, 0])
    rows = [(states[states[:, 0] == x, 1], values[states[:, 0] == x]) for x in axis]

    def interp(x, total):
        left = np.clip(np.searchsorted(axis, x) - 1, 0, len(axis) - 2)
        w = np.clip((x - axis[left]) / (axis[left + 1] - axis[left]), 0, 1)
        out = np.zeros_like(x)
        for j in np.unique(np.r_[left, left + 1]):
            for idx, weight in [(left, 1 - w), (left + 1, w)]:
                mask = idx == j
                out[mask] += weight[mask] * np.interp(total[mask], *rows[j])
        return out

    return interp


def grid_strategy(grid, phi, hedge):
    hs = [interp_state(z, h) for z, h in zip(grid.states, hedge)]

    def path_value(paths):
        value = np.zeros(len(paths))
        total = np.cumsum(paths, axis=1)
        for i, (l, p) in enumerate(zip(grid.laws, phi)):
            x = paths[:, i]
            value += np.interp(x, l.x, p)
            if i < len(hs):
                value += hs[i](x, total[:, i]) * (paths[:, i + 1] - x)
        return value

    return dict(price=path_value, phi=phi, grid=grid)


def grid_expectation(grid, phi, samples=None):
    out = 0.0
    for t, (law, p) in enumerate(zip(grid.laws, phi), 1):
        if samples is not None:
            out += np.mean(np.interp(samples[:, t - 1], law.x, p))
        else:
            slopes = np.r_[0, np.diff(p) / np.diff(law.x), 0]
            calls = np.array(
                [
                    sum(float(w * beta_call(s, F(k))) for s, w in shifts(t))
                    for k in law.x
                ]
            )
            out += p[0] + np.diff(slopes) @ calls
    return out


def lp_strategy(grid, step=None):
    dual, meta = (
        grid_lp(grid)
        if step is None
        else refined_lp(grid, step, primal_pricing=True, return_dual=True)
    )
    phi = [dual[j] for j in grid.marginal_rows]
    hedge = [dual[j] for j in grid.mart_rows]
    return grid_strategy(grid, phi, hedge), meta


def entropic(grid, eps=0.015, tol=3e-6, max_sweeps=300):
    """KL projections on Markov path density. State-specific exponential tilts
    enforce martingale rows. Forward/backward messages avoid a path tensor.
    Marginal IPFP updates can disturb the martingale rows, so monitor both.
    """
    start = perf_counter()
    T = len(grid.laws)
    # The sum is not needed at maturity except to evaluate the payoff edge.
    phi = [np.zeros(len(l.p)) for l in grid.laws]
    hedge = [np.zeros(len(z)) for z in grid.states[:-1]]
    init = grid.laws[0].p

    def messages(project):
        beta = np.zeros(len(grid.states[-1]))
        transitions = [None] * (T - 1)
        for t in range(T - 2, -1, -1):
            src, j, dst = grid.edges[t]
            l = grid.laws[t + 1]
            y = l.x
            dx = y[None, :] - grid.states[t][:, 0, None]
            base = (np.log(l.p) - phi[t + 1] / eps)[None, :] + (
                grid.cost[grid.slices[t]] / eps + beta[dst]
            ).reshape(dx.shape)
            if project:
                # The log ratio of positive and negative first moments has
                # derivative bounded away from zero on a finite price grid.
                # Separate log-sum-exp evaluations keep both tails visible.
                scale = hedge[t] / eps
                logdx = np.log(np.where(dx != 0, abs(dx), 1.0))
                pos = np.where(dx > 0, base + logdx, -np.inf)
                neg = np.where(dx < 0, base + logdx, -np.inf)
                if np.any(~np.isfinite(pos.max(axis=1))) or np.any(
                    ~np.isfinite(neg.max(axis=1))
                ):
                    raise ValueError("state lacks a two-sided martingale transition")
                low = np.full(len(scale), -np.inf)
                high = -low
                for _ in range(45):
                    logp = pos - scale[:, None] * dx
                    logm = neg - scale[:, None] * dx
                    ap = logp.max(axis=1)
                    am = logm.max(axis=1)
                    wp = np.exp(logp - ap[:, None])
                    wm = np.exp(logm - am[:, None])
                    sp = wp.sum(axis=1)
                    sm = wm.sum(axis=1)
                    residual = (ap - am) + np.log(sp / sm)
                    if np.max(abs(residual)) < 1e-9:
                        break
                    slope = (wp * dx).sum(axis=1) / sp - (wm * dx).sum(axis=1) / sm
                    low = np.where(residual > 0, scale, low)
                    high = np.where(residual < 0, scale, high)
                    new = scale + residual / slope
                    bad = (new < low) | (new > high)
                    new[bad] = (low[bad] + high[bad]) / 2
                    scale = new
                hedge[t] = scale * eps
            u = base - (hedge[t] / eps)[:, None] * dx
            beta = logsumexp(u, axis=1)
            transitions[t] = np.exp(u - beta[:, None])
        initial = np.log(init) - phi[0] / eps + beta
        logZ = logsumexp(initial)
        flow = np.exp(initial - logZ)
        marg = [flow]
        drift = 0.0
        for t, p in enumerate(transitions):
            src, j, dst = grid.edges[t]
            weights = flow[:, None] * p
            dx = grid.laws[t + 1].x[None, :] - grid.states[t][:, 0, None]
            drift = max(drift, np.max(abs((weights * dx).sum(axis=1))))
            marg.append(weights.sum(axis=0))
            flow = np.bincount(
                dst, weights=weights.ravel(), minlength=len(grid.states[t + 1])
            )
        return marg, logZ, drift

    # Start with simultaneous Sinkhorn marginal projections. Then accelerate
    # the same log-partition dual using its forward marginal gradient.
    for it in range(min(6, max_sweeps)):
        marg, logZ, drift = messages(True)
        err = max(max(abs(m - l.p)) for m, l in zip(marg, grid.laws))
        if max(err, drift) < tol:
            break
        for p, m, l in zip(phi, marg, grid.laws):
            p += eps / T * np.log(np.maximum(m, 1e-300) / l.p)
    if max(err, drift) >= tol and max_sweeps > 6:
        from scipy.optimize import minimize

        weights = np.concatenate([l.p for l in grid.laws])
        pre = np.sqrt(np.maximum(weights, 1e-8))
        cuts = np.cumsum([len(p) for p in phi])[:-1]

        def partition(u):
            for old, new in zip(phi, np.split(eps * u / pre, cuts)):
                old[:] = new
            m, z, d = messages(True)
            return z + (weights / pre) @ u, (weights - np.concatenate(m)) / pre

        res = minimize(
            partition,
            np.concatenate(phi) * pre / eps,
            method="L-BFGS-B",
            jac=True,
            options={
                "maxiter": max_sweeps - 6,
                "ftol": 1e-14,
                "gtol": tol / 5,
                "maxls": 30,
                "maxcor": 12,
            },
        )
        for old, new in zip(phi, np.split(eps * res.x / pre, cuts)):
            old[:] = new
        it += res.nit
    marg, logZ, drift = messages(True)
    err = max(max(abs(m - l.p)) for m, l in zip(marg, grid.laws))
    phi[0] += eps * logZ
    strategy = grid_strategy(grid, phi, hedge)
    return strategy, dict(
        status="converged" if max(err, drift) < tol else "residual_above_tolerance",
        iterations=it + 1,
        wall_seconds=perf_counter() - start,
        primal_residual=max(err, drift),
        dual_residual=max(
            drift,
            max(
                max(abs(m - l.p) / np.sqrt(np.maximum(l.p, 1e-8)))
                for m, l in zip(marg, grid.laws)
            ),
        ),
        dual_residual_note="Preconditioned log-partition gradient infinity norm including hedge stationarity",
        entropy_epsilon=eps,
    )


class Net:
    """One-hidden-layer ReLU MLP with explicit reverse mode and Adam."""

    def __init__(self, d, width, rng):
        self.par = [
            rng.uniform(-np.sqrt(3) * 0.6, np.sqrt(3) * 0.6, (d, width)),
            rng.uniform(-0.5, 0.5, width),
            rng.uniform(-np.sqrt(3) * 0.08, np.sqrt(3) * 0.08, width),
            np.zeros(1),
        ]
        self.m = [np.zeros_like(a) for a in self.par]
        self.v = [np.zeros_like(a) for a in self.par]

    def __call__(self, x):
        A, b, c, e = self.par
        return np.maximum(x @ A + b, 0) @ c + e

    def step(self, x, dout, rate, it):
        A, b, c, e = self.par
        z = x @ A + b
        dz = (dout[:, None] * c) * (z > 0)
        grad = [
            x.T @ dz,
            dz.sum(axis=0),
            np.maximum(z, 0).T @ dout,
            np.array([dout.sum()]),
        ]
        for p, m, v, g in zip(self.par, self.m, self.v, grad):
            m *= 0.9
            m += 0.1 * g
            v *= 0.999
            v += 0.001 * g**2
            p -= rate * (m / (1 - 0.9**it)) / (np.sqrt(v / (1 - 0.999**it)) + 1e-8)


def neural(T, K, samples=None, seed=2027, steps=1000, width=16):
    from .marginals import family_a_samples

    rng = np.random.default_rng(seed)
    phi = [Net(1, width, rng) for _ in range(T)]
    hedge = [Net(1 if j == 0 else 2, width, rng) for j in range(T - 1)]
    vs = [Net(2, width, rng) for _ in range(1, T)]
    obs = family_a_samples(T, 32768, seed + 1) if samples is None else samples
    tic = perf_counter()
    for it in range(1, steps + 1):
        n = 192
        x = rng.uniform(-1, 1, (n, T))
        # Oversample the region carrying marginal mass and trajectories near a kink.
        x[: n // 2] = obs[rng.integers(len(obs), size=n // 2)]
        s = x.cumsum(axis=1) / np.arange(1, T + 1)
        args = [x[:, 0, None]] + [np.stack([x[:, j], s[:, j]], 1) for j in range(1, T)]
        v = [0] + [net(z) for net, z in zip(vs, args[1:])] + [abs(s[:, -1] - K)]
        h = [net(z) for net, z in zip(hedge, args)]
        obj = obs[rng.integers(len(obs), size=n)]
        ds = []
        for j, p in enumerate(phi):
            gap = v[j + 1] - v[j] - p(x[:, j, None])
            if j < T - 1:
                gap -= h[j] * (x[:, j + 1] - x[:, j])
            d = (30 + 70 * it / steps) * np.maximum(gap, 0) / n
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


def neural_expect(phi, samples=None):
    total = F(0)
    for t, net in enumerate(phi, 1):
        A, b, c, e = net.par
        total += F(e[0])
        for slope, offset, coef in zip(A[0], b, c):
            a, d, w = map(F, (slope, offset, coef))
            if samples is not None:
                z = samples[:, t - 1]
                # Test the exact sign near activation boundaries.
                expected = sum(max(F(0), a * F(x) + d) for x in z) / len(z)
            elif a:
                strike = -d / a
                call = sum(p * beta_call(s, strike) for s, p in shifts(t))
                expected = a * call if a > 0 else -a * (call + strike)
            else:
                expected = max(d, 0)
            total += w * expected
    return total


def audit_baseline(strategy, T, K, n_random=100000, n_pgd=200):
    f = lambda x: abs(x.mean(axis=1) - K) - strategy["price"](x)
    return audit_function(
        f, [-1] * T, [1] * T, np.random.default_rng(2027), n_random, n_pgd
    )
