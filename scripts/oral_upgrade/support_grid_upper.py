"""Continuum upper bound by independently rounding each coordinate inside its band.

For fixed grid history up to t-1, interpolation of h_t(Y_1:t)(Y_{t+1}-Y_t)
differs from its continuous hedge by Cov(h_t(Y_1:t), Y_t). The maximal
negative covariance over one interval is its width times the downward jump / 4.
"""

from campaign import F, np, save, parallel
from bench import payoff, laws
from r3_laws import call
from mmot_sos.grid import state_grid
from mmot_sos.marginals import Law
from scipy.sparse import coo_matrix, hstack, vstack, csr_matrix
from scipy.optimize import linprog
from time import perf_counter
from itertools import product


def upper(job):
    t, kind, den = job
    tic = perf_counter()
    b = F(1, 25)
    grids = []
    bands = []
    for law in laws("H1", t):
        axis = []
        mass = []
        parts = []
        for d, p in zip(law.exact_x, law.exact_p):
            n = int(np.ceil(float(b * den)))
            z = [d + F(i, den) for i in range(-n, n + 1)]
            calls = [call(d, v, b) for v in z]
            v = [(a - c) * den for a, c in zip(calls, calls[1:])]
            weights = [p * (a - c) for a, c in zip([1] + v, v + [0])]
            assert min(weights) >= 0 and sum(weights) == p
            parts.append(z)
            axis += z
            mass += weights
        grids.append(
            Law(np.array(axis, float), np.array(mass, float), tuple(axis), tuple(mass))
        )
        bands.append(parts)
    g = state_grid(grids, 0)
    nv = len(g.rhs)
    ne = len(g.cost)
    g.cost[g.slices[-1]] = payoff(
        kind, g.states[-1][g.edges[-1][2], 0], g.states[-1][g.edges[-1][2], 1] / t, t
    )
    rr = []
    cc = []
    vv = []
    edges = []
    for i in range(t - 1):
        states = g.states[i]
        hidx = {
            (round(x * den * 64), round(s * den * 64)): int(h)
            for (x, s), h in zip(states, g.mart_rows[i])
        }
        prev = {round(s * den * 64) for _, s in g.states[i - 1]} if i else {0}
        for total in prev:
            for z in bands[i]:
                for left, right in zip(z, z[1:]):
                    a = int(left * den * 64)
                    c = int(right * den * 64)
                    j = hidx[a, total + a]
                    k = hidx[c, total + c]
                    row = len(edges)
                    edges.append((i, j, k))
                    rr.extend([row] * 3)
                    cc.extend([j, k, nv + i])
                    vv.extend([1 / (4 * den), -1 / (4 * den), -1])
    A = vstack(
        [
            hstack([-g.matrix.T, csr_matrix((ne, t - 1))]),
            coo_matrix((vv, (rr, cc)), shape=(len(edges), nv + t - 1)),
        ]
    ).tocsr()
    lp = linprog(
        np.r_[g.rhs, np.ones(t - 1)],
        A_ub=A,
        b_ub=np.r_[-g.cost, np.zeros(len(edges))],
        bounds=[(None, None)] * nv + [(0, None)] * (t - 1),
        method="highs",
        options={"threads": 1},
    )
    assert lp.success, lp.message
    # Quantize to a common dyadic scale to permit fast exact-integer DP.
    scale = 2**42
    w = [int(round(a * scale)) for a in lp.x]
    debt = [F(0) for _ in range(t - 1)]
    for i, j, k in edges:
        debt[i] = max(debt[i], F(w[j] - w[k], 4 * den * scale))
    phi = [[w[j] for j in ids] for ids in g.marginal_rows]
    price = sum(
        F(v, scale) * m for l, p in zip(grids, phi) for v, m in zip(p, l.exact_p)
    )
    unit = den * 64
    path = np.array([int(v) * unit for v in phi[0]], dtype=object)
    for j, (src, yi, dst) in enumerate(g.edges):
        x = np.rint(g.states[j][:, 0] * unit).astype(int)
        y = np.rint(grids[j + 1].x * unit).astype(int)
        hedge = np.array([w[i] for i in g.mart_rows[j]], object)
        v = (
            path[src]
            + hedge[src] * (y[yi] - x[src])
            + np.array(phi[j + 1], object)[yi] * unit
        )
        nxt = np.full(len(g.states[j + 1]), max(v) + 1, dtype=object)
        np.minimum.at(nxt, dst, v)
        path = nxt
    lattice_debt = max(
        F(0),
        max(
            payoff(kind, F(round(x * unit), unit), F(round(s * unit), unit * t), t)
            - F(v, unit * scale)
            for (x, s), v in zip(g.states[-1], path)
        ),
    )
    return dict(
        T=t,
        payoff=kind,
        denominator=den,
        upper=str(price + sum(debt) + lattice_debt),
        lattice_debt=str(lattice_debt),
        covariance_repair=str(sum(debt)),
        grid_edges=ne,
        seconds=perf_counter() - tic,
    )


if __name__ == "__main__":
    import sys

    kind = sys.argv[1]
    dens = [int(v) for v in sys.argv[2:]] or [64, 128]
    rows = list(parallel(upper, list(product([3, 4], [kind], dens)), 4))
    save(rows, f"support_grid_upper_{kind}.csv")
    print([(r["T"], r["denominator"], float(F(r["upper"]))) for r in rows], flush=True)
