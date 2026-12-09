"""Finite-state occupation LP. Keep the exact running sum on lattice supports."""

from dataclasses import dataclass
from time import perf_counter
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix


@dataclass
class Grid:
    laws: list
    states: list
    edges: list
    matrix: object
    rhs: np.ndarray
    cost: np.ndarray
    marginal_rows: list
    flow_rows: list
    mart_rows: list
    slices: list


def state_grid(laws, K, settle_affine=False):
    T = len(laws)
    states = [np.column_stack([laws[0].x, laws[0].x])]
    edges = []
    slices = []
    mrows = []
    frows = []
    hrows = []
    rhs = []
    for l in laws:
        mrows.append(np.arange(len(l.p)) + len(rhs))
        rhs.extend(l.p)
    row = []
    col = []
    data = []
    costs = []

    def entries(i, j, v):
        row.append(i)
        col.append(j)
        data.append(np.broadcast_to(v, j.shape))

    for t in range(T - 1):
        z = states[t]
        y = laws[t + 1].x
        ns = len(z)
        src = np.repeat(np.arange(ns), len(y))
        target = np.tile(np.arange(len(y)), ns)
        yall = y[target]
        total = z[src, 1] + yall
        cost = abs(total / T - K) if t == T - 2 else np.zeros(len(src))
        if settle_affine:
            # When every possible continuation is on one side of the strike,
            # its conditional price is affine. Book it now and retain just x.
            # Any future martingale kernel at that x lifts to all paid histories.
            sentinel = float(T + 2)
            paid = z[src, 1] == sentinel
            future = laws[t + 2 :]
            known = (total + sum(l.x.min() for l in future) >= T * K) | (
                total + sum(l.x.max() for l in future) <= T * K
            )
            cost = np.where(
                known & ~paid, abs((total + len(future) * yall) / T - K), 0.0
            )
            total = np.where(paid | known, sentinel, total)
        # Dyadic lattice is required for exact merging; unique also handles non-lattice sums.
        nxt, dst = np.unique(
            np.stack([yall, total], axis=1), axis=0, return_inverse=True
        )
        dst = dst.reshape(-1)
        states.append(nxt)
        edges.append((src, target, dst))
        start = sum(len(v) for v in costs)
        ids = np.arange(len(src)) + start
        slices.append(slice(start, start + len(src)))
        if t == 0:
            entries(mrows[0][src], ids, 1)
        else:
            entries(frows[t - 1][src], ids, 1)
        entries(mrows[t + 1][target], ids, 1)
        hrows.append(np.arange(ns) + len(rhs))
        rhs.extend(np.zeros(ns))
        entries(hrows[t][src], ids, yall - z[src, 0])
        if t < T - 2:
            frows.append(np.arange(len(nxt)) + len(rhs))
            rhs.extend(np.zeros(len(nxt)))
            entries(frows[t][dst], ids, -1)
        costs.append(cost)
    A = coo_matrix(
        (np.concatenate(data), (np.concatenate(row), np.concatenate(col))),
        shape=(len(rhs), sum(map(len, costs))),
    ).tocsr()
    return Grid(
        laws,
        states,
        edges,
        A,
        np.asarray(rhs),
        np.concatenate(costs),
        mrows,
        frows,
        hrows,
        slices,
    )


def grid_lp(grid):
    tic = perf_counter()
    sol = linprog(
        -grid.cost,
        A_eq=grid.matrix,
        b_eq=grid.rhs,
        method="highs",
        options={
            "primal_feasibility_tolerance": 1e-9,
            "dual_feasibility_tolerance": 1e-9,
        },
    )
    elapsed = perf_counter() - tic
    if not sol.success:
        raise RuntimeError(sol.message)
    dual = -sol.eqlin.marginals
    return dual, dict(
        value=-sol.fun,
        dual_value=dual @ grid.rhs,
        solver="HiGHS",
        status=sol.message,
        primal_residual=max(abs(grid.matrix @ sol.x - grid.rhs)),
        dual_residual=max(0, max(grid.cost - grid.matrix.T @ dual)),
        wall_seconds=elapsed,
    )


def refined_lp(g, step, return_flow=False, primal_pricing=False, return_dual=False):
    """Warm-started finite LP column generation with full reduced-cost pricing."""
    import highspy

    h = highspy.Highs()
    for key, val in [
        ("output_flag", False),
        ("threads", 1),
        ("solver", "simplex"),
        ("primal_feasibility_tolerance", 1e-7),
        ("dual_feasibility_tolerance", 1e-10),
    ]:
        h.setOptionValue(key, val)
    A = g.matrix.tocsc()
    flow_scale = 1e6
    h.addRows(len(g.rhs), flow_scale * g.rhs, flow_scale * g.rhs, 0, [], [], [])
    chosen = np.zeros(len(g.cost), bool)
    ids = []

    def insert(ix):
        ix = np.asarray(ix)
        B = A[:, ix]
        h.addCols(
            len(ix),
            -g.cost[ix],
            np.zeros(len(ix)),
            np.full(len(ix), highspy.kHighsInf),
            B.nnz,
            B.indptr.astype(np.int32),
            B.indices.astype(np.int32),
            B.data,
        )
        ids.extend(ix.tolist())
        chosen[ix] = True

    seed = []
    for t, (src, j, dst) in enumerate(g.edges):
        dx = g.laws[t + 1].x[j] - g.states[t][src, 0]
        seed.extend(g.slices[t].start + np.flatnonzero(abs(dx) <= step + 1e-12))
    insert(seed)
    tic = perf_counter()
    for it in range(1500):
        if it == 1 and primal_pricing:
            h.setOptionValue("simplex_strategy", 4)
        h.run()
        if h.getModelStatus() != highspy.HighsModelStatus.kOptimal:
            raise RuntimeError(h.modelStatusToString(h.getModelStatus()))
        sol = h.getSolution()
        dual = -np.array(sol.row_dual)
        rc = g.cost - A.T @ dual
        if rc.max() <= 2e-9:
            break
        new = []
        for t, sl in enumerate(g.slices):
            ny = len(g.laws[t + 1].x)
            violation = np.where(chosen[sl], -np.inf, rc[sl]).reshape(-1, ny)
            picks = np.argpartition(violation, -2, axis=1)[:, -2:]
            k = (np.arange(len(picks))[:, None] * ny + picks).ravel()
            k = k[violation.ravel()[k] > 1e-9]
            new.extend(k + sl.start)
        if not new:
            raise ArithmeticError("nonzero full residual without new columns")
        insert(new)
    else:
        raise ArithmeticError("incomplete full-grid pricing")
    primal = np.zeros(len(g.cost))
    primal[ids] = np.array(sol.col_value) / flow_scale
    info = dict(
        value=g.cost @ primal,
        dual_value=dual @ g.rhs,
        solver="HiGHS column generation",
        status="optimal",
        primal_residual=np.max(abs(g.matrix @ primal - g.rhs)),
        dual_residual=max(0, rc.max()),
        wall_seconds=perf_counter() - tic,
        columns=len(ids),
        full_columns=len(primal),
        pricing_iterations=it + 1,
    )
    if return_dual:
        return dual, info
    return (primal, info) if return_flow else info
