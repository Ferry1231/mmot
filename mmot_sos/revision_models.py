"""Separable one-dimensional dominance SDPs and tensor control-point chain LPs."""

from fractions import Fraction as F
from functools import lru_cache
from math import comb, lcm, prod
from time import perf_counter
import cvxpy as cp
import numpy as np
from scipy.sparse import csc_matrix
from .sdp_builder import ChainSDP, Block


class MomentStaticSOS(ChainSDP):
    """One independent split-interval univariate SOS per date, jointly dispatched."""

    univariate = True


@lru_cache(None)
def axis_net(n, lo, hi):
    """k,j entry is control point k of T_j on [lo,hi] at degree n."""
    polynomials = [[F(1)]]
    if n:
        polynomials.append([lo, hi - lo])
    for j in range(2, n + 1):
        p = [F(0)] * (j + 1)
        for i, v in enumerate(polynomials[-1]):
            p[i] += 2 * lo * v
            p[i + 1] += 2 * (hi - lo) * v
        for i, v in enumerate(polynomials[-2]):
            p[i] -= v
        polynomials.append(p)
    mat = np.array(
        [
            [
                sum(v * F(comb(k, i), comb(n, i)) for i, v in enumerate(poly) if i <= k)
                for poly in polynomials
            ]
            for k in range(n + 1)
        ],
        dtype=object,
    )
    den = lcm(*(v.denominator for v in mat.flat))
    return (
        np.asarray(mat, float),
        np.array([int(v * den) for v in mat.flat], dtype=object).reshape(mat.shape),
        den,
    )


class ChainBernsteinLP(ChainSDP):
    def __init__(
        self, T, r, K=0, mode="exact", payoff="straddle", convention="same", elevation=0
    ):
        if mode not in ("exact", "cheb_l1_robust"):
            raise ValueError(
                "control LP supports exact and Chebyshev robust objectives"
            )
        if convention not in ("same", "theorem"):
            raise ValueError(convention)
        self.convention = convention
        self.elevation = elevation
        self.base = 2 * ((2 * ((r + 1) // 2)) // 8)
        self.ncontrol = 0
        super().__init__(T, r, K, mode=mode, payoff=payoff)
        self.restricted = np.array(
            [
                i
                for key, (ids, exps) in self.fields.items()
                for i, e in zip(ids, exps)
                if not self.allowed(key[0], e)
            ],
            dtype=int,
        )
        if len(self.restricted):
            self.constraints.append(self.w[self.restricted] == 0)
            self.problem = cp.Problem(self.problem.objective, self.constraints)

    def allowed(self, name, e):
        if self.convention == "same":
            return True
        return max(e) <= self.base and (name != "h" or e[0] < self.base)

    def _positivity(
        self, t, kind, d, degree, rows, local, transform, constant, generators, maxima
    ):
        keep = {
            i
            for (name, _), (ids, exps) in self.fields.items()
            for i, e in zip(ids, exps)
            if self.allowed(name, e)
        }
        active = np.array([i in keep for i in local])
        terms = list(rows)
        used = set(constant) | {
            terms[i] for i, j in zip(transform.i, transform.j) if active[j]
        }
        ns = tuple(
            max((k[j] for k in used), default=0) + self.elevation for j in range(d)
        )
        limits = [(F(-1), F(1))] * d
        if kind in self.branches:
            limits[-1] = self.branches[kind][:2]
        maps = [axis_net(n, *box) for n, box in zip(ns, limits)]
        valid = [k for k in terms if all(a <= b for a, b in zip(k, ns))]
        selected = np.array([rows[k] for k in valid])
        net = np.ones(tuple(n + 1 for n in ns) + (len(valid),))
        for j, mat in enumerate(maps):
            shape = [1] * d + [len(valid)]
            shape[j] = ns[j] + 1
            net *= mat[0][:, [k[j] for k in valid]].reshape(shape)
        net = net.reshape(-1, len(valid))
        P = csc_matrix(net) @ transform.matrix[selected][:, active]
        rhs = net @ np.array([float(constant.get(k, 0)) for k in valid])
        self.constraints.append(P @ self.w[local[active]] + rhs >= 0)
        b = Block(t, kind, local, transform, constant, rows, [])
        b.maps = maps
        b.ns = ns
        b.selected = valid
        self.blocks.append(b)
        self.ncontrol += prod(n + 1 for n in ns)

    def control_margin(self, b, w):
        vals, den = b.transform.exact(w[b.local])
        common = lcm(den, *(F(v).denominator for v in b.constant.values()))
        vals = vals * (common // den)
        for k, v in b.constant.items():
            vals[b.rows[k]] += int(v * common)
        net = np.zeros(tuple(n + 1 for n in b.ns), dtype=object)
        for k, i in b.rows.items():
            if all(a <= n for a, n in zip(k, b.ns)):
                net[k] = vals[i]
            elif vals[i] != 0:
                raise ArithmeticError("decision outside declared degree")
        for j, (_, mat, scale) in enumerate(b.maps):
            tmp = np.moveaxis(net, j, 0)
            net = np.moveaxis(
                (mat @ tmp.reshape(len(mat), -1)).reshape(tmp.shape), 0, j
            )
            common *= scale
        return max(F(0), F(-min(net.flat), common))

    def solve(self, moments, n=None, delta=0.05):
        self.m.value = np.array(moments, float)
        self.radius.value = (
            np.sqrt(2 * np.log(2 * self.T * self.r / float(delta)) / n)
            if self.mode == "cheb_l1_robust"
            else 0
        )
        tic = perf_counter()
        try:
            self.problem.solve(
                solver="SCIPY",
                scipy_options={
                    "method": "highs-ipm",
                    "primal_feasibility_tolerance": 1e-9,
                    "dual_feasibility_tolerance": 1e-9,
                },
            )
            if self.w.value is None:
                raise cp.error.SolverError(str(self.problem.status))
            solver = "HiGHS IPM"
        except cp.error.SolverError:
            self.problem.solve(solver="CLARABEL", max_threads=1)
            solver = "CLARABEL LP"
        info = dict(
            status=self.problem.status,
            solver=solver,
            solve_seconds=perf_counter() - tic,
            variables=self.w.size
            + (self.T * self.r if self.mode == "cheb_l1_robust" else 0),
            constraints=sum(c.size for c in self.constraints)
            + (2 * self.T * self.r if self.mode == "cheb_l1_robust" else 0),
            control_points=self.ncontrol,
        )
        if self.w.value is None:
            return None, info
        w = self.w.value.copy()
        w[self.restricted] = 0
        return dict(w=w, Q=[[] for _ in self.blocks]), info
