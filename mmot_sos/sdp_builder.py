"""Chain sparse SDP with coefficient matching in the tensor Chebyshev basis."""

import json
from dataclasses import dataclass
from fractions import Fraction as F
from itertools import combinations
from time import perf_counter
import warnings
import numpy as np
import cvxpy as cp
from .polynomial import indices, add, mul, scale, sequence, CoeffMap


@dataclass
class Gram:
    subset: tuple
    maximum: F
    basis: tuple
    transform: CoeffMap
    var: object


@dataclass
class Block:
    t: int
    kind: str
    local: np.ndarray
    transform: CoeffMap
    constant: dict
    rows: dict
    grams: list


class ChainSDP:
    def __init__(
        self,
        T,
        r,
        K=0,
        cone="schmudgen",
        mode="exact",
        dense=False,
        basis="chebyshev",
        tie_break=0.0,
        payoff="straddle",
        static_only=False,
    ):
        if basis not in ("chebyshev", "bernstein"):
            raise ValueError(basis)
        if (
            not np.isfinite(tie_break)
            or tie_break < 0
            or (tie_break and mode != "exact")
        ):
            raise ValueError(
                "tie_break requires exact moments and a nonnegative finite weight"
            )
        self.tie_break = float(tie_break)
        self.payoff = payoff
        self.static_only = static_only
        if payoff not in ("straddle", "butterfly", "capped") or (
            payoff != "straddle" and (basis != "chebyshev" or K != 0 or dense)
        ):
            raise ValueError("unsupported payoff, coordinate system or strike")
        self.basis = basis
        self.physical_strike = F(K)
        self.payoff_scale = F(1, 2) if basis == "bernstein" else F(1)
        if basis == "bernstein":
            K = 2 * F(K) - 1
        if T < 2 or r < 2 or not -1 <= K <= 1 or cone not in ("schmudgen", "putinar"):
            raise ValueError("invalid horizon, degree, strike or cone")
        if mode not in (
            "exact",
            "empirical_unreg",
            "cheb_l1_robust",
            "lipschitz_w1",
            "sample_split",
        ):
            raise ValueError(mode)
        self.T, self.r, self.K, self.cone, self.mode = T, r, F(K), cone, mode
        self.dense = dense
        self.univariate = getattr(self, "univariate", False)
        if self.univariate and (payoff != "straddle" or dense):
            raise ValueError(
                "the separable Jensen certificate requires a convex straddle"
            )
        b = F(1, 4)
        if payoff == "straddle":
            self.branches = {
                name: segment
                for name, segment in {
                    "plus": (
                        self.K,
                        F(1),
                        self.payoff_scale,
                        -self.K * self.payoff_scale,
                    ),
                    "minus": (
                        F(-1),
                        self.K,
                        -self.payoff_scale,
                        self.K * self.payoff_scale,
                    ),
                }.items()
                if segment[0] < segment[1]
            }
        else:
            cap = [(-1, -b, 0, b), (-b, 0, -1, 0), (0, b, 1, 0), (b, 1, 0, b)]
            self.branches = {
                f"branch{i}": tuple(
                    map(
                        F,
                        (
                            lo,
                            hi,
                            m if payoff == "capped" else -m,
                            c if payoff == "capped" else b - c,
                        ),
                    )
                )
                for i, (lo, hi, m, c) in enumerate(cap)
            }
        self.branches = self.terminal_branches(self.branches)
        self.fields = {}
        size = 0
        for t in range(1, T + 1):
            for name, d, degree in [
                ("phi", 1, r),
                ("v", 2, r),
                ("h", 1 if t == 1 else 2, r - 1),
                ("L", 1, 0),
            ]:
                if (
                    (self.univariate and name in ("v", "h"))
                    or (name == "v" and (t == 1 or dense))
                    or (name == "h" and t == T)
                    or (name == "L" and mode != "lipschitz_w1")
                ):
                    continue
                ids = indices(d, degree)
                self.fields[name, t] = (np.arange(size, size + len(ids)), ids)
                size += len(ids)
        self.w = cp.Variable(size)
        self.constraints = []
        # Static cash can be moved to maturity by shifting the intervening
        # Bellman constants. At equal population means the same is true for
        # linear holdings via constant predictable trades.
        for t in range(1, T) if not self.univariate else ():
            self.constraints.append(self.w[self.fields["phi", t][0][0]] == 0)
            if mode == "exact" and not tie_break and not static_only:
                self.constraints.append(self.w[self.fields["phi", t][0][1]] == 0)
        if static_only and not self.univariate:
            for t in range(1, T):
                self.constraints.append(self.w[self.fields["h", t][0]] == 0)
        self.blocks = []
        if self.univariate:
            for t in range(1, T + 1):
                for branch in self.branches:
                    self._block(t, branch, 1)
        elif dense:
            for sign in [-1, 1]:
                self._block(T, "dense" + str(sign), T)
        else:
            self._block(1, "initial", 2)
            for t in range(2, T):
                self._block(t, "interior", 3)
            for kind in self.branches:
                self._block(T, kind, 2)
        if mode == "lipschitz_w1":
            for t in range(1, T + 1):
                for kind in ["deriv+", "deriv-"]:
                    self._block(t, kind, 1)
        self.m = cp.Parameter((T, r + 1))
        self.radius = cp.Parameter(nonneg=True)
        alpha = cp.vstack([self.w[self.fields["phi", t][0]] for t in range(1, T + 1)])
        self.moment_objective = cp.sum(cp.multiply(alpha, self.m))
        obj = self.moment_objective
        if tie_break:
            obj += self.tie_break * cp.sum(cp.abs(alpha[:, 1:]))
        if mode in ("cheb_l1_robust", "sample_split"):
            obj += self.radius * cp.sum(cp.abs(alpha[:, 1:]))
        if mode == "lipschitz_w1":
            obj += self.radius * sum(
                self.w[self.fields["L", t][0][0]] for t in range(1, T + 1)
            )
        self.problem = cp.Problem(cp.Minimize(obj), self.constraints)

    def terminal_value(self, x, s):
        from .revision_math import payoff_value

        return payoff_value(s, self.payoff, float(self.K))

    def terminal_branches(self, branches):
        return branches

    def terminal_cost(self, kind, x, s, unit):
        _, _, slope, intercept = self.branches[kind]
        return add(scale(s, slope), unit, intercept)

    def _block(self, t, kind, d):
        r, K = self.r, self.K
        z = (0,) * d
        unit = {z: 1}
        axes = [{tuple(int(k == j) for k in range(d)): 1} for j in range(d)]
        x, s = axes[0], axes[min(1, d - 1)]
        generators = [add(unit, mul(a, a), -1) for a in axes]
        maxima = [F(1)] * d
        cols = {}
        constant = {}

        def field(name, step, args, sgn=1, factor=None):
            loc, idx = self.fields[name, step]
            seq = [sequence(a, r) for a in args]
            for j, k in zip(loc, idx):
                p = factor if factor is not None else unit
                for tab, n in zip(seq, k):
                    p = mul(p, tab[n])
                cols[j] = scale(p, sgn)

        if kind.startswith("dense"):
            sign = int(kind[5:])
            avg = {}
            for i, y in enumerate(axes):
                avg = add(avg, y)
                field("phi", i + 1, [y])
                if i + 1 < self.T:
                    args = [y] if i == 0 else [y, scale(avg, F(1, i + 1))]
                    field("h", i + 1, args, factor=add(axes[i + 1], y, -1))
            constant = scale(
                add(scale(avg, F(-sign, d)), unit, sign * K), self.payoff_scale
            )
        elif kind.startswith("deriv"):
            field("L", t, [x])
            loc, _ = self.fields["phi", t]
            sign = 1 if kind.endswith("+") else -1
            for j, index in enumerate(loc):
                cols[index] = {
                    (k,): sign * j * (1 if k == 0 else 2) for k in range(j - 1, -1, -2)
                }
        else:
            field("phi", t, [x])
            if t > 1 and not self.univariate:
                field("v", t, [x, s])
            if kind in self.branches:
                lo, hi, slope, intercept = self.branches[kind]
                axis = 0 if self.univariate else 1
                generators[axis] = mul(add(s, unit, -lo), add(scale(unit, hi), s, -1))
                maxima[axis] = (hi - lo) ** 2 / 4
                constant = scale(
                    self.terminal_cost(kind, x, s, unit),
                    F(-1, self.T if self.univariate else 1),
                )
            else:
                y = axes[-1]
                prev = x if t == 1 else s
                nxt = scale(add(scale(prev, t), y), F(1, t + 1))
                field("v", t + 1, [y, nxt], -1)
                field("h", t, [x] if t == 1 else [x, s], factor=add(y, x, -1))
        # Even total-degree truncation 2*ceil(r/2).
        degree = 2 * ((max(r, max(map(sum, constant), default=0)) + 1) // 2)
        rows = {k: i for i, k in enumerate(indices(d, degree))}
        local = np.array(list(cols))
        transform = CoeffMap(rows, cols.values())
        self._positivity(
            t, kind, d, degree, rows, local, transform, constant, generators, maxima
        )

    def _positivity(
        self, t, kind, d, degree, rows, local, transform, constant, generators, maxima
    ):
        unit = {(0,) * d: 1}
        rhs = np.zeros(len(rows))
        for k, v in constant.items():
            rhs[rows[k]] = float(v)
        lhs = transform.matrix @ self.w[local] + rhs
        grams = []
        for count in range(d + 1 if self.cone == "schmudgen" else 2):
            for subset in combinations(range(d), count):
                basis = indices(d, degree // 2 - count)
                if not basis:
                    continue
                g = unit
                maximum = F(1)
                for j in subset:
                    g = mul(g, generators[j])
                    maximum *= maxima[j]
                q = len(basis)
                Q = cp.Variable((q, q), symmetric=True)
                I, J = np.triu_indices(q)
                mapping = CoeffMap(
                    rows,
                    [
                        scale(
                            mul(g, mul({basis[i]: 1}, {basis[j]: 1})),
                            1 if i == j else 2,
                        )
                        for i, j in zip(I, J)
                    ],
                )
                lhs = lhs - mapping.matrix @ Q[I, J]
                self.constraints.append(Q >> 0)
                grams.append(Gram(subset, maximum, basis, mapping, Q))
        self.constraints.append(lhs == 0)
        self.blocks.append(Block(t, kind, local, transform, constant, rows, grams))

    def schur_bandwidth(self):
        """Date distance of two local row blocks sharing any strategy column."""
        users = {}
        for block in self.blocks:
            for j in block.local:
                users.setdefault(int(j), set()).add(block.t)
        return max(max(dates) - min(dates) for dates in users.values())

    def canonical_moments(self, values):
        if self.basis == "chebyshev":
            return values
        from .bases import basis_transform

        # Columns of the map are the degree-r Bernstein control points of
        # T_j(2u-1). This coordinate change preserves the full polynomial space.
        return np.vectorize(F, otypes=[object])(values) @ basis_transform(
            self.r, "chebyshev"
        )

    def solve(self, moments, n=None, delta=0.05, timeout=None, trace=False):
        observed = np.asarray(self.canonical_moments(moments), float)
        if (
            observed.shape != (self.T, self.r + 1)
            or not np.isfinite(observed).all()
            or np.any(abs(observed[:, 0] - 1) > 1e-12)
        ):
            raise ValueError("expected normalized finite moment rows")
        if self.mode == "exact" and np.ptp(observed[:, 1]) > 1e-12:
            raise ValueError("exact convex-order marginals must share a mean")
        if self.mode not in ("exact", "empirical_unreg") and (
            n is None or n < 1 or not 0 < delta < 1
        ):
            raise ValueError("positive sample size and confidence level required")
        self.m.value = observed
        if self.mode in ("cheb_l1_robust", "sample_split"):
            self.radius.value = np.sqrt(2 * np.log(2 * self.T * self.r / delta) / n)
        elif self.mode == "lipschitz_w1":
            self.radius.value = 2 * np.sqrt(np.log(2 * self.T / delta) / (2 * n))
        else:
            self.radius.value = 0
        note = None
        tic = perf_counter()
        primal = dual = None
        history = []
        if "MOSEK" in cp.installed_solvers():
            try:
                import mosek

                data, chain, inv = self.problem.get_problem_data("MOSEK")
                out = chain.solve_via_data(
                    self.problem,
                    data,
                    solver_opts={"mosek_params": {"MSK_IPAR_NUM_THREADS": 1}},
                )
                task = out["task"]
                primal = task.getdouinf(mosek.dinfitem.intpnt_primal_feas)
                dual = task.getdouinf(mosek.dinfitem.intpnt_dual_feas)
                if "dualized" in inv[-1]:
                    primal, dual = dual, primal
                self.problem.unpack_results(out, chain, inv)
            except (cp.error.SolverError, mosek.Error) as exc:
                note = f"MOSEK failed: {exc}. Falling back to CLARABEL."
        else:
            note = "MOSEK unavailable. Using CLARABEL."
        info = None
        if note:
            warnings.warn(note, RuntimeWarning, stacklevel=2)
            opts = dict(
                tol_gap_abs=2e-10,
                tol_gap_rel=2e-10,
                tol_feas=1e-8 if self.r >= 6 else 2e-10,
                max_threads=1,
                max_iter=250,
            )
            if self.r >= 6 and self.mode != "exact":
                opts.update(tol_gap_abs=1e-8, tol_gap_rel=1e-8)
            if timeout:
                opts["time_limit"] = timeout
            if trace:
                import clarabel
                from scipy.sparse import csc_matrix
                from cvxpy.reductions.solvers.conic_solvers.clarabel_conif import (
                    CLARABEL,
                    dims_to_solver_cones,
                )

                data, chain, inv = self.problem.get_problem_data("CLARABEL")
                c = data["c"]
                solver = clarabel.DefaultSolver(
                    csc_matrix((len(c), len(c))),
                    c,
                    data["A"],
                    data["b"],
                    dims_to_solver_cones(data["dims"]),
                    CLARABEL.parse_solver_opts(False, opts),
                )

                def log_iteration(info):
                    history.append(
                        (
                            info.iterations,
                            info.solve_time,
                            info.res_primal,
                            info.res_dual,
                        )
                    )
                    return False

                solver.set_termination_callback(log_iteration)
                self.problem.unpack_results(solver.solve(), chain, inv)
                info = solver.get_info()
            else:
                try:
                    self.problem.solve(solver="CLARABEL", **opts)
                except cp.error.SolverError as exc:
                    note += f" Initial CLARABEL solve failed ({exc}); retrying with alternate equilibration."
                    warnings.warn(note, RuntimeWarning, stacklevel=2)
                    self.problem.solve(
                        solver="CLARABEL",
                        warm_start=False,
                        **(
                            opts
                            | dict(
                                equilibrate_enable=False,
                                tol_feas=1e-8,
                                tol_gap_rel=1e-8,
                                tol_gap_abs=1e-8,
                            )
                        ),
                    )
                info = self.problem._solver_cache["CLARABEL"].get_info()
            primal, dual = info.res_primal, info.res_dual
        elapsed = perf_counter() - tic
        stats = self.problem.solver_stats
        params = sum(
            len(g.basis) * (len(g.basis) + 1) // 2 for b in self.blocks for g in b.grams
        )
        meta = dict(
            solver=stats.solver_name,
            status=self.problem.status,
            warning=note,
            wall_seconds=elapsed,
            solver_seconds=stats.solve_time,
            iterations=stats.num_iters,
            primal_residual=primal,
            dual_residual=dual,
            variables=self.w.size
            + params
            + (
                self.T * self.r
                if (self.tie_break or self.mode in ("cheb_l1_robust", "sample_split"))
                else 0
            ),
            certificate_floats=self.w.size + params,
            gram_floats=params,
            max_psd=max(len(g.basis) for b in self.blocks for g in b.grams),
        )
        if history:
            meta["iteration_log"] = json.dumps(history)
            meta["iteration_seconds"] = (history[-1][1] - history[0][1]) / max(
                1, history[-1][0] - history[0][0]
            )
        if self.w.value is None:
            return None, meta
        strategy = dict(
            w=self.w.value.copy(),
            Q=[[g.var.value.copy() for g in b.grams] for b in self.blocks],
        )
        if self.static_only and not self.univariate:
            for t in range(1, self.T):
                strategy["w"][self.fields["h", t][0]] = 0
        return strategy, meta
