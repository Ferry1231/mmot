"""Continuous support reference. Rationally replay a separable pathwise spline dual."""

from itertools import product
import json
from common import OUT, F, fit, pool, save
from instances import get_laws
from r3_laws import case, mixture, call, absolute, moments, jensen
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from mmot_sos.marginals import rational_path_bracket
from mmot_sos.sdp_builder import ChainSDP
from mmot_sos.revision_models import ChainBernsteinLP, MomentStaticSOS


def reference(t, subdivisions=24):
    atoms, b = mixture("H1-cont", t)

    def cost(avg):
        return absolute(avg, b)

    lower, _ = rational_path_bracket(get_laws(case("H1", t)), 0, cost)
    knots = {}
    ids = {}
    obj = []
    h = {}

    def new(cost=0):
        obj.append(cost)
        return len(obj) - 1

    for j, law in enumerate(atoms):
        for k, (center, mass) in enumerate(law):
            z = [
                center - b + 2 * b * F(i, subdivisions) for i in range(subdivisions + 1)
            ]
            knots[j, k] = z
            calls = [call(center, x, b) for x in z]
            slope_integrals = [
                (c - d) / (y - x) for c, d, x, y in zip(calls, calls[1:], z, z[1:])
            ]
            weights = [
                p - q for p, q in zip([1] + slope_integrals, slope_integrals + [0])
            ]
            assert (
                min(weights) >= 0
                and sum(weights) == 1
                and sum(a * w for a, w in zip(z, weights)) == center
            )
            ids[j, k] = [new(mass * w) for w in weights]
    paths = list(product(*(range(len(l)) for l in atoms)))
    for path in paths:
        for j in range(1, t):
            if path[:j] not in h:
                h[path[:j]] = new()
    rows = []
    cols = []
    vals = []
    rhs = []

    def constraint(pairs, limit):
        for col, v in pairs:
            rows.append(len(rhs))
            cols.append(col)
            vals.append(float(v))
        rhs.append(float(limit))

    for path in paths:
        for sign in [-1, 1]:
            minima = []
            for j, k in enumerate(path):
                m = new()
                minima.append(m)
                for ident, x in zip(ids[j, k], knots[j, k]):
                    a = [(m, 1), (ident, -1)]
                    if j:
                        a.append((h[path[:j]], -x))
                    if j < t - 1:
                        a.append((h[path[: j + 1]], x))
                    constraint(a, -sign * x / t)
            constraint([(m, -1) for m in minima], 0)
    A = coo_matrix((vals, (rows, cols)), shape=(len(rhs), len(obj))).tocsr()
    lp = linprog(
        np.asarray(obj, float), A_ub=A, b_ub=rhs, bounds=(None, None), method="highs"
    )
    assert lp.success, lp.message
    w = list(map(F, lp.x))
    debt = F(0)
    for path in paths:
        for sign in [-1, 1]:
            slack = F(0)
            for j, k in enumerate(path):
                slope = (
                    (w[h[path[:j]]] if j else 0)
                    - (w[h[path[: j + 1]]] if j < t - 1 else 0)
                    - F(sign, t)
                )
                slack += min(w[i] + slope * x for i, x in zip(ids[j, k], knots[j, k]))
            debt = max(debt, -slack)
    upper = sum(v * x for v, x in zip(obj, w)) + debt
    uj = jensen("H1-cont", t)
    static_lower = F(0)
    # Common-quantile coupling is comonotone, realizes the static supremum for convex sum.
    cuts = sorted(
        {F(0), F(1)}
        | {sum(p for _, p in l[: i + 1]) for l in atoms for i in range(len(l))}
    )
    for lo, hi in zip(cuts, cuts[1:]):
        centers = [
            next(x for i, (x, _) in enumerate(l) if sum(m for _, m in l[: i + 1]) >= hi)
            for l in atoms
        ]
        static_lower += (hi - lo) * absolute(sum(centers) / t, b)
    assert lower <= upper <= uj
    return dict(
        T=t,
        ref_lower=str(lower),
        ref_upper=str(upper),
        jensen=str(uj),
        static_feasible_lower=str(static_lower),
        static_gap=float((static_lower - upper) / upper),
        jensen_gap=float(uj / upper - 1),
        relative_width=float(upper / lower - 1),
        knots_per_band=subdivisions + 1,
        upper_repair_exact=str(debt),
        support_radius=str(max(x for x, _ in atoms[-1]) + b),
        interpolation_error=0,
        global_smoothness="C3; fourth derivative jumps at each band endpoint",
    )


def evaluate(job):
    t, r, method = job
    cls = {
        "chain_sos": ChainSDP,
        "static_only": ChainSDP,
        "moment_static": MomentStaticSOS,
        "chain_bernstein": ChainBernsteinLP,
    }[method]
    model = (
        cls(t, r, static_only=method == "static_only")
        if cls != ChainBernsteinLP
        else cls(t, r, convention="same")
    )
    rec, _, _ = fit(model, moments("H1-cont", t, r), 1)
    return dict(T=t, r=r, method=method, **rec)


if __name__ == "__main__":
    refs = [reference(t) for t in (3, 4)]
    (OUT / "e1_h1_cont_references.json").write_text(json.dumps(refs, indent=2))
    print(refs, flush=True)
    rows = []
    for row in pool(
        evaluate,
        list(
            product(
                [3, 4],
                [10, 8, 6, 4],
                ["chain_sos", "static_only", "moment_static", "chain_bernstein"],
            )
        ),
        16,
    ):
        rows.append(refs[row["T"] - 3] | row)
        save(rows, "e1_h1_cont_check.csv")
