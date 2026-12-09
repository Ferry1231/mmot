"""A shortest-path LP for piecewise-constant hedges within each support band."""

import json
from itertools import product
from time import perf_counter
from common import OUT, F, pd, save
from r3_laws import mixture, call
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix


def refine(t, bins=8, steps=4):
    atoms, b = mixture("H1-cont", t)
    z = {}
    stat = {}
    obj = []

    def var(cost=0):
        obj.append(cost)
        return len(obj) - 1

    for j, law in enumerate(atoms):
        for k, (x, mass) in enumerate(law):
            grid = [x - b + 2 * b * F(i, bins * steps) for i in range(bins * steps + 1)]
            calls = [call(x, a, b) for a in grid]
            v = [
                (c - d) / (y - a)
                for c, d, a, y in zip(calls, calls[1:], grid, grid[1:])
            ]
            ids = [var(mass * (a - d)) for a, d in zip([1] + v, v + [0])]
            for g in range(bins):
                ix = slice(g * steps, (g + 1) * steps + 1)
                z[j, k, g] = grid[ix]
                stat[j, k, g] = ids[ix]
    paths = list(product(*(range(len(l)) for l in atoms)))
    h = {
        (prefix, g): var()
        for j in range(1, t)
        for prefix in sorted({p[:j] for p in paths})
        for g in range(bins)
    }
    rr = []
    cc = []
    vv = []
    rhs = []

    def le(pairs, limit):
        for k, x in pairs:
            rr.append(len(rhs))
            cc.append(k)
            vv.append(float(x))
        rhs.append(float(limit))

    for path in paths:
        for s in (-1, 1):
            past = {}
            for j, k in enumerate(path):
                cur = {g: var() for g in range(bins)}
                for g, num in cur.items():
                    for l in past if j else [0]:
                        for x, idx in zip(z[j, k, g], stat[j, k, g]):
                            a = [(num, 1), (idx, -1)]
                            if j:
                                a.extend([(past[l], -1), (h[path[:j], l], -x)])
                            if j + 1 < t:
                                a.append((h[path[: j + 1], g], x))
                            le(a, -s * x / t)
                    if j + 1 == t:
                        le([(num, -1)], 0)
                past = cur
    mat = coo_matrix((vv, (rr, cc)), shape=(len(rhs), len(obj))).tocsr()
    lp = linprog(
        np.array(obj, float),
        A_ub=mat,
        b_ub=rhs,
        bounds=(None, None),
        method="highs",
        options={"threads": 1},
    )
    assert lp.success, lp.message
    w = list(map(F, lp.x))
    debt = F(0)
    for path in paths:
        for s in (-1, 1):
            past = {}
            for j, k in enumerate(path):
                cur = {}
                for g in range(bins):
                    minima = []
                    for l in past if j else [0]:
                        slope = (
                            (w[h[path[:j], l]] if j else 0)
                            - (w[h[path[: j + 1], g]] if j + 1 < t else 0)
                            - F(s, t)
                        )
                        minima.append(
                            (past[l] if j else 0)
                            + min(
                                w[i] + x * slope
                                for i, x in zip(stat[j, k, g], z[j, k, g])
                            )
                        )
                    cur[g] = min(minima)
                past = cur
            debt = max(debt, -min(past.values()))
    price = sum(x * y for x, y in zip(w, obj)) + debt
    return dict(
        ref_upper=str(price),
        upper_repair_exact=str(debt),
        hedge_bins=bins,
        knots_per_band=bins * steps + 1,
        verified_paths=len(paths),
        lp_constraints=len(rhs),
    )


if __name__ == "__main__":
    start = perf_counter()
    refpath = OUT / "e1_h1_cont_references.json"
    refs = json.loads(refpath.read_text())
    for row in refs:
        ans = refine(row["T"])
        if "coarse_spline_upper" not in row:
            row["coarse_spline_upper"] = row["ref_upper"]
        assert F(ans["ref_upper"]) >= F(row["ref_lower"])
        if F(ans["ref_upper"]) < F(row["ref_upper"]):
            row.update(ans)
        upper = F(row["ref_upper"])
        row.update(
            relative_width=float(upper / F(row["ref_lower"]) - 1),
            static_gap=float(F(row["static_feasible_lower"]) / upper - 1),
            jensen_gap=float(F(row["jensen"]) / upper - 1),
        )
        print(row, perf_counter() - start, flush=True)
    tmp = refpath.with_suffix(".tmp")
    tmp.write_text(json.dumps(refs, indent=2))
    tmp.replace(refpath)
    old = pd.read_csv(OUT / "e1_h1_cont_check.csv", dtype={"certified_decimal": str})
    old = old.drop(columns=[k for k in refs[0] if k != "T" and k in old])
    save(
        old.merge(pd.DataFrame(refs), on="T", validate="many_to_one"),
        "e1_h1_cont_check.csv",
    )
