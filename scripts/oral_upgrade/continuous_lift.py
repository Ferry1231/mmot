"""A feasible continuous martingale via exact conditional barycenters and endpoint rounding.

Condition on a bin of |U|. At every date draw true conditional Beta noise inside
the chosen signed bin. Round to its endpoints in conditional expectation and
transfer to the next signed-bin barycenter with a rational martingale kernel.
"""

from campaign import F, np, save, parallel
from itertools import product
from math import comb
from scipy.sparse import coo_matrix
import highspy
from bench import laws, payoff


def exact_lp(rows, rhs, cost):
    rr = []
    cc = []
    vv = []
    for i, row in enumerate(rows):
        for j, x in row.items():
            if x:
                rr.append(i)
                cc.append(j)
                vv.append(float(x))
    mat = coo_matrix((vv, (rr, cc)), shape=(len(rows), len(cost))).tocsc()
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("threads", 1)
    h.setOptionValue("presolve", "off")
    h.setOptionValue("solver", "simplex")
    h.setOptionValue("primal_feasibility_tolerance", 1e-10)
    h.setOptionValue("dual_feasibility_tolerance", 1e-10)
    b = np.array(rhs, float)
    h.addRows(len(rows), b, b, 0, [], [], [])
    h.addCols(
        len(cost),
        -np.array(cost, float),
        np.zeros(len(cost)),
        np.full(len(cost), highspy.kHighsInf),
        mat.nnz,
        mat.indptr,
        mat.indices,
        mat.data,
    )
    h.run()
    if h.getModelStatus() != highspy.HighsModelStatus.kOptimal:
        raise ValueError(h.modelStatusToString(h.getModelStatus()))
    basis = [int(j) for j in h.getBasicVariables()[1]]
    basic = set(basis)
    A = []
    b = list(map(F, rhs))
    for i, row in enumerate(rows):
        z = {j: F(x) for j, x in row.items() if j in basic and x}
        if -i - 1 in basic:
            z[-i - 1] = F(1)
        A.append(z)
    # Sparse exact elimination; smallest-support rows first to keep tree flow equations local.
    active = set(range(len(A)))
    back = []
    while active:
        i = min(active, key=lambda i: len(A[i]))
        assert A[i], "singular basis"
        j = next(iter(A[i]))
        p = A[i].pop(j)
        active.remove(i)
        for k in active:
            v = A[k].pop(j, None)
            if v:
                q = v / p
                b[k] -= q * b[i]
                for col, num in A[i].items():
                    d = A[k].get(col, 0) - q * num
                    if d:
                        A[k][col] = d
                    else:
                        A[k].pop(col, None)
        back.append((i, j, p))
    vals = {}
    for i, j, p in reversed(back):
        vals[j] = (b[i] - sum(x * vals[k] for k, x in A[i].items())) / p
    x = [vals.get(j, F(0)) for j in range(len(cost))]
    if min(x) < 0 or any(
        sum(x[j] * a for j, a in row.items()) != v for row, v in zip(rows, rhs)
    ):
        raise ArithmeticError(
            "floating basis does not reconstruct a nonnegative exact flow"
        )
    return x


def integral(l, h, j):
    b = F(1, 25)
    # Noise magnitude density is proportional to (b²-u²)^4.
    return sum(
        (-1) ** k
        * comb(4, k)
        * b ** (8 - 2 * k)
        * (h ** (2 * k + j + 1) - l ** (2 * k + j + 1))
        / (2 * k + j + 1)
        for k in range(5)
    )


def solve_bin(job):
    t, n, i, kind, *opts = job
    groups = opts[0] if opts else 1
    b = F(1, 25)
    bands = []
    for g in range(groups):
        idx = g * n + (i if g % 2 == 0 else n - 1 - i)
        lo = b * idx / (n * groups)
        hi = b * (idx + 1) / (n * groups)
        w = integral(lo, hi, 0)
        mean = integral(lo, hi, 1) / w
        second = integral(lo, hi, 2) / w
        bands.append(
            dict(
                lo=lo,
                hi=hi,
                w=w,
                mean=mean,
                prob=[(hi - mean) / (hi - lo), (mean - lo) / (hi - lo)],
                post=[
                    (hi * mean - second) / (hi - mean),
                    (second - lo * mean) / (mean - lo),
                ],
            )
        )
    weight = sum(v["w"] for v in bands)
    atom = laws("H1", t)
    labels = [
        [
            (d, sg, p * v["w"] / (2 * weight), v)
            for d, p in zip(l.exact_x, l.exact_p)
            for sg in [-1, 1]
            for v in bands
        ]
        for l in atom
    ]
    center = [[d + sg * v["mean"] for d, sg, _, v in lab] for lab in labels]
    rows = []
    rhs = []
    cost = []
    flow = {}
    arrive = {}
    for date in range(t - 1):
        for path in product(*(range(len(l)) for l in labels[: date + 1])):
            d, sg, mass, v = labels[date][path[-1]]
            prob = v["prob"]
            for side in (0, 1):
                q = {}
                drift = {}
                end = d + sg * [v["lo"], v["hi"]][side]
                for k, y in enumerate(center[date + 1]):
                    idx = len(cost)
                    q[idx] = 1
                    drift[idx] = y - end
                    flow[path, side, k] = idx
                    arrive.setdefault(path + (k,), []).append(idx)
                    s = (sum(center[j][e] for j, e in enumerate(path)) + y) / t
                    cost.append(payoff(kind, y, s, t) if date == t - 2 else 0)
                if date:
                    q.update({k: -prob[side] for k in arrive[path]})
                    mass = 0
                rows.extend([q, drift])
                rhs.extend([mass * prob[side], 0])
        for k, (_, _, p, _) in enumerate(labels[date + 1]):
            rows.append(
                {
                    j: 1
                    for path, idx in arrive.items()
                    if len(path) == date + 2 and path[-1] == k
                    for j in idx
                }
            )
            rhs.append(p)
    x = exact_lp(rows, rhs, cost)
    # Conditional expectation of the actual running sum given the label history.
    # New noise draws are independent of past given the selected destination.
    sums = {(j,): F(0) for j in range(len(labels[0]))}
    value = F(0)
    for date in range(t - 1):
        nxt = {}
        for path, past in sums.items():
            d, sg, _, v = labels[date][path[-1]]
            post = v["post"]
            for k, y in enumerate(center[date + 1]):
                weights = [x[flow[path, h, k]] for h in (0, 1)]
                mass = sum(weights)
                if not mass:
                    continue
                conditional = (
                    past + d + sg * sum(q * u for q, u in zip(weights, post)) / mass
                )
                nxt[path + (k,)] = conditional
                if date == t - 2:
                    value += mass * payoff(kind, y, (conditional + y) / t, t)
        sums = nxt
    return dict(
        T=t,
        bins=n,
        bin=i,
        payoff=kind,
        groups=groups,
        weight=str(weight / integral(0, b, 0)),
        lower=str(F((value * 10**20).__floor__(), 10**20)),
        positive_flows=sum(q > 0 for q in x),
        exact_flow=True,
    )


def lift(kind, n=8, groups=1):
    rows = list(
        parallel(solve_bin, list(product([3, 4], [n], range(n), [kind], [groups])), 12)
    )
    save(
        rows, f"continuous_lift_{kind}{('_g' + str(groups)) if groups > 1 else ''}.csv"
    )
    return {
        t: sum(F(r["weight"]) * F(r["lower"]) for r in rows if r["T"] == t)
        for t in [3, 4]
    }


if __name__ == "__main__":
    import sys

    print(
        {
            t: float(v)
            for t, v in lift(sys.argv[1], *(int(k) for k in sys.argv[2:])).items()
        },
        flush=True,
    )
