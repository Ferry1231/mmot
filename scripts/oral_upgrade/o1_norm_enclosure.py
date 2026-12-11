"""Outward enclosures for the exact folded-grid defect matrix absolute row sum."""

from campaign import OUT, F, pd, parallel, save
from run_o1_jackson_neumann_gate import lam
from o1_exact_slack import endpoints
from mpmath import iv
from itertools import combinations_with_replacement
from collections import Counter
from math import prod, factorial

iv.dps = 36


def enclosure(job):
    d, m, k, n = job
    N = 2 * (n - 1)
    D = []
    K = []
    for l in range(n):
        cs = [2 * iv.cos(2 * iv.pi * ((j * l) % N) / N) for j in range(1, k + 1)]
        D.append((1 + sum(cs)) / N)
        K.append(
            (
                1
                + sum(
                    c * iv.mpf(lam(m, j).numerator) / lam(m, j).denominator
                    for j, c in enumerate(cs, 1)
                )
            )
            / N
        )
    val = iv.mpf(0)
    for ids in combinations_with_replacement(range(n), d):
        weight = (
            factorial(d)
            // prod(factorial(i) for i in Counter(ids).values())
            * prod(1 if i in [0, n - 1] else 2 for i in ids)
        )
        val += weight * abs(prod(D[i] for i in ids) - prod(K[i] for i in ids))
    lo, hi = endpoints(val)
    q = [1 - lam(m, j) for j in range(k + 1)]
    convex = all(q[j + 1] - q[j] >= q[j] - q[j - 1] for j in range(1, k))
    return dict(
        d=d,
        m=m,
        k=k,
        lobatto_points=n,
        matrix_norm_lower=str(lo),
        matrix_norm_upper=str(hi),
        univariate_restricted_norm_exact=str(q[-1]) if convex else None,
        telescoping_upper=str(d * q[-1]) if convex else None,
        half_contraction_proved=convex and d * q[-1] <= F(1, 2),
        half_contraction_disproved=1 - lam(m, k) ** d > F(1, 2),
    )


if __name__ == "__main__":
    d = pd.read_csv(OUT / "o1_neumann_sos_rates.csv").query("section=='operator'")
    jobs = {
        tuple(int(v) for v in line)
        for line in d[["d", "m", "k", "lobatto_points"]].values
    }
    save(list(parallel(enclosure, jobs, 12)), "o1_operator_norm_enclosures.csv")
