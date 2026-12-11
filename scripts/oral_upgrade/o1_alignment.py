"""Full-box Family B certificate with explicit previous-sum continuation."""

from campaign import F, np, pd, ROOT
from mmot_sos.marginals import moment_pair
from mmot_sos.polynomial import add, mul, scale, sequence
from math import isqrt, sqrt
from itertools import product
from functools import lru_cache


def pi_bounds():
    def arctan(q, n=30):
        terms = [F((-1) ** i, (2 * i + 1) * q ** (2 * i + 1)) for i in range(n + 1)]
        a = sum(terms[:-1])
        b = a + terms[-1]
        return min(a, b), max(a, b)

    a, b = arctan(5)
    c, d = arctan(239)
    return 16 * a - 4 * d, 16 * b - 4 * c


def net_lower(poly, k):
    """Certified lower via exact Bernstein subdivision in the two active coordinates."""
    from mmot_sos.revision_models import axis_net
    from math import lcm

    vals = np.zeros((k + 1, k + 1), dtype=object)
    den = lcm(*(c.denominator for c in poly.values()))
    for idx, c in poly.items():
        assert len(idx) == 2 or idx[-1] == 0
        vals[idx[:2]] = int(c * den)
    _, A, scale = axis_net(k, F(-1), F(1))
    nets = [A @ vals @ A.T]
    for step in range(6):
        child = []
        for net in nets:
            tmp = net if step % 2 == 0 else net.T
            left = []
            right = []
            for i in range(k + 1):
                left.append(tmp[0] * 2 ** (k - i))
                right.append(tmp[-1] * 2 ** (k - i))
                tmp = tmp[:-1] + tmp[1:]
            for v in (np.stack(left), np.stack(right[::-1])):
                child.append(v if step % 2 == 0 else v.T)
        nets = child
    return F(min(min(a.flat) for a in nets), den * scale**2 * 2 ** (6 * k))


def abs_approx(k):
    from run_o1_jackson_neumann_gate import lam

    lo, hi = pi_bounds()
    p = []
    error = 2 / (lo * (2 * (k // 2) + 1))
    for j in range(k + 1):
        c = (
            F(2)
            if j == 0
            else F(4 * (-1) ** (j // 2 + 1), j * j - 1)
            if j % 2 == 0
            else F(0)
        )
        # rational nonexpansive approximation to the exact Jackson coefficient
        v = c / hi * lam(k // 2 + 1, j)
        p.append(v)
        error += abs(c) * (1 / lo - lam(k // 2 + 1, j) / hi)
    return p, error


def ridge(a, coeff):
    seq = sequence(a, len(coeff) - 1)
    p = {}
    for c, q in zip(coeff, seq):
        p = add(p, scale(q, c))
    return p


@lru_cache(None)
def ledger(t, k):
    from run_o1_jackson_neumann_gate import lam

    p, err = abs_approx(k)
    m = 4 * k
    blocks = []
    for j in range(1, t + 1):
        d = 3 if 1 < j < t else 2
        x = {(1,) + (0,) * (d - 1): F(1)}
        s = x if j == 1 else {(0, 1) + (0,) * (d - 2): F(1)}
        base = scale(ridge(x, p), F(1, t))
        ae = err / t
        if j >= 2:
            base = add(
                base,
                scale(
                    ridge(scale(add(scale(s, j), x, -1), F(1, j + 1)), p), F(j + 1, t)
                ),
            )
            ae += (j + 1) * err / t
        if j < t:
            # Exact cancellation of the subsequent y in (j+1)*s_next-y.
            base = add(base, scale(ridge(scale(s, F(j, j + 2)), p), F(-j - 2, t)))
            branches = [(base, ae + (j + 2) * err / t)]
        else:
            # Map each terminal half interval to the full kernel box before inversion.
            branches = []
            for sign in (-1, 1):
                z = (0,) * d
                half = add(scale(s, F(1, 2)), {z: F(sign, 2)})
                seq = sequence(half, k)
                mapped = {}
                for (u, v), c in base.items():
                    mapped = add(mapped, mul({(u, 0): c}, seq[v]))
                branches.append((add(mapped, half, -sign), ae))
        vals = []
        for q, approx in branches:
            defect = F(0)
            inverse = {}
            for idx, c in q.items():
                mult = F(1)
                for i in idx:
                    mult *= lam(m, i)
                inverse[idx] = c / mult
                defect += abs(c) * (1 / mult - 1)
            net_debt = max(F(0), -net_lower(inverse, k))
            vals.append((min(approx + defect, net_debt), approx, defect))
        blocks.append(max(vals))
    return p, m, blocks


def gap_comparison(t, sigma, gap):
    # A lower enclosure on the right proves the upper-gap inequality exactly.
    scale = 2**64
    lower = 2 * F(sigma) * sum(F(isqrt(j * scale**2), scale) for j in range(t)) / t
    return dict(
        gap_upper_exact=str(gap), rhs_lower_exact=str(lower), near_optimal=gap <= lower
    )


def alignment():
    refs = pd.read_csv(ROOT / "results/exp1/references.csv", dtype=str)
    rows = []
    for t, r in product([2, 3, 4], [2, 4, 6, 8, 10, 12]):
        pos, neg, _, sigma = moment_pair(r, t)
        p, m, blocks = ledger(t, r)
        for f, law in [("B+", pos), ("B-", neg)]:
            v = refs[
                (refs.family == f)
                & (refs["T"] == str(t))
                & (refs.r == str(r))
                & (refs.K.astype(float) == 0)
            ].iloc[0]
            jensen = (
                sum(sum(abs(x) * w for x, w in zip(l.exact_x, l.exact_p)) for l in law)
                / t
            )
            price = F(0)
            for l in law:
                for x, w in zip(l.exact_x, l.exact_p):
                    a, b = F(1), x
                    for c in p:
                        price += w * c * a / t
                        a, b = b, 2 * x * b - a
            bound = 2 * sigma * sum(sqrt(j) for j in range(t)) / t
            gap = jensen - F(v.exact_lower)
            repair = sum(b[0] for b in blocks)
            # R1 is identically zero; all other minima are attained at the origin.
            rows.append(
                dict(
                    T=t,
                    r=r,
                    family=f,
                    static_jensen=str(jensen),
                    reference_lower=v.exact_lower,
                    gap_upper=float(gap),
                    two_sigma_tau=bound,
                    **gap_comparison(t, sigma, gap),
                    alpha_lip=1 / t,
                    sum_alpha_lip=1,
                    h_lip=0,
                    U_lip_squared_max=str(F(t * t + 1, t * t)),
                    uniform_U_bound_squared="5/4",
                    initial_min=0,
                    interior_min=0 if t > 2 else None,
                    terminal_each_min=0,
                    continuation="abs(t*s-x)/T",
                    k=r,
                    m=m,
                    d_cert=2 * (2 if t == 2 else 3) * (m - 1),
                    jackson_price=float(price),
                    approximation_debt=float(sum(b[1] for b in blocks)),
                    inverse_kernel_debt=float(sum(b[2] for b in blocks)),
                    cash_repair=float(repair),
                    certified_price_exact=str(price + repair),
                    certified_excess_over_truth=float(
                        price + repair - F(v.exact_lower)
                    ),
                    certified_minus_closed_form=float(price + repair - jensen),
                    ledger_exact=",".join(str(b[0]) for b in blocks),
                )
            )
    return rows
