"""Rigorous enclosures of Jackson coefficients, full-box inverse positivity and uniform error."""

from campaign import F, np, pd, OUT, parallel, save
from mmot_sos.revision_models import axis_net
from run_o1_jackson_neumann_gate import lam
from o1_alignment import ridge
from chain_neural import sqrt_up
from functools import lru_cache
import sympy as sp
from mpmath import iv

iv.dps = 45


def endpoints(x):
    def rational(t):
        s, m, e, b = t
        return (-1 if s else 1) * F(m) * F(2) ** e

    return [rational(t) for t in x._mpi_]


@lru_cache(None)
def fourier(name):
    count = 20
    if name == "quartic":
        return [(F({0: 3, 2: 4, 4: 1}.get(j, 0), 8),) * 2 for j in range(count)]
    if name == "smooth_transfer":
        # cos and sqrt are analytic on |Im(theta)|<=1/10: |Im cos|<sinh(.1)<.2.
        # |f|<=2 there. Trapezoidal alias bound for j<=19, N=1024 is below 2^-135.
        N = 1024
        vals = [
            iv.sqrt((iv.cos(2 * iv.pi * i / N) - iv.mpf(3) / 20) ** 2 + iv.mpf(1) / 25)
            for i in range(N)
        ]
        tab = [iv.cos(2 * iv.pi * i / N) for i in range(N)]
        return [
            endpoints(
                sum(v * tab[i * j % N] for i, v in enumerate(vals))
                * (1 if j == 0 else 2)
                / N
                + iv.mpf([-1, 1]) * iv.mpf(2) ** -135
            )
            for j in range(count)
        ]
    a = iv.mpf(0) if name == "difference" else iv.mpf(3) / 20
    theta = iv.atan2(iv.sqrt(1 - a * a), a)

    def S(j):
        return iv.sin(j * theta) / j if j else theta

    return [
        endpoints(
            2 * (1 if j == 0 else 2) / iv.pi * ((S(j + 1) + S(j - 1)) / 2 - a * S(j))
            + (a if j == 0 else -1 if j == 1 else 0)
        )
        for j in range(count)
    ]


def uniform_error(p, name):
    z = sp.Symbol("z")
    pol = sp.Poly(sum(sp.Rational(v) * sp.chebyshevt(i, z) for i, v in enumerate(p)), z)
    dp = pol.diff()
    points = [(F(-1), F(-1)), (F(1), F(1))]
    a = F(3, 20)
    if name == "smooth_transfer":
        eq = dp**2 * sp.Poly(
            (z - sp.Rational(3, 20)) ** 2 + sp.Rational(1, 25), z
        ) - sp.Poly((z - sp.Rational(3, 20)) ** 2, z)
    elif name == "quartic":
        eq = dp - sp.Poly(4 * z**3, z)
    else:
        if name == "difference":
            a = F(0)
        points.append((a, a))
        eq = dp**2 - sp.Poly(1, z)
    if not eq.is_zero:
        for (l, h), _ in eq.intervals(eps=sp.Rational(1, 10**15), inf=-1, sup=1):
            points.append((F(l), F(h)))
    lip = sum(i * i * abs(v) for i, v in enumerate(p)) + (4 if name == "quartic" else 1)
    lo = hi = F(0)
    for l, h in points:
        x = (l + h) / 2
        v = F(pol.eval(sp.Rational(x)))
        f = (
            sqrt_up((x - a) ** 2 + F(1, 25))
            if name == "smooth_transfer"
            else x**4
            if name == "quartic"
            else abs(x - a)
        )
        err = abs(v - f)
        rad = lip * (h - l) / 2 + (F(1, 2**72) if name == "smooth_transfer" else 0)
        lo = max(lo, err - rad)
        hi = max(hi, err + rad)
    return lo, hi


def prove_positive(q, k, tolerance):
    coeff = np.zeros((k + 1, k + 1), object)
    for key, v in q.items():
        coeff[key] = v
    mat = axis_net(k, F(-1), F(1))[1]
    den = axis_net(k, F(-1), F(1))[2]
    base = mat @ coeff @ mat.T / F(den * den)

    # Recursively subdivide rational Bernstein nets by exact midpoint averaging.
    def check(a, depth):
        low = min(a.flat)
        if low >= tolerance or depth >= 16:
            return low, 1
        left = []
        right = []
        tmp = a if depth % 2 == 0 else a.T
        while len(tmp):
            left.append(tmp[0])
            right.append(tmp[-1])
            tmp = (tmp[1:] + tmp[:-1]) / F(2)
        l, r = np.stack(left), np.stack(right[::-1])
        v, n = check(l if depth % 2 == 0 else l.T, depth + 1)
        w, m = check(r if depth % 2 == 0 else r.T, depth + 1)
        return min(v, w), n + m

    return check(base, 0)


def verify(job):
    m, k, name, anum = job
    a = F(anum, 10)
    factor = 2 * a if name == "difference" else F(1)
    p = []
    err = F(0)
    for j, (l, h) in enumerate(fourier(name)[: k + 1]):
        v = lam(k // 2 + 1, j)
        l *= v
        h *= v
        c = F(round((l + h) / 2 * 2**66), 2**66)
        p.append(c)
        err += max(abs(c - l), abs(h - c))
    el, eu = uniform_error(p, name)
    arg = (
        {(1, 0): F(-1, 2), (0, 1): F(1, 2)}
        if name == "difference"
        else {(1, 0): a, (0, 1): 1 - a}
    )
    q = {
        key: c * factor / (lam(m, key[0]) * lam(m, key[1]))
        for key, c in ridge(arg, p).items()
    }
    # Every coefficient of an error polynomial is <=4*its sup norm in 2D.
    inv_error = (
        4 * factor * err * (k + 1) ** 2 / min(lam(m, j) for j in range(k + 1)) ** 2
    )
    low, n = prove_positive(q, k, inv_error)
    assert low >= inv_error
    return dict(
        m=m,
        k=k,
        function=name,
        a=float(a),
        inverse_certified_min_lower=float(low - inv_error),
        bernstein_leaves=n,
        inverse_negative_part_exact=0,
        approx_error_lower=float(max(F(0), factor * (el - err))),
        approx_error_upper=upper_bound(factor * (eu + err)),
        slack_upper_exact_rational=str(factor * (eu + err)),
        approximation_coeff_enclosure=float(err),
    )


def upper_bound(v):
    from mmot_sos.certifier import upper_float

    return upper_float(v)


if __name__ == "__main__":
    d = pd.read_csv(OUT / "o1_neumann_sos_rates.csv")
    g = d[d.section == "transfer"]
    jobs = list(
        {
            (int(r.m), int(r.k), r.function, int(round(r.a * 10)))
            for _, r in g.iterrows()
        }
    )
    cert = pd.DataFrame(list(parallel(verify, jobs, 12)))
    save(cert, "o1_transfer_certificates.csv")
    d = d.drop(
        columns=[x for x in cert if x in d and x not in ["m", "k", "function", "a"]]
    )
    save(
        d.merge(
            cert, on=["m", "k", "function", "a"], how="left", validate="many_to_one"
        ),
        "o1_neumann_sos_rates.csv",
    )
