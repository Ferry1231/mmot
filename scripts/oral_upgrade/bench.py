from campaign import F, np
from r3_laws import mixture, moments
from mmot_sos.marginals import Law, cheb_power
from mmot_sos.revision_math import atomic_family
from mmot_sos.oral_payoffs import OralSOS, OralBernstein
from functools import lru_cache


from mmot_sos.oral_payoffs import payoff as payoff


def model(t, r, kind, method, mode="exact", weight=0):
    args = dict(
        T=t,
        r=r,
        terminal=kind,
        payoff="butterfly" if kind == "butterfly" else "straddle",
        mode=mode,
    )
    if method.startswith("lp"):
        return OralBernstein(**args, elevation=int(method[2:] or 0))
    return OralSOS(
        **args,
        cone="putinar" if method == "putinar" else "schmudgen",
        tie_break=weight,
        static_only=method == "static",
    )


def atomic(xs, ps):
    return Law(np.asarray(xs, float), np.asarray(ps, float), tuple(xs), tuple(ps))


@lru_cache(None)
def laws(f, t):
    if f == "asym_skew":
        l = [atomic([-F(1, 8), F(1, 4)], [F(2, 3), F(1, 3)])]
        if t == 3:
            l.append(atomic([-F(3, 16), F(5, 16)], [F(5, 8), F(3, 8)]))
        u, v = F(1, 2), F(3, 8)
        p = F(1, 2) if t == 2 else F(3, 4)
        return l + [atomic([-u, 0, v], [p * v / (u + v), 1 - p, p * u / (u + v)])]
    if f == "asym":
        # Centered asymmetric two-point intermediate laws; terminal law has three atoms.
        out = []
        for j in range(t):
            a = F([8, 20, 46][j if t == 3 else (0 if j == 0 else 2)], 64)
            if j < t - 1:
                out.append(atomic([-a, 2 * a], [F(2, 3), F(1, 3)]))
            else:
                out.append(atomic([-a, 0, a], [F(7, 16), F(1, 8), F(7, 16)]))
        return out
    if f == "H1-cont":
        f = "H1"
    if f == "H2a" and t not in (3, 4):
        return atomic_family(
            [F(round(12 + 24 * i / (t - 1)), 64) for i in range(t)], F(63, 64)
        )
    return [atomic(*zip(*l)) for l in mixture(f, t)[0]]


def population(f, t, r):
    if f == "H1-cont" and t not in (3, 4):
        from math import comb
        from mmot_sos.marginals import beta_power

        b = F(1, 25)
        out = []
        for l in laws("H1", t):
            p = [
                sum(
                    w
                    * sum(
                        comb(j, k) * (x - b) ** (j - k) * (2 * b) ** k * beta_power(k)
                        for k in range(j + 1)
                    )
                    for x, w in zip(l.exact_x, l.exact_p)
                )
                for j in range(r + 1)
            ]
            out.append([sum(a * v for a, v in zip(poly, p)) for poly in cheb_power(r)])
        return np.array(out, dtype=object)
    if f in ("H1", "H1-cont", "H2a") and (f != "H2a" or t in (3, 4)):
        return moments(f, t, r)
    return np.array(
        [
            [
                sum(
                    w * sum(a * x**i for i, a in enumerate(poly))
                    for x, w in zip(l.exact_x, l.exact_p)
                )
                for poly in cheb_power(r)
            ]
            for l in laws(f, t)
        ],
        dtype=object,
    )
