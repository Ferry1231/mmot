"""Exact coefficient formulae and outward high-precision intervals for static l1."""

from campaign import OUT, F, pd, save
from o1_exact_slack import endpoints
from run_o1_jackson_neumann_gate import lam
from mpmath import iv


def coefficients(name):
    if name == "sqrt":
        # Complex strip |Im theta|<=.05 and aliasing give uniform error <2^-275.
        N = 4096
        cos = [iv.cos(2 * iv.pi * i / N) for i in range(N)]
        vals = [iv.sqrt(c * c + iv.mpf(1) / 100) for c in cos[: N // 4 + 1]]
        out = []
        for j in range(129):
            if j % 2:
                out.append(iv.mpf(0))
                continue
            s = (vals[0] + vals[-1] * cos[(j * N // 4) % N]) / 2 + sum(
                vals[i] * cos[(j * i) % N] for i in range(1, N // 4)
            )
            out.append(
                4 * (1 if j == 0 else 2) * s / N + iv.mpf([-1, 1]) * iv.mpf(2) ** -275
            )
        return out

    def hinge(a, j):
        a = iv.mpf(a.numerator) / a.denominator
        y = iv.atan2(iv.sqrt(1 - a * a), a)
        S = lambda k: iv.sin(k * y) / k if k else y
        return (1 if j == 0 else 2) * ((S(j + 1) + S(j - 1)) / 2 - a * S(j)) / iv.pi

    if name == "butterfly":
        return [
            hinge(-F(1, 4), j) - 2 * hinge(F(0), j) + hinge(F(1, 4), j)
            for j in range(129)
        ]
    a = F(name)
    return [
        2 * hinge(a, j)
        + (iv.mpf(a.numerator) / a.denominator if j == 0 else -1 if j == 1 else 0)
        for j in range(129)
    ]


if __name__ == "__main__":
    path = OUT / "o1_lipschitz_preservation.csv"
    d = pd.read_csv(path, dtype={"function": str})
    for f, g in d.groupby("function"):
        c = coefficients(f)
        for idx, r in g.iterrows():
            k = int(r.k)
            val = sum(
                abs(c[j])
                * lam(k // 2 + 1, j).numerator
                / lam(k // 2 + 1, j).denominator
                for j in range(1, k + 1)
            )
            lo, hi = endpoints(val)
            d.at[idx, "l1_exact_lower"] = str(lo)
            d.at[idx, "l1_exact_upper"] = str(hi)
            assert (
                float(lo) - 1e-11
                <= r.l1_ratio * (1 / (1.01**0.5) if f == "sqrt" else 1)
                <= float(hi) + 1e-11
            )
    save(d, path.name)
