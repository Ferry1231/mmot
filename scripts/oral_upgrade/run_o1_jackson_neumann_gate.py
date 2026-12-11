"""Jackson multipliers, Schmüdgen factors, bandlimited norm probes and Bellman tests."""

from campaign import F, np, pd, save, parallel
from itertools import product
from functools import lru_cache
from math import pi, sqrt, cos, sin, acos
from scipy.integrate import quad
from scipy.fft import dctn
from numpy.polynomial import chebyshev as C
import sympy as sp


@lru_cache(None)
def lam(m, j):
    return F(
        3
        * sum(
            (m - abs(i)) * (m - abs(j - i)) for i in range(1 - m, m) if abs(j - i) < m
        ),
        m * (2 * m * m + 1),
    )


def symbolic():
    x = sp.Symbol("x")
    rows = []
    for m in range(2, 7):
        scale = sp.Rational(3, m * (2 * m * m + 1))
        factors = []
        for u, v in [(1, 0), (F(3, 5), F(4, 5)), (F(-5, 13), F(12, 13)), (0, 1)]:
            u, v = map(sp.Rational, (u, v))
            a = m + 2 * sum(
                (m - j) * sp.chebyshevt(j, x) * sp.chebyshevt(j, u) for j in range(1, m)
            )
            b = 2 * sum(
                (m - j) * sp.chebyshevu(j - 1, x) * v * sp.chebyshevu(j - 1, u)
                for j in range(1, m)
            )
            lhs = 1 + 2 * sum(
                sp.Rational(lam(m, j)) * sp.chebyshevt(j, x) * sp.chebyshevt(j, u)
                for j in range(1, 2 * m - 1)
            )
            defect = sp.expand(lhs - scale * (a * a + (1 - x * x) * b * b))
            assert defect == 0

            def vector(expr):
                poly = sp.Poly(expr, x)
                return np.array([F(poly.nth(i)) for i in range(2 * m - 1)], object)

            factors.append(
                (
                    vector(lhs),
                    vector(scale * a * a),
                    vector(scale * (1 - x * x) * b * b),
                    str(u),
                )
            )
            for d in (1, 2, 3):
                # Tensor expansion selects either squared term independently per axis.
                bounds = [
                    sum(2 * (m - 1 - int(s)) + 2 * int(s) for s in subset)
                    for subset in product((0, 1), repeat=d)
                ]
                for j in range(2 * m - 1):
                    rows.append(
                        dict(
                            m=m,
                            j=j,
                            multiplier=str(lam(m, j)),
                            lambda0=lam(m, 0) == 1,
                            lambda1=lam(m, 1) == 1 - F(3, 2 * m * m + 1),
                            quadratic_bound=0
                            <= 1 - lam(m, j)
                            <= F(3 * j * j, 2 * m * m + 1),
                            cos_psi=str(u),
                            sin_psi=str(v),
                            d=d,
                            identity_discrepancy=str(defect),
                            tensor_terms=2**d,
                            certificate_degree=max(bounds),
                        )
                    )

        def tensor(vectors):
            arr = vectors[0]
            for y in vectors[1:]:
                arr = np.multiply.outer(arr, y)
            return arr

        for offset, factor in enumerate(factors):
            for d in (1, 2, 3):
                axes = [factors[(offset + i) % len(factors)] for i in range(d)]
                direct = tensor([v[0] for v in axes])
                cone = sum(
                    tensor([v[1 + i] for v, i in zip(axes, subset)])
                    for subset in product([0, 1], repeat=d)
                )
                discrepancy = max(abs(a) for a in (direct - cone).flat)
                assert discrepancy == 0
                for row in rows:
                    if row["m"] == m and row["d"] == d and row["cos_psi"] == factor[-1]:
                        row["tensor_coefficient_discrepancy"] = str(discrepancy)
                        row["tensor_cos_psi"] = ",".join(v[-1] for v in axes)
    return rows


def hinge(k, a):
    """Exact integral formula numerically evaluated for (x-a)+."""
    t = acos(a)

    def S(j):
        return sin(j * t) / j if j else t

    return (1 if k == 0 else 2) / pi * ((S(k + 1) + S(k - 1)) / 2 - a * S(k))


def value(name, x):
    if name == "butterfly":
        return np.maximum(0.25 - np.abs(x), 0)
    if name == "sqrt":
        return np.sqrt(x * x + 0.01)
    if name == "smooth_transfer":
        return np.sqrt((x - 0.15) ** 2 + 0.04)
    if name == "quartic":
        return x**4
    return np.abs(x - float(name))


@lru_cache(None)
def coeff(name, k):
    if name == "butterfly":
        return hinge(k, -0.25) - 2 * hinge(k, 0) + hinge(k, 0.25)
    if name == "quartic":
        return {0: 3 / 8, 2: 1 / 2, 4: 1 / 8}.get(k, 0)
    if name in ("sqrt", "smooth_transfer"):
        return (
            (1 if k == 0 else 2)
            / pi
            * quad(
                lambda t: float(value(name, cos(t))),
                0,
                pi,
                weight="cos",
                wvar=k,
                epsabs=3e-14,
            )[0]
        )
    a = float(name)
    return 2 * hinge(k, a) - (1 if k == 1 else 0) + (a if k == 0 else 0)


def poly(name, k):
    return np.array([float(lam(1 + k // 2, j)) * coeff(name, j) for j in range(k + 1)])


def preservation():
    rows = []
    for name, k in product(
        ["0", "0.15", "0.9", "butterfly", "sqrt"], [4, 8, 16, 32, 64, 128]
    ):
        x = np.unique(
            np.r_[np.cos(np.linspace(0, pi, 65537)), 0, 0.15, 0.9, -0.25, 0.25]
        )
        p = poly(name, k)
        der = C.chebval(x, C.chebder(p))
        lip = 1 / sqrt(1.01) if name == "sqrt" else 1
        rows.append(
            dict(
                function=name,
                k=k,
                m=1 + k // 2,
                error=np.max(abs(C.chebval(x, p) - value(name, x))),
                derivative_ratio=max(abs(der)) / lip,
                left_derivative=der[0],
                right_derivative=der[-1],
                l1_ratio=sum(abs(p[1:])) / lip,
                l1_exact_formula=f"sum(j=1..{k}) lambda({k // 2 + 1},j)*abs((2/pi)*integral_0^pi f_{name}(cos(t))*cos(j*t)dt)",
                l1_bound_ratio=sum(abs(p[1:])) / (max(abs(der)) * pi / sqrt(6)),
            )
        )
    return rows


def operator(d, m, k):
    # Circular convolution on a parity-symmetric grid. Folding cannot increase any
    # absolute row sum; at the origin, equal-sign reflected entries give equality.
    N = max(32, 4 * k + 2)
    freq = np.abs(np.fft.fftfreq(N) * N).round().astype(int)
    idx = np.minimum(freq, k)
    mask = (freq <= k).astype(float)
    weight = np.array([float(lam(m, j)) for j in idx])

    def tensor(v):
        a = v
        for _ in range(d - 1):
            a = np.multiply.outer(a, v)
        return a

    mult = tensor(mask) - tensor(mask * weight)
    kernel = np.fft.ifftn(mult).real
    rownorm = float(np.abs(kernel).sum())
    rng = np.random.default_rng(410 + d * 100 + m * 10 + k)
    probe = 1 - float(lam(m, k)) ** d
    band = tensor(mask)
    for i in range(6):
        z = np.sign(kernel) if i == 0 else rng.normal(size=kernel.shape)
        for axis in range(d):
            z = (z + np.take(z, (-np.arange(N)) % N, axis=axis)) / 2
        four = np.fft.fftn(z) * band
        p = np.fft.ifftn(four).real
        probe = max(
            probe, np.max(np.abs(np.fft.ifftn(four * mult).real)) / np.max(np.abs(p))
        )
    return dict(
        lobatto_points=N // 2 + 1,
        extension_matrix_linf=rownorm,
        restricted_grid_probe=probe,
        continuous_lower_single_mode=1 - float(lam(m, k)) ** d,
        continuous_upper_bernstein=d * k * k * pi * pi / 4 * (1 - float(lam(m, 1))),
        sufficient_ratio=sqrt(4 / (3 * pi * pi * d)),
    )


def transfers(m, k, ratio):
    rows = []
    for name, a in product(
        ["0.15", "difference", "smooth_transfer", "quartic"], [0.5, 0.8]
    ):
        # Univariate Jackson smoothing followed by the exact affine pullback.
        # Two active variables s,y and a dormant x. DCT-I is exact on degree-k polynomials in exact arithmetic.
        points = np.cos(np.arange(k + 1) * pi / k)
        s, y = np.meshgrid(points, points, indexing="ij")
        diff = name == "difference"
        arg = (y - s) / 2 if diff else a * s + (1 - a) * y
        p = poly("0" if diff else name, k) * (2 * a if diff else 1)
        co = dctn(C.chebval(arg, p), type=1) / k**2
        co[[0, -1], :] /= 2
        co[:, [0, -1]] /= 2
        for i, j in product(range(k + 1), repeat=2):
            co[i, j] = co[i, j] / float(lam(m, i) * lam(m, j)) if i + j <= k else 0.0
        z = np.cos(np.linspace(0, pi, 513))
        vv = C.chebvander(z, k)
        mi = float((vv @ co @ vv.T).min())
        # Angular interpolation error via the second derivative coefficient sums.
        err_grid = (
            (pi / 512) ** 2
            / 8
            * sum(
                abs(co[i, j]) * (i * i + j * j)
                for i, j in product(range(k + 1), repeat=2)
            )
        )
        xx = np.unique(np.r_[np.cos(np.linspace(0, pi, 32769)), 0, 0.15])
        approx = np.max(
            abs(
                C.chebval(xx, p)
                - value("0" if diff else name, xx) * (2 * a if diff else 1)
            )
        )
        rows.append(
            dict(
                section="transfer",
                d=3,
                m=m,
                k=k,
                requested_ratio=ratio,
                cert_degree=6 * (m - 1),
                function=name,
                a=a,
                approx_grid=approx,
                min_grid=mi,
                angular_min_error=err_grid,
                sos_slack_grid=max(0, -mi) + approx,
                slack_with_min_discretization=max(0, err_grid - mi) + approx,
            )
        )
    return rows


def job(pair):
    m, ratio = pair
    k = max(1, int(m * ratio))
    return [
        dict(
            section="operator",
            d=d,
            m=m,
            k=k,
            requested_ratio=ratio,
            cert_degree=2 * d * (m - 1),
            **operator(d, m, k),
        )
        for d in [1, 2, 3]
    ] + transfers(m, k, ratio)


from o1_alignment import alignment

if __name__ == "__main__":
    save(symbolic(), "o1_jackson_eigenvalues.csv")
    save(preservation(), "o1_lipschitz_preservation.csv")
    rows = [
        row
        for group in parallel(
            job, list(product([6, 10, 16, 24, 32], [0.25, 0.4, 0.5, 0.6])), 10
        )
        for row in group
    ]
    save(rows, "o1_neumann_sos_rates.csv")
    save(alignment(), "o1_familyB_lipschitz_alignment.csv")
    out = []
    for keys, g in (
        pd.DataFrame(rows)
        .query("section=='transfer'")
        .groupby(["requested_ratio", "function", "a"])
    ):
        out.append(
            dict(
                ratio=keys[0],
                function=keys[1],
                a=keys[2],
                slope=np.polyfit(np.log(g.cert_degree), np.log(g.sos_slack_grid), 1)[0],
            )
        )
    save(out, "o1_rate_fits.csv")
