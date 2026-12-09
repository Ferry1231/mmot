"""Tensor polynomial bases on intervals. Axis order follows the function arguments."""

from fractions import Fraction
from itertools import product
from math import comb
import numpy as np
from scipy.fft import dctn


def bern_basis(r, x):
    x = np.asarray(x)[..., None]
    j = np.arange(r + 1)
    return np.array([comb(r, k) for k in j], dtype=float) * x**j * (1 - x) ** (r - j)


def elevate(r, n, exact=False):
    """Row k gives the conditional count in r distinguished slots out of n."""
    if not 0 <= r <= n:
        raise ValueError("invalid elevation degrees")
    return np.array(
        [
            [
                Fraction(comb(r, i) * comb(n - r, k - i), comb(n, k))
                if 0 <= k - i <= n - r
                else Fraction(0)
                for i in range(r + 1)
            ]
            for k in range(n + 1)
        ],
        dtype=object if exact else float,
    )


def bern_affine(coeff, a, exact=False):
    """Control net for p(y, a*s+(1-a)*y) in bidegree (r,2r).

    Condition on m of the r affine factors choosing s. The remaining r-m
    choose y. Multiply their y basis by the first argument's degree-r basis.
    """
    r = len(coeff) - 1
    dtype = object if exact else float
    a = Fraction(a) if exact else float(a)
    out = np.zeros((r + 1, 2 * r + 1), dtype=dtype)
    for m in range(r + 1):
        n = r - m
        terms = np.zeros((m + 1, r + n + 1), dtype=dtype)
        for i, j in product(range(r + 1), range(n + 1)):
            weight = Fraction(comb(r, i) * comb(n, j), comb(r + n, i + j))
            terms[:, i + j] += (weight if exact else float(weight)) * coeff[
                i, j : j + m + 1
            ]
        out += (
            comb(r, m)
            * a**m
            * (1 - a) ** n
            * (elevate(m, r, exact) @ terms @ elevate(r + n, 2 * r, exact).T)
        )
    return out


def gauss_nodes(n):
    pi = np.arccos(np.longdouble(-1))
    return np.cos(pi * (np.arange(n, dtype=np.longdouble) + 0.5) / n)


def cheb_coeff(values):
    """Gauss-Chebyshev interpolation/projection using unnormalized DCT-II."""
    c = dctn(values, type=2) / np.prod(values.shape)
    for axis in range(c.ndim):
        idx = [slice(None)] * c.ndim
        idx[axis] = 0
        c[tuple(idx)] *= 0.5
    return c


def sos_identities(r):
    """Exact symbolic base cases and induction step for arbitrary tensor factors."""
    import sympy as sp

    x, A, B = sp.symbols("x A B")
    half = sp.Rational(1, 2)
    for j in range(r + 1):
        t = sp.chebyshevt(j, x)
        u = sp.chebyshevu(j - 1, x) if j else 0
        for sign in (-1, 1):
            assert (
                sp.expand(
                    1 + sign * t - half * ((1 + sign * t) ** 2 + (1 - x * x) * u**2)
                )
                == 0
            )
        k, l = j, r - j
        sq = x ** (k // 2) * (1 - x) ** (l // 2)
        assert (
            sp.expand(
                comb(r, j)
                * (sq**2 * x ** (k % 2) * (1 - x) ** (l % 2) - x**k * (1 - x) ** l)
            )
            == 0
        )
    assert (
        sp.expand(sum(comb(r, j) * x**j * (1 - x) ** (r - j) for j in range(r + 1)))
        == 1
    )
    for sign in (-1, 1):
        assert (
            sp.expand(
                1
                + sign * A * B
                - half * ((1 + A) * (1 + sign * B) + (1 - A) * (1 - sign * B))
            )
            == 0
        )
    # Products in distinct variables concatenate generator subsets and multiply squares.
    return {d: (r + 1) ** d for d in (1, 2, 3)}


def basis_transform(n, source):
    """Rational matrix from shifted Chebyshev to Bernstein control points, or its inverse.

    Coordinates are paired by x=2u-1. Both coefficient vectors have n+1 entries.
    """
    powers = [[Fraction(1)]]
    if n:
        powers.append([Fraction(-1), Fraction(2)])
    for j in range(2, n + 1):
        p = [Fraction(0)] * (j + 1)
        for i, v in enumerate(powers[-1]):
            p[i] -= 2 * v
            p[i + 1] += 4 * v
        for i, v in enumerate(powers[-2]):
            p[i] -= v
        powers.append(p)
    mat = np.array(
        [
            [
                sum(
                    p[i] * Fraction(comb(k, i), comb(n, i))
                    for i in range(min(len(p), k + 1))
                )
                for p in powers
            ]
            for k in range(n + 1)
        ],
        dtype=object,
    )
    if source == "chebyshev":
        return mat
    if source != "bernstein":
        raise ValueError("unknown source basis")
    import sympy as sp

    return np.vectorize(Fraction, otypes=[object])(
        np.array(sp.Matrix(mat).inv(), dtype=object)
    )


def transform_tensor(coeff, source):
    out = np.asarray(coeff, dtype=object)
    if not 1 <= out.ndim <= 3:
        raise ValueError("expected 1D, 2D or 3D coefficients")
    for axis, length in enumerate(out.shape):
        v = np.moveaxis(out, axis, 0)
        out = np.moveaxis(
            (basis_transform(length - 1, source) @ v.reshape(length, -1)).reshape(
                v.shape
            ),
            0,
            axis,
        )
    return out


def direct_dominance(coeff, basis):
    """Return the SOS margin, coordinates and lazy (weight, generators, square) terms.

    The represented polynomial is margin minus the input tensor polynomial.
    Each generator occurs at most once in a term. Coefficients are interpreted
    exactly, including binary floating-point inputs.
    """
    import sympy as sp
    from functools import lru_cache
    from itertools import product
    from math import prod

    coeff = np.asarray(coeff, dtype=object)
    if not 1 <= coeff.ndim <= 3 or 0 in coeff.shape:
        raise ValueError("expected a nonempty tensor of dimension 1..3")
    coord = sp.symbols(f"x0:{coeff.ndim}")
    coeff = np.vectorize(
        lambda x: Fraction(x.item() if isinstance(x, np.generic) else x),
        otypes=[object],
    )(coeff)
    half = Fraction(1, 2)

    @lru_cache(None)
    def signed_coordinate(axis, j, sign):
        x = coord[axis]
        factor = 1 + sign * sp.chebyshevt(j, x)
        terms = [(half, (), factor)] if factor != 0 else []
        if j:
            terms.append((half, (1 - x**2,), sp.chebyshevu(j - 1, x)))
        return tuple(terms)

    def signed_tensor(index, sign):
        if len(index) == 1:
            yield from signed_coordinate(0, index[0], sign)
            return
        axis = len(index) - 1
        for choice in (-1, 1):
            for (u, g, f), (v, h, p) in product(
                signed_tensor(index[:-1], choice),
                signed_coordinate(axis, index[-1], choice * sign),
            ):
                yield half * u * v, g + h, f * p

    if basis == "chebyshev":
        margin = sum(abs(c) for c in coeff.flat)

        def terms():
            for index in np.ndindex(coeff.shape):
                c = coeff[index]
                if c:
                    for w, g, f in signed_tensor(index, -1 if c > 0 else 1):
                        yield abs(c) * w, g, f
    elif basis == "bernstein":
        margin = max(abs(c) for c in coeff.flat)

        def terms():
            for index in np.ndindex(coeff.shape):
                weight = margin - coeff[index]
                if not weight:
                    continue
                generators = []
                factors = []
                for x, length, j in zip(coord, coeff.shape, index):
                    n = length - 1
                    weight *= comb(n, j)
                    if j % 2:
                        generators.append(x)
                    if (n - j) % 2:
                        generators.append(1 - x)
                    factors.append(x ** (j // 2) * (1 - x) ** ((n - j) // 2))
                yield weight, tuple(generators), prod(factors)
    else:
        raise ValueError("unknown polynomial basis")
    return margin, coord, terms()


def verify_tensor_witness(d, basis):
    """Compare every monomial coefficient of an explicit signed-tensor certificate."""
    from math import prod
    import sympy as sp

    coeff = np.zeros((3,) * d, dtype=int)
    coeff[(1,) * d] = -2
    coeff[(2,) * d] = 3
    coeff[(0,) * d] = -1
    margin, x, terms = direct_dominance(coeff, basis)
    target = sp.Integer(0)
    for idx in np.ndindex(coeff.shape):
        if not coeff[idx]:
            continue
        factors = [
            sp.chebyshevt(j, z)
            if basis == "chebyshev"
            else comb(2, j) * z**j * (1 - z) ** (2 - j)
            for j, z in zip(idx, x)
        ]
        target += int(coeff[idx]) * prod(factors)
    # Independent monomial reconstruction checks the tensor witness.
    reconstructed = sp.Poly(0, *x)
    count = 0
    for weight, g, f in terms:
        assert weight >= 0
        reconstructed += sp.Poly(weight * prod(g) * f**2, *x)
        count += 1
    if reconstructed != sp.Poly(margin - target, *x):
        # Equality must ignore the coefficient domain chosen by SymPy.
        assert (reconstructed - sp.Poly(margin - target, *x)).is_zero
    return count
