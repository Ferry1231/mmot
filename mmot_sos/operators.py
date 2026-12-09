"""Direct commutators. Martingale residuals are affine in y: store both endpoints."""

import numpy as np
from numpy.polynomial import chebyshev as C
from .bases import bern_basis, bern_affine, cheb_coeff, elevate, gauss_nodes


def hedge(case, x, s, r, shift=False):
    if case == "smooth":
        return np.exp(0.5 * x - 0.3 * s)
    if case == "C11":
        return np.maximum(x - 0.2, 0) ** 2 * (1 + 0.5 * s)
    if case == "Lip":
        return abs(x - 0.1) + 0.5 * abs(s - 0.3)
    z = 2 * x - 1 if shift else x
    if case == "leak":
        return np.cos((r + 1) * np.arccos(z)) + 0 * s
    if case != "series":
        raise ValueError(case)
    return C.chebval(z, np.r_[0, 1 / np.arange(1, 4 * r + 1) ** 2]) + 0 * s


def value(case, y, u):
    if case == "smooth":
        return np.sin(2 * y + u) + 0.5 * u * u
    if case == "C11":
        return np.maximum(u - 0.4, 0) ** 2 + 0.3 * np.maximum(y - 0.5, 0) ** 2
    if case == "Lip":
        return abs(u - 0.5) + 0.2 * abs(y - 0.3)
    raise ValueError(case)


def jackson(r):
    k = np.arange(r + 1, dtype=np.longdouble)
    theta = np.arccos(np.longdouble(-1)) / (r + 2)
    return ((r + 2 - k) * np.cos(k * theta) + np.sin(k * theta) / np.tan(theta)) / (
        r + 2
    )


def project(f, r, n):
    x = gauss_nodes(n)
    g = jackson(r)
    return cheb_coeff(f(x[:, None], x[None, :]))[: r + 1, : r + 1] * g[:, None] * g


def mart(case, r, op, n=None):
    if op == "Bernstein":
        x = np.arange(r + 1) / r
        u = np.arange(r + 2) / (r + 1)
        h = hedge(case, x[:, None], x[None, :], r, True)
        E = elevate(r, r + 1)
        bh = E @ h @ E.T
        # x*b_{r,k}=(k+1)/(r+1)*b_{r+1,k+1}
        xh = u[:, None] * np.vstack([np.zeros(r + 1), h]) @ E.T
        hp = hedge(case, u[:, None], u[None, :], r, True)
        return [hp * (y - u[:, None]) - y * bh + xh for y in (0, 1)]
    n = n or 16 * r + 96
    h = lambda x, s: hedge(case, x, s, r)
    jh = project(h, r, n)
    xjh = np.zeros((r + 2, r + 1), dtype=jh.dtype)
    xjh[1] += jh[0]
    xjh[2:] += jh[1:] / 2
    xjh[:-2] += jh[1:] / 2
    const = xjh - np.pad(project(lambda x, s: x * h(x, s), r, n), ((0, 1), (0, 0)))
    linear = np.pad((jackson(r)[1] - 1) * jh, ((0, 1), (0, 0)))
    return [const - linear, const + linear]


def transfer(case, r, a, op, n=None):
    if op == "Bernstein":
        x = np.arange(r + 1) / r
        y = np.arange(2 * r + 1)[None, :] / (2 * r)
        return value(case, y, a * x[:, None] + (1 - a) * y) - bern_affine(
            value(case, x[:, None], x[None, :]), a
        )
    n = n or 16 * r + 96
    v = lambda y, u: value(case, y, u)
    left = project(lambda s, y: v(y, a * s + (1 - a) * y), r, n)
    c = project(v, r, n)
    # Exact degree after affine substitution. DCT at these sizes has no aliasing.
    s, y = np.meshgrid(gauss_nodes(r + 1), gauss_nodes(2 * r + 1), indexing="ij")
    right = cheb_coeff(C.chebval2d(y, a * s + (1 - a) * y, c))
    return np.pad(left, ((0, 0), (0, r))) - right


def metrics(c, op):
    cs = c if isinstance(c, list) else [c]
    m, n = cs[0].shape
    grid = np.cos(np.linspace(0, np.pi, max(513, 16 * max(m, n) + 1)))
    if op == "Bernstein":
        x = (1 + grid) / 2
        X, Y = bern_basis(m - 1, x), bern_basis(n - 1, x)
        margin = max(np.max(abs(t)) for t in cs)
    else:
        X, Y = C.chebvander(grid, m - 1), C.chebvander(grid, n - 1)
        terms = [(cs[1] + cs[0]) / 2, (cs[1] - cs[0]) / 2] if len(cs) == 2 else cs
        margin = sum(np.sum(abs(t)) for t in terms)
    sup = max(np.max(abs(X @ np.asarray(t, float) @ Y.T)) for t in cs)
    return float(sup), float(margin)


def sup_grid_allowance(c, op):
    """Tensor linear-interpolation error in cosine angle (apart from evaluation roundoff)."""
    tensors = c if isinstance(c, list) else [c]
    npts = max(513, 16 * max(tensors[0].shape) + 1)
    bounds = []
    for p in tensors:
        curvature = 0.0
        for axis, length in enumerate(p.shape):
            n = length - 1
            if op == "Bernstein":
                curvature += n * np.max(abs(np.diff(p, axis=axis))) / 2
                if n >= 2:
                    curvature += (
                        n * (n - 1) * np.max(abs(np.diff(p, n=2, axis=axis))) / 4
                    )
            else:
                shape = [1, 1]
                shape[axis] = length
                curvature += np.sum(abs(p) * (np.arange(length) ** 2).reshape(shape))
        bounds.append(float(curvature) * (np.pi / (npts - 1)) ** 2 / 8)
    return max(bounds)
