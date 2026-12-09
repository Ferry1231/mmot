"""Exact sparse tensor Chebyshev algebra used to assemble coefficient identities."""

from fractions import Fraction as F
from functools import lru_cache
from itertools import product
from math import lcm
import numpy as np
from scipy.sparse import csc_matrix


@lru_cache(None)
def indices(d, n):
    if n < 0:
        return ()
    if d == 0:
        return ((),)
    return tuple((i,) + tail for i in range(n + 1) for tail in indices(d - 1, n - i))


def add(p, q, scale=1):
    p = p.copy()
    for k, v in q.items():
        p[k] = p.get(k, 0) + scale * v
        if not p[k]:
            del p[k]
    return p


def mul(p, q):
    out = {}
    for i, x in p.items():
        for j, y in q.items():
            choices = [(a + b, abs(a - b)) if a * b else (a + b,) for a, b in zip(i, j)]
            terms = list(product(*choices))
            w = F(x * y, len(terms))
            for k in terms:
                out[k] = out.get(k, 0) + w
    return {k: v for k, v in out.items() if v}


def scale(p, a):
    return {k: a * v for k, v in p.items() if a * v}


def sequence(x, r):
    z = (0,) * len(next(iter(x)))
    seq = [{z: 1}, x]
    for _ in range(2, r + 1):
        seq.append(add(scale(mul(x, seq[-1]), 2), seq[-2], -1))
    return seq[: r + 1]


class CoeffMap:
    """Retain exact rational entries alongside the solver's floating matrix."""

    def __init__(self, rows, columns):
        entries = [
            (rows[k], j, F(v)) for j, p in enumerate(columns) for k, v in p.items() if v
        ]
        self.den = lcm(*(v.denominator for _, _, v in entries))
        self.i = np.array([i for i, _, _ in entries], dtype=int)
        self.j = np.array([j for _, j, _ in entries], dtype=int)
        self.nums = np.array([int(v * self.den) for _, _, v in entries], dtype=object)
        self.shape = (len(rows), len(columns))
        self.matrix = csc_matrix(
            ([float(v) for _, _, v in entries], (self.i, self.j)), shape=self.shape
        )

    def exact(self, x):
        pairs = [float(v).as_integer_ratio() for v in x]
        den = max(b for _, b in pairs)
        nums = np.array([a * (den // b) for a, b in pairs], dtype=object)
        out = np.zeros(self.shape[0], dtype=object)
        np.add.at(out, self.i, self.nums * nums[self.j])
        return out, den * self.den
