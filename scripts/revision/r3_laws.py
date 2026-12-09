"""Rational integration of symmetric translated Beta mixtures used in R3."""

from functools import lru_cache
from math import comb
import json
from common import OUT, ROOT, F, pd
import numpy as np
from instances import get_laws, observations
from mmot_sos.marginals import (
    RADIUS,
    shifts,
    beta_call,
    beta_power,
    cheb_power,
    family_a_samples,
)


@lru_cache(None)
def case(family, t):
    selected = json.loads((OUT / "e1_reference_brackets.json").read_text())
    if family == "A":
        row = (
            pd.read_csv(ROOT / "results/exp1/rates.csv", dtype=str)
            .query("family=='A' and T==@tstr and K=='0.0'", local_dict={"tstr": str(t)})
            .iloc[0]
        )
        return dict(
            family=family,
            T=t,
            kind="straddle",
            ref_lower=row.reference_lower,
            ref_upper=row.reference_upper,
        )
    if family == "H1" and t in (2, 8):
        return dict(
            family=family,
            T=t,
            kind="straddle",
            radii_64={2: [8, 55], 8: [2, 4, 7, 11, 17, 25, 37, 55]}[t],
            p="7/8",
        )
    if family == "S":
        return dict(family=family, T=t, kind="straddle")
    return next(
        c
        for c in selected
        if c["T"] == t and c["family"] == ("H1" if family == "H1-cont" else family)
    )


@lru_cache(None)
def mixture(family, t):
    """Per-date (center, mass) and common continuous component radius."""
    if family == "A":
        return [shifts(i + 1) for i in range(t)], RADIUS
    if family == "S":
        step = F(1, 2 * (t - 1))
        return [
            [((2 * j - i) * step, F(comb(i, j), 2**i)) for j in range(i + 1)]
            for i in range(t)
        ], F(1, 10)
    return [list(zip(l.exact_x, l.exact_p)) for l in get_laws(case(family, t))], F(
        1, 25
    ) if family == "H1-cont" else F(0)


@lru_cache(None)
def call(center, k, radius):
    return (
        radius / RADIUS * beta_call((center - k) * RADIUS / radius, 0)
        if radius
        else max(center - k, 0)
    )


def absolute(center, radius):
    return 2 * call(center, 0, radius) - center


@lru_cache(None)
def moments(family, t, r):
    atoms, b = mixture(family, t)
    noise = [
        sum(
            comb(j, k) * (2 * b) ** k * (-b) ** (j - k) * beta_power(k)
            for k in range(j + 1)
        )
        for j in range(r + 1)
    ]
    result = []
    for law in atoms:
        power = [
            sum(
                w * sum(comb(j, k) * x ** (j - k) * noise[k] for k in range(j + 1))
                for x, w in law
            )
            for j in range(r + 1)
        ]
        result.append(
            [sum(i * m for i, m in zip(poly, power)) for poly in cheb_power(r)]
        )
    return np.array(result, dtype=object)


def samples(family, t, n, seed):
    if family == "A":
        return family_a_samples(t, n, seed)
    if family != "H1-cont":
        return observations(case(family, t), n, seed)
    cols = []
    for stream, law in zip(
        np.random.SeedSequence(seed).spawn(t), get_laws(case(family, t))
    ):
        rng = np.random.default_rng(stream)
        cols.append(
            rng.choice(law.x, size=n, p=law.p) + (2 * rng.beta(5, 5, n) - 1) / 25
        )
    return np.column_stack(cols)


def jensen(family, t):
    laws, b = mixture(family, t)
    return sum(w * absolute(x, b) for l in laws for x, w in l) / t
