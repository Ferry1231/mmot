import pytest
from mmot_sos.marginals import remez_pair, moment_pair, check_order, finite_asian


@pytest.mark.parametrize("r", [2, 4, 6, 8, 10, 12])
def test_pair(r):
    a, b, e, p = remez_pair(r)
    assert len(a.x) + len(b.x) == r + 2
    assert abs(abs(a.p @ abs(a.x) - b.p @ abs(b.x)) - 2 * e) < 1e-13
    A, B, _, _ = moment_pair(r, 3)
    for u, v in zip(A, B):
        for j in range(r + 1):
            assert abs(u.p @ u.x**j - v.p @ v.x**j) < 1e-12
    assert check_order(A) and check_order(B)


def test_discrete_values():
    A, B, e, _ = moment_pair(4, 3)
    assert abs(finite_asian(A)["value"] - finite_asian(B)["value"]) > e


def test_continuous_family():
    from mmot_sos.marginals import (
        family_a_moments,
        family_a_order,
        family_a_samples,
        continuous_bracket,
    )

    samples = family_a_samples(16, 12000, 2027)
    assert abs(samples).max() < 1
    assert family_a_order(16)[1] > 0
    assert max(abs(samples.mean(axis=0))) < 0.006
    moments = family_a_moments(16, 4)
    assert all(moments[:, 1] == 0)
    assert continuous_bracket(4, 0.15)[0] <= continuous_bracket(4, 0.15)[1]


def test_exact_atomic_and_continuous_brackets():
    from fractions import Fraction
    from mmot_sos.marginals import component_asian
    from mmot_sos.reference import beta_component, component_lower, STEP

    a, b, *_ = moment_pair(6, 3)
    for m, n in zip(a, b):
        for j in range(7):
            assert sum(p * x**j for x, p in zip(m.exact_x, m.exact_p)) == sum(
                p * x**j for x, p in zip(n.exact_x, n.exact_p)
            )
    price = component_asian(a)
    assert Fraction(price["exact_lower"]) == Fraction(price["exact_upper"])
    masses = [
        sum(beta_component(2, STEP, i, k)[0][0].values())
        for i in range(3)
        for k in range(9)
    ]
    assert sum(masses) == 1
    witness = component_lower(2, 0, 1, 1, 4)
    assert 0 < witness["fraction"] <= 1 and witness["lower"] > 0


@pytest.mark.parametrize("strike", [0.0, 0.15])
def test_early_affine_settlement_preserves_price(strike):
    from math import comb
    import numpy as np
    from mmot_sos.marginals import Law
    from mmot_sos.grid import state_grid, grid_lp, refined_lp

    laws = [
        Law(
            np.arange(-t, t + 1, 2) / 8,
            np.array([comb(t, k) / 2**t for k in range(t + 1)]),
        )
        for t in range(1, 5)
    ]
    full = state_grid(laws, strike)
    reduced = state_grid(laws, strike, settle_affine=True)
    assert len(reduced.cost) < len(full.cost)
    _, expected = grid_lp(full)
    actual = refined_lp(reduced, 1 / 8, primal_pricing=True)
    assert abs(actual["value"] - expected["value"]) < 1e-10
    assert actual["dual_residual"] < 1e-9
