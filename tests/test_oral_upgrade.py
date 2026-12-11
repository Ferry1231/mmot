"""Independent algebra, positivity, martingale and application checks for the oral campaign."""

import sys
from fractions import Fraction as F
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/oral_upgrade"))
from campaign import np
import pytest
from run_o1_jackson_neumann_gate import lam
from o1_alignment import ledger
from run_o2_sos_vs_lp_separation import toy_rows, smoothed_huber, truth
from bench import model, payoff
from run_o3_dual_regularity_audit import concave_values
from chain_neural import integer_net, spectral, local_bound
from mmot_sos.baselines import Net
from run_o5_scaling_and_diagnostics import long_truth, long_law
from continuous_lift import integral, exact_lp
from run_o6_smile_application import moves, DEN, smile, shadow_transition
from mmot_sos.marginals import check_order


@pytest.mark.parametrize("m", [2, 3, 4, 5, 6])
def test_jackson_convolution_and_multiplier(m):
    weights = np.convolve(np.ones(m, dtype=int), np.ones(m, dtype=int))
    auto = np.correlate(weights, weights, "full")
    center = len(auto) // 2
    assert all(
        lam(m, j) == F(int(a), int(auto[center])) for j, a in enumerate(auto[center:])
    )
    assert lam(m, 1) == 1 - F(3, 2 * m * m + 1)
    assert all(0 <= 1 - lam(m, j) <= F(3 * j * j, 2 * m * m + 1) for j in range(m + 1))


@pytest.mark.parametrize("T", [2, 3, 4])
def test_bellman_jensen_closed_form_full_box(T):
    grid = [F(-1), F(-3, 5), F(0), F(2, 7), F(1)]
    for x, s, y in product(grid, repeat=3):
        u = lambda t, x, s: abs(t * s - x) / T
        assert abs(x) / T == u(2, y, (x + y) / 2)
        for t in range(2, T):
            assert (
                abs(x) / T + u(t, x, s) - u(t + 1, y, (t * s + y) / (t + 1))
                == (abs(x) + abs(t * s - x) - abs(t * s)) / T
                >= 0
            )
        assert abs(x) / T + u(T, x, s) >= abs(s)
    assert F(T * T + 1, T * T) <= F(5, 4)
    _, _, rep = ledger(T, 4)
    assert len(rep) == T and all(F(0) <= v <= a + b for v, a, b in rep)


@pytest.mark.parametrize("kind", ["huber", "quartic", "inverted", "cubic", "band"])
def test_terminal_polynomial_identical_to_true_payoff(kind):
    m = model(3, 2, kind, "schmudgen")
    for b in m.blocks:
        if b.kind not in m.branches:
            continue
        lo, hi = m.branches[b.kind][:2]
        for x, s in product([F(-2, 3), F(0), F(3, 4)], [lo, (lo + hi) / 2, hi]):
            from mmot_sos.marginals import cheb_power

            ev = lambda j, x: sum(c * x**k for k, c in enumerate(cheb_power(j)[j]))
            assert sum(
                v * ev(i, x) * ev(j, s) for (i, j), v in b.constant.items()
            ) == -payoff(kind, x, s, 3)


def test_elevated_toy_contacts_and_cubic_spread():
    assert [F(row["bernstein_gap"]) for row in toy_rows()] == [
        F(1, r - 1) for r in [4, 8, 12, 16, 24, 32, 48, 64]
    ]
    lo, hi = truth("asym_skew", 2, "cubic")
    static, _ = truth("asym_skew", 2, "cubic", False)
    assert lo == hi == F(1, 128) and (static - lo) / lo == F(7, 8)


def test_concave_majorant_at_grid_points():
    x = np.linspace(-1, 1, 41)
    v = np.sin(4 * x) + x * x
    y = concave_values(x, v)
    assert np.all(y >= v - 1e-12) and np.max(np.diff(y, 2)) < 1e-12
    np.testing.assert_allclose(concave_values(x, -x * x), -x * x)


def test_exact_grid_neural_evaluation_and_cover():
    rng = np.random.default_rng(11)
    net = Net(2, 4, rng)
    x = np.array([-2, 0, 3])
    s = np.array([1, 0, -3])
    v, d = integer_net(net, [x, s], 4)
    for i, (a, b) in enumerate(zip(x, s)):
        inputs = [F(int(a), 4), F(int(b), 4)]
        A, B, Cc, E = net.par
        true = F(E[0]) + sum(
            F(w) * max(0, F(c) + sum(z * F(k) for z, k in zip(inputs, col)))
            for c, w, col in zip(B, Cc, A.T)
        )
        assert F(v[i], d) == true
    assert (
        float(spectral(net))
        >= np.linalg.norm(net.par[0], 2) * np.linalg.norm(net.par[2]) - 1e-13
    )
    nets = dict(
        phi=[Net(1, 2, rng) for _ in range(3)],
        h=[Net(1, 2, rng), Net(2, 2, rng)],
        v=[Net(2, 2, rng), Net(2, 2, rng)],
    )
    for nn in [n for family in nets.values() for n in family]:
        for mat in nn.par:
            mat.fill(0)
    row = local_bound(nets, F(0), 3, "straddle", grid=5, pgd=False)
    assert row["grid_nodes"] == 25 + 125 + 2 * 25 and row["cert_value"] >= 1


def test_lift_weights_and_positive_rational_primal():
    b = F(1, 25)
    assert integral(0, b, 2) / integral(0, b, 0) == b * b / 11
    assert smoothed_huber(F(1, 2)) == F(1, 2) - F(3, 40)
    assert exact_lp([{0: 1, 1: 1}, {0: 1, 1: -1}], [1, 0], [1, 0]) == [F(1, 2)] * 2


def test_h1_long_exact_knapsack_matches_path_lp():
    from mmot_sos.marginals import rational_path_bracket

    for t in (2, 4):
        low, hi = rational_path_bracket(long_law(t), 0)
        r = long_truth(t)
        assert low == hi == F(r["lower"]) and F(r["support"]) <= F(85, 100)


def test_heston_joint_step_stops_preserves_mean_and_shadow():
    for x, v in product([-56, -24, 0, 27, 56], [0, 4, 31, 40]):
        a = moves(x, v)
        assert sum(w for _, w in a) == DEN
        assert sum(y * w for (y, _), w in a) == x * DEN
        assert all(abs(y) <= 56 and 0 <= z <= 40 for (y, z), w in a)
    dist = smile(2)
    assert check_order(dist)
    shadow = shadow_transition(*dist)
    assert all(sum(p for _, p in r) == 1 for r in shadow)
    for j, w in enumerate(dist[1].exact_p):
        assert (
            sum(
                dist[0].exact_p[i] * p
                for i, r in enumerate(shadow)
                for k, p in r
                if k == j
            )
            == w
        )
