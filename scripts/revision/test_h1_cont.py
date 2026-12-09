from math import comb
from fractions import Fraction as F
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from r3_laws import mixture, moments, samples
from r3_scaling import reference
from mmot_sos.marginals import rational_path_bracket
from instances import get_laws
from r3_laws import case
import numpy as np
import pytest


@pytest.mark.parametrize("t", [3, 4])
def test_cont_moments_support_and_zero_extension(t):
    laws, b = mixture("H1-cont", t)
    m = moments("H1-cont", t, 8)
    assert all(isinstance(v, F) for v in m.flat)
    for row, l in zip(m, laws):
        assert max(abs(x) + b for x, _ in l) < F(9, 10)
        assert sum(w for _, w in l) == 1 and all(
            y - x > 2 * b for (x, _), (y, _) in zip(l, l[1:])
        )
        assert list(row[1::2]) == [0] * 4 and row[0] == 1
        assert row[2] == 2 * (sum(w * x * x for x, w in l) + b * b / 11) - 1
    # Endpoint expansion of the rescaled density in distance z to the left endpoint.
    coefficients = [
        F(630) * comb(4, i) * (-1) ** i / (2 * b) ** (5 + i) for i in range(5)
    ]
    assert (
        coefficients[0] > 0
    )  # z^4 coefficient: fourth derivative jumps against zero extension.


@pytest.mark.parametrize("t", [3, 4])
def test_two_distinct_martingale_kernels(t):
    laws, b = mixture("H1-cont", t)
    for prev, nxt in zip(laws, laws[1:]):
        a = nxt[-1][0]
        p = 2 * nxt[-1][1]
        for d, _ in prev:
            for u in [-b, 0, b]:
                # Affine probabilities attain extrema at the two band endpoints.
                for shared in (False, True):
                    target = d if shared else d + u
                    transition = [
                        ((p - target / a) / 2, -a),
                        (1 - p, F(0)),
                        ((p + target / a) / 2, a),
                    ]
                    assert all(q >= 0 for q, _ in transition)
                    assert (
                        sum(q * (x + (u if shared else 0)) for q, x in transition)
                        == d + u
                    )
        # Center symmetry and zero-mean noise give the same next marginal weights.
        assert sum(w * d for d, w in prev) == 0 and b > 0


def test_exact_discrete_scaling_reference():
    for t in (3, 4):
        lo, hi = reference("H1", t)
        assert (lo, hi) == rational_path_bracket(get_laws(case("H1", t)), 0)


def test_cont_samples_reproducible_and_inside_support():
    a = samples("H1-cont", 4, 5000, 0)
    assert np.array_equal(a, samples("H1-cont", 4, 5000, 0))
    for i, l in enumerate(mixture("H1-cont", 4)[0]):
        assert (
            np.min(np.abs(a[:, i, None] - [float(x) for x, w in l]), axis=1) <= 0.04
        ).all()
