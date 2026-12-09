from fractions import Fraction as F
from math import comb
import numpy as np
from mmot_sos.bases import sos_identities, bern_affine, elevate
from mmot_sos.operators import mart, transfer, metrics


def test_identities():
    assert sos_identities(8) == {1: 9, 2: 81, 3: 729}


def test_affine_control_net():
    def b(n, x):
        return np.array([comb(n, i) * x**i * (1 - x) ** (n - i) for i in range(n + 1)])

    c = np.arange(16).reshape(4, 4) ** 2
    a, s, y = F(4, 5), F(7, 11), F(2, 7)
    assert b(3, s) @ bern_affine(c, a, True) @ b(6, y) == b(3, y) @ c @ b(
        3, a * s + (1 - a) * y
    )
    assert all(elevate(3, 8, True).sum(axis=1) == 1)


def test_leakage():
    sup, margin = metrics(mart("leak", 8, "Jackson"), "Jackson")
    assert margin >= sup - 1e-14 and sup > 1e-4
    for op in ("Jackson", "Bernstein"):
        sup, margin = metrics(transfer("Lip", 6, 0.8, op), op)
        assert 0 < sup <= margin + 1e-14


def test_tensor_coordinate_transforms():
    from mmot_sos.bases import transform_tensor

    for shape in [(5,), (4, 3), (2, 3, 4)]:
        c = np.arange(np.prod(shape)).reshape(shape)
        net = transform_tensor(c, "chebyshev")
        assert np.array_equal(transform_tensor(net, "bernstein"), c)
        u = F(3, 7)
        x = 2 * u - 1
        tc = [1, x]
        for j in range(3):
            tc.append(2 * x * tc[-1] - tc[-2])
        cheb = c
        bern = net
        for n in shape:
            cheb = np.tensordot(tc[:n], cheb, axes=1)
            bern = np.tensordot(
                [comb(n - 1, k) * u**k * (1 - u) ** (n - 1 - k) for k in range(n)],
                bern,
                axes=1,
            )
        assert bern == cheb


def test_general_direct_sos_witnesses():
    from mmot_sos.bases import verify_tensor_witness

    for basis in ["chebyshev", "bernstein"]:
        for d in [1, 2, 3]:
            assert verify_tensor_witness(d, basis) > 0
