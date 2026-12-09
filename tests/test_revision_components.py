from fractions import Fraction as F
from copy import deepcopy
import numpy as np
import pytest
from mmot_sos.revision_models import ChainBernsteinLP, MomentStaticSOS, axis_net
from mmot_sos.revision_math import (
    jensen_a,
    sample_jensen,
    atomic_family,
    convex_order_proj,
)
from mmot_sos.marginals import family_a_moments, continuous_bracket, sample_moments
from mmot_sos.sdp_builder import ChainSDP
from mmot_sos.certifier import certify, audit_violation
from mmot_sos.experiments import exact_law_moments
from mmot_sos.revision_witness import export_witness
from scripts.revision.check_witness_standalone import verify, audit


def test_jensen_and_dyadic():
    assert jensen_a(3, F(3, 20)) == continuous_bracket(3, F(3, 20))[1]
    x = np.array([[0.125, 0.5], [-0.1, -0.25]])
    raw, slack, cert = sample_jensen(x)
    assert raw == sum(abs(F(v)) for v in x.flat) / 4 and F(cert) >= raw + F(slack)
    m = sample_moments(x, 3)
    assert m[0, 2] == sum(2 * F(v) ** 2 - 1 for v in x[:, 0]) / 2


def test_w2_projection():
    x = np.array([[-0.9, -0.2, -0.6], [0.9, 0.1, 0.4], [0.8, 0.7, 0.6]])
    y, dist = convex_order_proj(x)
    assert (y >= -1).all() and (y <= 1).all() and all(v >= 0 for v in dist)
    assert all(sum(c) == sum(y[:, -1]) for c in y.T)
    for a, b in zip(y.T, y.T[1:]):
        for k in np.unique(y):
            assert sum(max(0, v - k) for v in a) <= sum(max(0, v - k) for v in b)
    np.testing.assert_array_equal(y[:, -1], sorted(map(F, x[:, -1])))
    z, _ = convex_order_proj(np.array([[-1.0, -0.25], [1.0, 0.25]]))
    assert list(z[:, 0]) == [F(-1, 4), F(1, 4)]


@pytest.mark.parametrize("kind", ["butterfly", "capped"])
def test_shared_multibranch_cash(kind):
    m = ChainSDP(3, 4, payoff=kind)
    assert len([b for b in m.blocks if b.t == 3]) == 4
    assert [b.kind for b in m.blocks[:2]] == ["initial", "interior"]
    raw = dict(
        w=np.zeros(m.w.size),
        Q=[[np.zeros((len(g.basis),) * 2) for g in b.grams] for b in m.blocks],
    )
    c = certify(m, raw, family_a_moments(3, 4), strict_audit=True, details=True)
    assert c["status"] == "verified"
    assert F(c["repair_ledger"][-1]["delta"]) == max(
        F(b["margin_exact"]) for b in c["block_details"] if b["date"] == 3
    )
    assert max(audit_violation(c, n_random=200, n_pgd=5).values()) == 0


def test_strict_failure_and_increment():
    m = ChainSDP(2, 2)
    mom = family_a_moments(2, 2)
    raw, _ = m.solve(mom)
    c = certify(m, raw, mom, strict_audit=True)
    assert c["status"] == "verified" and all(
        F(v["actual"]) >= F(v["delta"]) for v in c["repair_ledger"]
    )
    assert F(c["objective"]) >= F(c["raw_exact"]) + F(c["repair_actual_exact"])
    raw["Q"][0][0][0, 0] = np.nan
    assert certify(m, raw, mom, strict_audit=True)["status"] == "verification_failed"


@pytest.mark.parametrize("convention", ["same", "theorem"])
def test_positive_control_nets(convention):
    m = ChainBernsteinLP(3, 4, convention=convention, payoff="butterfly")
    mom = family_a_moments(3, 4)
    raw, _ = m.solve(mom)
    c = certify(m, raw, mom, strict_audit=True)
    assert (
        c["status"] == "verified"
        and max(audit_violation(c, n_random=300, n_pgd=5).values()) == 0
    )
    a, nums, den = axis_net(2, F(0), F(1, 4))
    assert list(nums[:, 1] / F(den)) == [0, F(1, 8), F(1, 4)]
    assert list(nums[:, 2] / F(den)) == [-1, -1, F(-7, 8)]


def test_static_models():
    mom = family_a_moments(2, 4)
    for m in [MomentStaticSOS(2, 4), ChainSDP(2, 4, static_only=True)]:
        raw, _ = m.solve(mom)
        c = certify(m, raw, mom, strict_audit=True)
        assert c["status"] == "verified" and F(c["objective"]) >= jensen_a(2) - F(1, 20)
        assert max(audit_violation(c, n_random=100, n_pgd=5).values()) == 0
        if m.univariate:
            assert all(len(next(iter(b.rows))) == 1 for b in m.blocks)
        else:
            assert np.all(raw["w"][m.fields["h", 1][0]] == 0)


@pytest.mark.parametrize("sample,kind", [(False, "butterfly"), (True, "straddle")])
def test_independent_standalone(sample, kind):
    laws = atomic_family([F(1, 8), F(1, 4), F(1, 2)])
    x = (
        np.random.default_rng(72).choice([-0.125, 0.125], size=(50, 3))
        if sample
        else None
    )
    mom = sample_moments(x, 4) if sample else [exact_law_moments(l, 4) for l in laws]
    m = ChainSDP(3, 4, mode="cheb_l1_robust" if sample else "exact", payoff=kind)
    raw, _ = m.solve(mom, 50)
    c = certify(m, raw, mom, 50, strict_audit=True, details=True)
    doc = export_witness(m, raw, c, mom, laws, x)
    assert verify(doc) == c["objective"] and max(audit(doc, 100, 5).values()) == 0
    doc["objective"] = "0"
    with pytest.raises(ValueError):
        verify(doc)
    bad = deepcopy(doc)
    bad["blocks"].pop()
    with pytest.raises(ValueError, match="branch"):
        verify(bad)
