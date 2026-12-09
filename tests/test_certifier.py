from fractions import Fraction as F
import numpy as np
import pytest
from mmot_sos.sdp_builder import ChainSDP
from mmot_sos.certifier import certify, audit_violation, eig_shift
from mmot_sos.marginals import moment_pair


@pytest.mark.parametrize("T,r,cone", [(2, 2, "putinar"), (3, 4, "schmudgen")])
def test_solver_certificate(T, r, cone):
    A, *_ = moment_pair(r, T)
    moments = [l.moments(r) for l in A]
    m = ChainSDP(T, r, 0.15, cone)
    raw, meta = m.solve(moments)
    cert = certify(m, raw, moments)
    assert meta["status"] in ("optimal", "optimal_inaccurate")
    assert cert["repair"] < 1e-6
    assert max(audit_violation(cert).values()) <= 1e-15
    j = m.fields["phi", 1][0][0]
    raw["w"][j] -= 0.25
    repaired = certify(m, raw, moments)
    assert F(repaired["w"][j]) - F(raw["w"][j]) >= F(0.25) - F(1e-8)
    assert max(audit_violation(repaired, n_random=1000, n_pgd=20).values()) <= 1e-15


def test_indefinite_gram():
    assert eig_shift(np.array([[1.0, 2.0], [2.0, 1.0]])) >= 1


@pytest.mark.parametrize(
    "mode", ["empirical_unreg", "cheb_l1_robust", "lipschitz_w1", "sample_split"]
)
def test_policy_modes(mode):
    from mmot_sos.marginals import family_a_moments

    m = ChainSDP(2, 2, -0.125, mode=mode)
    moments = family_a_moments(2, 2)
    raw, meta = m.solve(moments, 256)
    cert = certify(m, raw, moments, 256, holdout=moments)
    assert np.isfinite(float(cert["objective"]))
    assert max(audit_violation(cert).values()) <= 1e-15
    if mode == "lipschitz_w1":
        # Damage both derivative inequalities by lowering their shared constant.
        raw["w"][m.fields["L", 1][0]] -= 0.5
        cert = certify(m, raw, moments, 256)
        assert max(audit_violation(cert, n_random=500, n_pgd=20).values()) <= 1e-15


def test_entropic_conditional_tilts():
    from mmot_sos.baselines import fitted_grid, entropic
    from mmot_sos.grid import state_grid

    _, info = entropic(state_grid(fitted_grid(3, stride=4), 0))
    assert info["primal_residual"] < 3e-6


def test_neural_cover_dominates_pgd():
    from mmot_sos.baselines import neural, neural_expect, audit_baseline
    from mmot_sos.certifier import certify_neural

    net, _ = neural(3, 0.125, steps=3)
    raw = neural_expect(net["phi"])
    cert = certify_neural(net, raw, 3, 0.125, grid_size=5)
    assert F(cert["grid_repair"]) >= F(
        audit_baseline(net, 3, 0.125, n_random=500, n_pgd=20)
    )
    assert F(cert["certified_decimal"]) >= raw + F(cert["grid_repair"])


def test_unit_interval_affine_equivalence():
    from mmot_sos.bases import basis_transform
    from mmot_sos.marginals import family_a_moments
    from mmot_sos.certifier import bernstein_coefficients

    moments = family_a_moments(2, 2)
    control = moments @ basis_transform(2, "bernstein")
    a = ChainSDP(2, 2, 0)
    b = ChainSDP(2, 2, 0.5, basis="bernstein")
    sa, _ = a.solve(moments)
    sb, _ = b.solve(control)
    ca = certify(a, sa, moments)
    cb = certify(b, sb, control)
    assert abs(2 * float(cb["objective"]) - float(ca["objective"])) < 1e-6
    assert max(audit_violation(cb, (0, 1)).values()) <= 1e-15
    assert len(bernstein_coefficients(cb, "phi", 1)) == 3


def test_unregularized_recession_report():
    from mmot_sos.marginals import family_a_samples, sample_moments

    samples = family_a_samples(2, 200, 17)
    m = sample_moments(samples, 2)
    assert m[0, 1] != m[1, 1]
    raw, info = ChainSDP(2, 2, mode="empirical_unreg").solve(m)
    assert raw is None and info["status"].startswith("unbounded")


def test_terminal_cash_is_shared_by_both_signs():
    from mmot_sos.marginals import family_a_moments

    m = ChainSDP(2, 2, 0.25)
    strategy = dict(
        w=np.zeros(m.w.size),
        Q=[[np.zeros((len(g.basis), len(g.basis))) for g in b.grams] for b in m.blocks],
    )
    fixed = certify(m, strategy, family_a_moments(2, 2), details=True)
    assert fixed["w"][m.fields["phi", 1][0][0]] == 0
    assert fixed["w"][m.fields["phi", 2][0][0]] == 1.25
    assert fixed["repair"] == 1.25
    for b in fixed["block_details"][-2:]:
        assert F(b["residual_cheb_l1"]) == F(5, 4)
        assert all(F(g["tau"]) == 0 for g in b["grams"])


def test_true_moment_price_excludes_training_tie_break():
    from mmot_sos.experiments import solve_cell
    from mmot_sos.marginals import family_a_moments

    model = ChainSDP(2, 4, tie_break=1e-4)
    witness, info = solve_cell(model, family_a_moments(2, 4))
    assert info["fit_objective"] == pytest.approx(
        info["raw_value"] + 1e-4 * info["l1"], abs=1e-12
    )
    assert info["cert_value"] == pytest.approx(
        info["raw_value"] + info["repair"], abs=1e-12
    )
    assert max(audit_violation(witness, n_random=1000, n_pgd=20).values()) <= 1e-15
