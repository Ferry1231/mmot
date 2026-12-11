```text
................................................................         [100%]
=============================== warnings summary ===============================
tests/test_certifier.py::test_solver_certificate[2-2-putinar]
tests/test_certifier.py::test_solver_certificate[3-4-schmudgen]
  /root/workspace/mmot/tests/test_certifier.py:14: RuntimeWarning: MOSEK unavailable. Using CLARABEL.
    raw, meta = m.solve(moments)

tests/test_certifier.py::test_policy_modes[empirical_unreg]
tests/test_certifier.py::test_policy_modes[cheb_l1_robust]
tests/test_certifier.py::test_policy_modes[lipschitz_w1]
tests/test_certifier.py::test_policy_modes[sample_split]
  /root/workspace/mmot/tests/test_certifier.py:38: RuntimeWarning: MOSEK unavailable. Using CLARABEL.
    raw, meta = m.solve(moments, 256)

tests/test_certifier.py::test_unit_interval_affine_equivalence
  /root/workspace/mmot/tests/test_certifier.py:79: RuntimeWarning: MOSEK unavailable. Using CLARABEL.
    sa, _ = a.solve(moments)

tests/test_certifier.py::test_unit_interval_affine_equivalence
  /root/workspace/mmot/tests/test_certifier.py:80: RuntimeWarning: MOSEK unavailable. Using CLARABEL.
    sb, _ = b.solve(control)

tests/test_certifier.py::test_unregularized_recession_report
  /root/workspace/mmot/tests/test_certifier.py:94: RuntimeWarning: MOSEK unavailable. Using CLARABEL.
    raw, info = ChainSDP(2, 2, mode="empirical_unreg").solve(m)

tests/test_certifier.py::test_true_moment_price_excludes_training_tie_break
  /root/workspace/mmot/mmot_sos/experiments.py:27: RuntimeWarning: MOSEK unavailable. Using CLARABEL.
    raw, info = model.solve(mom, n, delta, trace=trace)

tests/test_certifier.py::test_true_moment_price_excludes_training_tie_break
tests/test_revision_components.py::test_independent_standalone[False-butterfly]
tests/test_revision_components.py::test_independent_standalone[True-straddle]
  /usr/local/lib/python3.10/dist-packages/cvxpy/problems/problem.py:1539: UserWarning: Solution may be inaccurate. Try another solver, adjusting the solver settings, or solve with verbose=True for more information.
    warnings.warn(

tests/test_revision_components.py::test_strict_failure_and_increment
  /root/workspace/mmot/tests/test_revision_components.py:62: RuntimeWarning: MOSEK unavailable. Using CLARABEL.
    raw, _ = m.solve(mom)

tests/test_revision_components.py::test_static_models
  /root/workspace/mmot/tests/test_revision_components.py:90: RuntimeWarning: MOSEK unavailable. Using CLARABEL.
    raw, _ = m.solve(mom)

tests/test_revision_components.py::test_independent_standalone[False-butterfly]
tests/test_revision_components.py::test_independent_standalone[True-straddle]
  /root/workspace/mmot/tests/test_revision_components.py:110: RuntimeWarning: MOSEK unavailable. Using CLARABEL.
    raw, _ = m.solve(mom, 50)

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
64 passed, 17 warnings in 7.24s
```
