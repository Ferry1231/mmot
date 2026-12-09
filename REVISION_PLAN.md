# REVISION_PLAN.md — Experimental Revision & Baseline Audit Specification

## 0. Scope, Data Integrity & Execution Rules
- **Scope:** Experimental code, baseline implementations, verification hardening, and CSV/JSON/MD artifact generation ONLY. Do NOT edit LaTeX files under `paper/` during this phase.
- **Read-Only Sealed Archives (NEVER overwrite or delete):**
  - Keep all existing files under `results/stage0/`, `results/exp1/`, `results/exp2/`, `results/exp3/`, `results/exp4/`, `results/final_report.md`, `results/stage0_report.md`, and `results/interim_summary.md` strictly untouched.
- **New Code & Output Locations:**
  - Place new experiment drivers and standalone checkers under `scripts/revision/`.
  - Add non-breaking extensions to `mmot_sos/` (preserving 100% backward compatibility with the existing 29 passing unit tests).
  - Write all new experimental outputs strictly under `results/revision/`.
- **Compute & Resource Discipline:**
  - Enforce CPU `float64`, single-threaded BLAS per worker (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`), explicit per-process memory/timeout caps where specified, and deterministic fixed random seeds.
  - **Mandatory Early Checkpoint:** Complete **Section 1 (E0) + Section 2 (E1) + Section 3 (E2)** first, print a concise verification table, and confirm all acceptance gates pass before launching the multi-seed sweeps in **Section 4 (E3)** and **Section 5 (E4)**.

---

## 1. Experiment E0: Fair Baseline Audit & Reference Provenance on Family A

### Objectives
1. Audit and document the exact computation of existing Family A `reference`, `reference_lower` (`continuous lower`), and `reference_upper` (`continuous upper`) in `results/exp1/rates.csv`.
2. Add the missing analytical and moment-matched static baselines on Family A (`T in {2, 3, 4}`, `K in {0.0, 0.15}`, plus `T in {8, 16}` at `K = 0.0`) under clearly separated information models.

### Required Implementations
1. **Exact Rational Jensen Upper Bound (Full-Marginal Information Model):**
   - For $c(x) = |\frac{1}{T}\sum_{t=1}^T x_t - K|$, implement exact piecewise polynomial integration in `fractions.Fraction` (using integer Beta(5,5) polynomial density + exact rational Rademacher convolution + exact rational $K \in \{0, 3/20\}$) to compute
     $$U_J(\mu) := \frac{1}{T}\sum_{t=1}^T \int_{-1}^1 |x - K|\,d\mu_t(x)$$
     with zero floating-point quadrature approximation (do NOT use `scipy.quad` for certified values).
   - Output exact rational + upward-rounded decimal values and compare directly against `results/exp1/rates.csv`'s `reference_upper`.
2. **Finite-Sample Jensen Upper Bound (Raw Independent Sample Information Model):**
   - Reusing the **exact same per-seed sample draws** as `exp2` (`T in {3, 4}`, `K = 0.0`, `n in {200, 1000, 5000, 20000}`, 30 seeds, $\delta = 0.05$), compute the one-sided Hoeffding bound
     $$\widehat{U}_J := \frac{1}{nT}\sum_{t=1}^T\sum_{i=1}^n |X_t^{(i)} - K| + (1 + |K|)\sqrt{\frac{\log(1/\delta)}{2nT}}$$
     (note $|x - K| \in [0, 1 + |K|]$ on $[-1, 1]$; for $K=0$, range is $[0, 1]$ so width $= 1$). Use exact dyadic summation + outward-rounded Hoeffding slack.
3. **Moment-Only Static Univariate SOS Baseline (Same Degree-$r$ Moment Information Model):**
   - For exact moments and for finite-sample `cheb_l1_robust` / `lipschitz_w1` / `sample_split`, solve $T$ independent 1D SOS problems finding univariate degree-$r$ polynomials $p_t(x) \ge |x - K|$ on $[-1, K]$ and $[K, 1]$ minimizing $\frac{1}{T}\int p_t\,d\mu_t$ (or its robust/sample-split objective), setting $\alpha_t = p_t / T$, $h_t \equiv 0$, $V_t \equiv 0$.
   - Certify every solution through the independent rational verifier so the comparison against Chain-SOS uses **identical moment order $r$, identical statistical radius, and identical verification rigor**.
4. **Trivial Deterministic Payoff Cap:**
   - For every certified baseline across E0–E3, record both `cert_value` (uncapped) and `capped_cert_value := min(cert_value, M_payoff)` where $M_{\mathrm{payoff}} := \sup_{x \in [-1,1]^T} c(x)$ (e.g., $1 + |K|$ for Asian straddle, $b$ for capped straddle / butterfly).

### Outputs & Acceptance
- `results/revision/e0_reference_provenance.md`: verbatim code-level trace of how `reference`, `reference_lower`, `reference_upper` in `exp1` and `exp2` are constructed (explicitly distinguishing feasible primal couplings vs. discrete LP vs. analytic upper bounds).
- `results/revision/e0_familyA_baselines.csv`: exact-moment and finite-sample comparison of Exact/Sample Jensen, Moment-Only Static SOS ($r \in \{4, 6, 8, 10, 12\}$), and Chain-SOS (pulled read-only from `results/exp1` / `results/exp2`).

---

## 2. Experiment E1: Hard Dynamic Benchmarks Where Static/Jensen Fails (H1 & H2)

### Pre-Declared Instance Selection Protocol
Every newly constructed benchmark instance MUST satisfy all four pre-declared criteria before running SOS evaluations:
1. **Explicit Martingale Feasibility & Strict Interior Support:** Marginals $\mu_1, \dots, \mu_T$ are generated by an explicit martingale process supported strictly inside $[-0.95, 0.95] \subset [-1, 1]$, with non-identical successive marginals in convex order ($\mathrm{Var}(\mu_{t+1}) > \mathrm{Var}(\mu_t)$).
2. **Non-Unique Martingale Coupling:** The martingale coupling set $\mathcal{M}(\mu)$ must be genuinely non-singleton (verify by confirming $\sup_{\pi \in \mathcal{M}(\mu)} \mathbb{E}_\pi[c] > \inf_{\pi \in \mathcal{M}(\mu)} \mathbb{E}_\pi[c]$ with non-trivial spread, avoiding degenerate 2-atom unique-coupling traps).
3. **Rigorous Reference Bracket $[L, U]$:** Compute a certified/verified primal lower bound $L$ (from an explicit feasible martingale coupling or exact-feasible discrete martingale LP) and a tight upper reference $U$ (fine grid dual / primal-dual LP with explicit discretization error audit) with relative bracket width $(U - L)/L \le 1.5\%$ (report exact $[L, U]$ for every instance; never treat midpoint as exact truth).
4. **Large Static-Bound Failure Gap:** Static/Jensen upper bound $U_{\mathrm{static}}$ must exceed $U$ by at least **15% relative** (i.e., $(U_{\mathrm{static}} - U)/U \ge 0.15$), ensuring dynamic martingale hedging is mathematically indispensable.

Report ALL candidate instances tested against these criteria in `results/revision/e1_instance_screening.csv` (no cherry-picking).

### Benchmark Families to Construct & Evaluate
1. **Family H1 — High Zero-Crossing Asian Straddle ($c(x) = |s_T|$, $K=0$):**
   - Design a martingale whose paths cross $0$ with high probability across dates (unlike Family A where $X_1 \in [-0.4, 0.4]$ rarely crosses $0$).
   - **Recommended Construction:** Start from a concentrated symmetric continuous law $\mu_1$ near $0$ (e.g., scaled $\mathrm{Beta}(5,5)$ on $[-0.06, 0.06]$), followed by large symmetric martingale steps whose amplitude grows across dates (e.g., $\xi_1 \in \{\pm 0.22\}$ or 3-point symmetric step $\{-0.25, 0, +0.25\}$, $\xi_2 \in \{\pm 0.35\}$, $\xi_3 \in \{\pm 0.25\}$ for $T=4$, ensuring $\sum |\xi_t| + 0.06 \le 0.90$ and non-unique couplings). Verify via screening that $(U_J - V^*) / V^* \ge 0.15$.
   - Evaluate $T \in \{3, 4\}$ (and $T=6$ if reference bracket is tractable).
2. **Family H2 — Non-Convex Piecewise-Linear Asian Payoffs (No Jensen Static Shortcut):**
   - Implement general multi-branch terminal splitting on $s_T \in [-1, 1]$ (interior 3D chain blocks remain **100% unchanged**; only terminal block $\mathcal{B}_T$ splits into 3–4 linear sub-intervals sharing one terminal cash repair $\Delta_T = \max_m \Delta_{T,m}$):
     - **H2a (Asian Butterfly):** $c_{\mathrm{bfly}}(x) = (b - |s_T|)_+$ with $b = 0.25$ (4 terminal intervals: $[-1,-b]$, $[-b,0]$, $[0,b]$, $[b,1]$).
     - **H2b (Capped Asian Straddle):** $c_{\mathrm{cap}}(x) = \min(|s_T|, b)$ with $b = 0.25$ (same 4 terminal intervals).
   - **Recommended Marginal Law for H2:** A symmetric dispersing martingale starting away from 0 (e.g., mixture of two symmetric Beta lumps centered at $\pm 0.30$ with width $\pm 0.06$, plus symmetric martingale steps $\pm 0.15$ per period; support $\subset [-0.85, 0.85]$). Under static-only coupling (without martingale constraints), antithetic pairing drives $s_T \approx 0$ (pushing $V^*_{\mathrm{static}}$ close to $b$ for butterfly), whereas the martingale constraint prevents cross-time sign cancellation, creating a massive gap between Static-Only OT and MMOT!
   - Evaluate $T \in \{3, 4\}$.

### Exact-Moment Sweep on H1 & H2
- Run degree sweep $r \in \{4, 6, 8, 10\}$ (add $r=12$ for $T=3$ if runtime $< 5$ min/solve) for:
  - `Chain-SOS (Schmüdgen)` and `Chain-SOS (Putinar)` with $\lambda \in \{0, 10^{-5}\}$ tie-break;
  - `Static-Only Chain-SOS` ($h_t \equiv 0$, same degree $r$ and same terminal branches — isolates the exact value of dynamic martingale hedges $h_t$);
  - `Moment-Only Static Univariate SOS` (on H1);
  - `Exact Rational Jensen` (on H1) and `Trivial Constant Bound` (on H1 & H2).
- **Outputs:** `results/revision/e1_instance_screening.csv`, `results/revision/e1_hard_exact_sweep.csv`, `results/revision/e1_reference_brackets.json`.

---

## 3. Experiment E2: Chain-Bernstein Positive Control-Point LP Baseline

### Objective
Test whether SDP/SOS cones provide genuine tightness advantages over a pure linear program directly enforcing non-negativity of the tensor Bernstein control points (the sufficient condition used in Theorem 1's proof).

### Implementation (`ChainBernsteinLP`)
- Build an exact LP relaxation sharing the same Markovian chain variables $(\alpha_t, h_t, V_t)$ (parameterized in Chebyshev or Bernstein basis), where for each local block $b \in \{1, \dots, T-1, (T, m)\}$, we transform the local residual polynomial $R_b$ linearly into its tensor Bernstein control net on $\mathcal{B}_b$ and enforce every control point $\ge 0$.
- **Careful Degree Matching (Report Both Conventions):**
  1. *Theorem-matched convention:* base degree $m$ matching the Bernstein degree embedded inside $d_{\mathrm{cert}}$;
  2. *Same-polynomial-degree convention:* same polynomial decision degree $r$ for $(\alpha_t, h_t, V_t)$ with minimal-degree tensor Bernstein control net covering $R_b$ (plus an optional degree-elevated control net $+2$ to test LP tightening vs. LP size).
- Pass every `ChainBernsteinLP` solution through the exact same independent rational verifier (certifying positivity directly via exact rational Bernstein control points using the factor-1 partition-of-unity identity, with cash repair $\Delta_b = \max(0, -\min_\gamma C_\gamma[R_b])$).
- Solve with a high-precision LP solver (Clarabel LP mode or HiGHS via SciPy) and log solver status, number of LP variables/constraints, solve time, verify time, repair, and certified upper bound.

### Benchmark Matrix
- Evaluate on **Family A ($K=0$)**, **H1 ($K=0$)**, and **H2a/H2b** for $T \in \{3, 4\}$ and $r \in \{4, 6, 8, 10\}$ (exact moments + $n=5000$ Chebyshev-$\ell_1$ robust mode).
- **Output:** `results/revision/e2_bernstein_lp.csv`.

---

## 4. Experiment E3: Upgraded Finite-Sample Baselines & Fair Multi-Seed PoC Pareto

### Part A — Upgraded Statistical Learning Sweep (Adding Non-Strawman Empirical Baselines)
On **H1 ($T \in \{3, 4\}$)**, **H2a ($T \in \{3, 4\}$)**, and **Family A ($T=3$, reusing exact `exp2` seed draws where possible)**:
- Grid: $r \in \{6, 8\}$, $n \in \{200, 1000, 5000, 20000\}$, **20 paired seeds** (30 seeds on Family A if fast), $\delta = 0.05$.
- Evaluate all estimators on the **exact same sample draws per seed**:
  1. `cheb_l1_robust` (Chain-SOS)
  2. `lipschitz_w1` (Chain-SOS)
  3. `sample_split` (Chain-SOS)
  4. `chain_bernstein_lp_l1` (Chain-Bernstein LP with identical Chebyshev-$\ell_1$ robust objective)
  5. `static_only_sos_l1` (Static-only $h_t \equiv 0$ with identical Chebyshev-$\ell_1$ radius; and 1D `moment_static_sos_l1` on H1/Family A)
  6. `sample_jensen` (on convex straddle H1 & Family A, full raw samples)
  7. **`common_mean_plugin` & `convex_order_proj_plugin` (New Non-Strawman Empirical Baselines):**
     - *Common-mean shifted empirical:* shift each empirical marginal by $\bar{m} - \hat{m}_{t,1}$ so all empirical means match, then run unregularized Chain-SOS (tests whether mere mean-alignment removes unboundedness and what its true empirical coverage is without statistical slack);
     - *Convex-order projected empirical (Alfonsi–Corbetta–Jourdain style):* project empirical marginals $(\hat{\mu}_1, \dots, \hat{\mu}_T)$ into discrete convex order via 1D $W_2$ isotonic/convex-order projection (preserving support in $[-1,1]$), compute both (i) **uncertified plug-in** Chain-SOS on projected marginals (measuring actual coverage failure rate!) and (ii) **certified projected** bound adding the exact $W_1$ projection distance + DKW slack.
- **Mandatory Error Decomposition Columns:** For every finite run, log `exact_moment_r_value` (the population Chain-SOS value at the same $r$, separating **approximation floor** from **statistical increment**), `raw_value`, `stat_margin`, `repair_delta`, `cert_value`, `capped_cert_value`, `ref_lower`, `ref_upper`, `covered_ref_upper` (`0/1`), `static_l1_norm`, `deriv_norm`, `solve_seconds`, `verify_seconds`, `status`.
- Compute per-cell exact Clopper–Pearson 95% coverage intervals and paired mean/median differences across modes on matched seeds.
- **Output:** `results/revision/e3_stats_upgraded.csv` and `results/revision/e3_stats_summary.csv`.

### Part B — Fair Multi-Seed Price-of-Certification (PoC) Pareto Benchmark
On **H1**, **H2a (Butterfly)**, and **Family A ($K=0$)** at $T \in \{3, 4\}$, for both **exact marginals** and **$n = 5,000$ across 10 paired seeds** ($\delta = 0.05$):
1. **Fair Tuned Neural MOT Baseline:**
   - Sweep neural penalization weight $\lambda_{\mathrm{pen}} \in \{10, 50, 200, 1000\}$ and training iterations (e.g., 2,000 vs. 6,000 Adam steps) on exact marginals first (`results/revision/e3_neural_tuning.csv`) to find the best trade-off between raw PGD violation and spectral Lipschitz norm, then evaluate the best-tuned Neural MOT config across all 10 seeds.
   - Report raw value, PGD max violation, uncapped dyadic+spectral certified upper bound, AND `capped_cert_value = min(cert_value, M_payoff)`, plus solve and verification times.
2. **Full Method Roster (Identical Input Budgets Clearly Tagged):**
   - *Full-marginal / raw-sample baselines:* `Exact/Sample Jensen` (H1 & Family A), `Grid LP`, `Structured Entropic`, `Neural MOT (tuned)`, `Trivial Constant`.
   - *Degree-$r$ moment baselines ($r \in \{6, 8\}$):* `Chain-SOS (exact / cheb_l1 / sample_split / lipschitz_w1)`, `Chain-Bernstein LP`, `Static-Only SOS ($h=0$)`, `Moment-Only 1D Static SOS` (H1 & Family A).
3. **Metric Clarity:** Distinguish explicitly between:
   - `total_excess_bracket := [max(0, cert_value - ref_upper), cert_value - ref_lower]` (suboptimality vs. true $V^*$), and
   - `cert_overhead := cert_value - raw_value` (repair + statistical slack added on top of raw output).
   - Never label PGD as a "primal lower bound"; log it cleanly as `observed_max_pgd_violation` (and `raw_plus_pgd_violation` separately).
- **Outputs:** `results/revision/e3_neural_tuning.csv`, `results/revision/e3_poc_pareto_raw.csv`, `results/revision/e3_poc_pareto_summary.csv`.

---

## 5. Experiment E4: Fixed-Support Long-Horizon Scaling & Resource/Bit-Length Profile

### Objectives
1. Extend horizon scaling beyond $T=16$ to **$T=32$** using a martingale family whose support remains strictly inside $[-0.9, 0.9]$ for all $T$ (unlike Family A's $\pm 1/32$ steps which leave $[-1,1]$ at $T > 20$).
2. Report fixed-degree scaling AND an equal-accuracy diagnostic, plus full runtime breakdown, peak RSS, and rational witness bit-lengths.

### Protocol
1. **Fixed-Support Scaling Family (Family S):**
   - $X_1 \sim \text{scaled Beta}(5,5)$ on $[-0.35, 0.35]$ (or H1-style tight center on $[-0.10, 0.10]$), with independent symmetric Rademacher increments of amplitude $\sigma_T = 0.50 / (T - 1)$ (so $\mathrm{supp}(\mu_t) \subseteq [-0.85, 0.85]$ for every $T \ge 2$).
2. **Fixed-Degree Sweep ($r \in \{4, 6\}$, $T \in \{2, 4, 8, 16, 32\}$):**
   - Methods: `Chain-SOS (Putinar)`, `Chain-SOS (Schmüdgen)`, `Chain-Bernstein LP`, `Dense SOS` (120 s wall-clock + 8 GiB `RLIMIT_AS` isolated child cap), `Structured Entropic` (note: degree-independent, run once per $T$).
   - Measure and log per cell: `setup_seconds`, `solve_seconds`, `verify_seconds`, `total_seconds`, `peak_rss_mb`, `vars`, `max_psd`, `gram_floats`, `repair`, `status`, `witness_json_bytes`, `max_rational_bitlen`.
3. **Equal-Accuracy Probe ($T \in \{2, 4, 8\}$, Family S & H1):**
   - For target normalized certified gap thresholds (e.g., $\epsilon_{\mathrm{rel}} \in \{0.10, 0.05\}$ relative to $V^*$ or bracket upper bound), sweep $r \in \{2, 4, 6, 8, 10\}$ and record the minimum degree $r^*(T, \epsilon)$, total runtime, and memory required—providing honest empirical evidence on fixed-accuracy vs. fixed-degree horizon scaling.
- **Outputs:** `results/revision/e4_scaling_extended.csv`, `results/revision/e4_equal_accuracy.csv`.

---

## 6. Strict Verification Accounting Upgrade & Standalone Zero-Solver Witness Replay

Audit and harden `mmot_sos/certifier.py` (via a backward-compatible `strict_audit=True` mode used by all revision experiments) to close every numerical loophole:
1. **Exact Actual Cash Increment:** Record both theoretical $\Delta_b \in \mathbb{Q}_{\ge 0}$ and the actual outward-rounded float cash shift $\Delta_b^{\mathrm{act}} := \mathrm{up}(\alpha_{t,0} + \Delta_b) - \alpha_{t,0}$ (and final upward-rounded decimal discrepancy), ensuring no "ignored negligible rounding".
2. **Exact Dyadic Empirical Moments:** In finite-sample verification, interpret every binary64 sample $X_t^{(i)}$ as an exact dyadic rational `Fraction.from_float(x)` and compute $\hat{m}_{t,k} = \frac{1}{n}\sum_i T_k(X_t^{(i)})$ in exact rational arithmetic (or rigorous interval arithmetic with outward endpoints) so floating-point summation drift cannot invalidate coverage.
3. **Outward-Rounded Statistical Radii & Exact Rational Strikes:** Compute $\varepsilon_{n,\delta}^{\mathrm{cheb}}$, $\varepsilon_{n,\delta}^{W_1}$, $\tau_{\mathrm{split}}$ (including $\log$, $\sqrt{\cdot}$, and multiplications) using high-precision `decimal` with `ROUND_CEILING` (50+ digits), and represent $K$ as exact `Fraction` (e.g., `Fraction(3, 20)` for `0.15`, `Fraction(1, 4)` for `0.25`).
4. **Explicit Failure Handling:** If a solver candidate contains `NaN`/`Inf` or dyadic Cholesky fails, return an explicit `verification_failed` status (or fall back explicitly to a pure Gershgorin / trivial constant certificate marked `fallback=True`) rather than silently crashing or claiming validity.
5. **Standalone Zero-Solver Replay Checker:**
   - Write `scripts/revision/check_witness_standalone.py` using ONLY Python standard library (`json`, `fractions`, `decimal`, `math`) + optional `numpy` for adversarial PGD check (ZERO imports of Clarabel, CVXPY, or SciPy solvers).
   - Export and replay-verify 3 witnesses:
     - `results/revision/witness_h1_exact.json`
     - `results/revision/witness_h1_sample.json` (includes raw dyadic sample summary/hash + exact moment replay + outward-rounded statistical slack)
     - `results/revision/witness_h2a_exact.json` (4-branch non-convex butterfly)
   - Verify 0.0 local violation and 0.0 global path violation across 100,000 random paths + 200 multi-start PGD trajectories per witness.

---

## 7. Execution Sequence, Testing & Summary Deliverable

Execute in this strict order:
1. **Stage R1 (Verification Hardening + Unit Tests):** Implement Section 6 (`strict_audit=True` + exact rational Jensen + multi-branch terminal splitting + `ChainBernsteinLP` + `Static-Only SOS` + `convex_order_proj`). Add unit tests under `tests/test_revision_components.py` and confirm `pytest` passes 100% (all 29 existing tests + new tests).
2. **Stage R2 (Fast Core Go/No-Go — E0, E1, E2):** Run E0, E1, and E2. Generate a short checkpoint report (`results/revision/CHECKPOINT_R2.md`) verifying:
   - Exact rational Jensen matches `exp1` Family A `continuous upper`;
   - H1 and H2 pass all 4 screening gates (especially static gap $\ge 15\%$ and non-unique coupling);
   - Chain-SOS strictly beats Exact Jensen on H1 and Static-Only SOS on H1 & H2;
   - Chain-Bernstein LP vs. Chain-SOS trade-off is quantified cleanly.
3. **Stage R3 (Full E3 & E4 + Standalone Witness Replay):** Run E3 (Part A & Part B, including tuned Neural MOT and convex-order projection baseline) and E4 (up to $T=32$ + equal-accuracy probe), then run `scripts/revision/check_witness_standalone.py` on all 3 archived witnesses.
4. **Final Experimental Summary:** Write `results/revision/REVISION_SUMMARY.md` containing verbatim summary tables from all new CSVs, exact failure/status denominators, wall-clock compute logs, and confirmation that no file in `results/exp1`–`results/exp4` or `results/stage0` was modified (`git status` / mtime audit).