# GEMINI.md — ICML 2027 Paper & Proof Engineering Specification

## 1. Mission & Target Venue
- **Objective:** Produce a complete, publication-ready **ICML 2027 Theory Track** submission (`Theory` Contribution Type), including rigorous LaTeX proofs, an 8-page main text, polished vector PDF figures, full appendices, and a clean verified bibliography.
- **Working Title:** *Certifiable Path-Dependent Martingale Optimal Transport via Chain-Sparse Sum-of-Squares: Approximation, Statistical Decoupling, and Horizon Scaling*
- **Deadlines:** Abstract **Jan 14, 2027 (AoE)**; Full Paper **Jan 22, 2027 (AoE)**.
- **Page Limit:** Strictly **8 pages** for main body (excluding references, Impact Statement, AI Disclosure Statement, and Appendices).
- **Official Template Acquisition (Mandatory Step 0):**
  - Antigravity CLI MUST autonomously download and unpack the official **ICML 2027 LaTeX Author Kit** (`icml2027.sty`, `icml2027.bst`, and companion files) from `https://icml.cc/Conferences/2027/AuthorInstructions` (or the official ICML 2027 style archive linked therefrom) into `paper/`.
  - Verify that `paper/main.tex` compiles cleanly with `\usepackage{icml2027}` (anonymous submission mode by default). If `icml2027.sty` is not yet live on `icml.cc` at execution time, fetch the official `icml2026` style kit as a temporary drop-in, isolate the single `\usepackage{...}` call, and log a `TODO` banner in `paper/TEMPLATE_STATUS.md` so swapping to `icml2027.sty` takes one line.
- **Core Research Question:** How can we compute *rigorously certified*, globally valid super-hedging upper bounds for multi-period path-dependent Martingale Optimal Transport (MMOT) from either exact marginal moments or finite independent marginal samples, while simultaneously overcoming (i) the $O(r^T)$ curse of dimensionality in dense SOS hierarchies, (ii) finite-sample dual unboundedness and high-degree coefficient blow-up, and (iii) the exponential certification blow-up of black-box neural and discretization-based solvers?

---

## 2. Repository Map & Data Integrity Rules
- **Read-Only Experimental Archives (NEVER overwrite, modify, or delete raw data):**
  - Top-level reports & metadata: `README.md`, `results/final_report.md`, `results/stage0_report.md`, `results/interim_summary.md`, `results/run_metadata.json`.
  - Stage 0 mathematical gates: `results/stage0/` (P0-1 through P0-4 raw CSVs, quadrature sensitivity, Remez alternation nodes, LP diagnostics).
  - Exp 1 (Exact moments & tie-break ablation): `results/exp1/rates.csv`, `results/exp1/tiebreak_ablation.csv`, `results/exp1/witness_verification.json`.
  - Exp 2 (Independent marginal samples, complete 4,800/4,800): `results/exp2/stats.csv` (`stats.csv.bak` backup), `results/exp2/summary.csv`, `results/exp2/summary.md`, `results/exp2/empirical_order.csv`, `results/exp2/priority.csv`, `results/exp2/tail.csv`.
  - Exp 3 (Price of Certification): `results/exp3/poc_table.csv`, `results/exp3/poc_table.tex`.
  - Exp 4 (Horizon scaling): `results/exp4/scaling.csv`, `results/exp4/dense_logs/`.
  - Existing figures: `results/figures/stage0_mart.{pdf,png}`, `results/figures/stage0_transfer.{pdf,png}`, `results/figures/fig1_rates.pdf`, `results/figures/fig2_stats_decoupling.pdf`, `results/figures/fig2_stats_decoupling_T4.pdf`, `results/figures/fig3_poc.pdf`, `results/figures/fig4_scaling.pdf`.
  - Source codebase & test suite (read-only reference): `mmot_sos/`, `scripts/`, `tests/` (29 passing tests verified).
- **No Unnecessary Re-Simulation:** All experiments are **sealed**. Do NOT launch new SDP solves, Monte Carlo sweeps, or neural trainings unless explicitly instructed by the user. When citing any numerical result in text, tables, or captions, read it verbatim from `results/` CSV/JSON/MD files—never approximate from memory or fabricate numbers.
- **If touching any Python replotting/audit script:** Write new figure scripts strictly under `paper/scripts/` and output polished PDFs to `paper/figures/` without mutating `results/`. Enforce CPU `float64`, single-threaded BLAS (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`), and RSS below 2.5 GB.

---

## 3. Canonical Mathematical Model & Notation
Create a shared `paper/macros.tex` and enforce 100% notation consistency across main text, appendices, tables, and figure labels:

- **Path Space & Marginals:** Horizon $T \ge 2$, compact state interval $\mathcal{I} := [-1, 1]$, path box $\mathcal{X} := [-1, 1]^T$, coordinates $x = (x_1, \dots, x_T) \in \mathcal{X}$. Known or sampled univariate marginals $\mu = (\mu_1, \dots, \mu_T) \in \mathcal{P}([-1,1])^T$ in convex order ($\mu_1 \preceq_{\mathrm{cx}} \cdots \preceq_{\mathrm{cx}} \mu_T$), with martingale coupling set $\mathcal{M}(\mu)$.
- **Path-Dependent Payoff & Markovian State:** Payoff $c : [-1,1]^T \to \mathbb{R}$ expressible via a low-dimensional Markovian running state (primary benchmark: Asian call $c(x) = (\frac{1}{T}\sum_{t=1}^T x_t - K)_+$ with strike $K \in \{0, 0.15\}$ and running-sum state $s_t = \sum_{u=1}^t x_u$, with piecewise-linear terminal splitting). Primal MMOT value:
  $$V^*(\mu) := \sup_{\pi \in \mathcal{M}(\mu)} \mathbb{E}_\pi[c(X_1, \dots, X_T)].$$
- **Chain-Sparse Semi-Infinite Dual:** Static univariate polynomials $\alpha_t(x_t) = \sum_{k=0}^r \alpha_{t,k} T_k(x_t)$ (Chebyshev basis $T_k$ on $[-1,1]$), dynamic martingale hedges $h_t(x_t, s_t)$, and continuation value polynomials $V_t(x_t, s_t)$ shared only between adjacent dates (temporal bandwidth 1). Local nonnegativity is certified via Putinar ($\Sigma_r^{\mathrm{Put}}$) or Schmüdgen ($\Sigma_r^{\mathrm{Schm}}$) SOS cones on low-dimensional local transition boxes, with local certificate degree capped at the next even integer $\ge r$.
- **Exact-Moment Support Geometry:** In Exp 1 Family A, initial support radius is $0.4$ and date-$t$ support radius is $0.4 + (t-1)/32 \subset [-1,1]$ (strictly interior to the certified box $[-1,1]$, explaining support-exterior near-null-space directions under unpenalized exact moments).
- **Independent Marginal Sampling & Estimators (Exp 2):** At each date $t \in \{1,\dots,T\}$, observe $n$ i.i.d. draws $\{X_t^{(i)}\}_{i=1}^n \sim \mu_t$, independent across dates, with confidence parameter $\delta \in (0,1)$ ($\delta = 0.05$). Define empirical Chebyshev moments $\hat{m}_{t,k} = \frac{1}{n}\sum_{i=1}^n T_k(X_t^{(i)})$ and nonconstant static $\ell_1$-norm $\|\alpha_{t,1:r}\|_1 := \sum_{k=1}^r |\alpha_{t,k}|$ (constant term $\alpha_{t,0}$ unpenalized). Four estimators:
  1. `empirical_unreg`: unregularized empirical-moment Chain-SOS dual.
  2. `cheb_l1_robust`: Chebyshev $\ell_\infty$-moment uncertainty ball yielding nonconstant static $\ell_1$ regularization $\varepsilon_{n,\delta} \sum_{t=1}^T \|\alpha_{t,1:r}\|_1$.
  3. `lipschitz_w1`: DKW-$W_1$ ambiguity ball yielding derivative-norm (Lipschitz) regularization.
  4. `sample_split`: non-overlapping 50/50 split; fits a robust $\ell_1$-penalized Chain-SOS policy on the training half (no convex-order projection), certifies/repairs pathwise, prices on held-out moments, and adds the cross-period independent Hoeffding slack $\sqrt{\frac{\log(1/\delta)}{2 n_{\mathrm{eval}}} \sum_{t=1}^T (2 \|\alpha_{t,1:r}\|_1)^2}$.
- **Certify-First Post-Hoc Verification & Price of Certification (PoC):** Every candidate dual strategy is passed through an independent post-hoc certifier (`certifier.certify`) using exact rational/high-precision coefficient residuals, Gram minimum-eigenvalue shifts, and explicit local cash additions $\Delta_{\mathrm{rep}} \ge 0$ to yield a mathematically guaranteed upper bound $V_{\mathrm{cert}} \ge V^*(\mu)$ (deterministically for exact moments; with probability $\ge 1-\delta$ for finite samples). Define $\mathrm{PoC} := V_{\mathrm{cert}} - V^*(\mu)$.

---

## 4. Four-Layer Theorem Blueprint & Mandatory Proof Engine

### Layer 1: Algebraic Foundations & Certify-First Duality
1. **Proposition 1 (Chain-Sparse Martingale Duality & Soundness of Post-Hoc Repair):**
   - Prove weak duality for the chain-coupled dynamic programming decomposition: if local transition residuals $R_t \ge 0$ on each local box and terminal split blocks dominate $c(x)$, then $\sum_{t=1}^T \int \alpha_t\,d\mu_t \ge V^*(\mu)$.
   - Prove that independent post-hoc verification (exact rational polynomial residual bounding + PSD Gram shift + additive local cash repair $\Delta_{\mathrm{rep}}$) produces a 100% sound global super-hedging certificate over the full continuous box $[-1,1]^T$, **even when the interior-point SDP solver terminates with `optimal_inaccurate`**.
2. **Lemma 1 (Signed-Tensor SOS Dominance Identities — Stage 0 P0-1):**
   - Prove symbolically via coordinate-product induction:
     - **Chebyshev dominance:** weighting $1 \pm T_\alpha$ by $|c_\alpha|$ bounds any degree-$r$ multivariate polynomial $p(x) = \sum_\alpha c_\alpha T_\alpha(x)$ into the SOS cone with margin $\sum_\alpha |c_\alpha|$.
     - **Factor-1 zero-loss Bernstein dominance:** weighting multivariate Bernstein basis polynomials $b_\alpha$ by $\max_\gamma |c_\gamma| - c_\alpha$ certifies global nonnegativity on the box with **exact factor 1** (zero coefficient-to-SOS inflation).

### Layer 2: Quantitative Approximation Rates & Minimax Moment Lower Bound (Theorem A)
3. **Theorem 1 (Direct Chain-SOS Approximation Rates):**
   - **Part (a) — $C^{1,1}$ Smooth Value/Payoff Regime ($O(r^{-1})$):** Using multivariate Bernstein approximation on each local chain block combined with Lemma 1 (exact factor-1 Bernstein dominance), prove that when the optimal dual value/payoff functions admit $C^{1,1}$ regularity on the box, the certified Chain-SOS gap decays at the sharp first-order rate $V_r^{\mathrm{cert}}(\mu) - V^*(\mu) = O(r^{-1})$ (explicitly tracking horizon dependence via the chain telescoping sum).
   - **Part (b) — General Lipschitz / Kinked Payoffs ($O(r^{-1/2})$):** For general $L$-Lipschitz payoffs (including kinked Asian calls $( \frac{1}{T}\sum x_t - K )_+$) without assuming $C^{1,1}$ value functions, smooth the payoff/value functions via mollification at scale $\varepsilon > 0$ (introducing $O(\varepsilon)$ uniform bias and $O(\varepsilon^{-1})$ $C^{1,1}$ seminorm), apply Part (a) to get $O(\varepsilon + \varepsilon^{-1} r^{-1})$, and optimize $\varepsilon \asymp r^{-1/2}$ to prove a **fully rigorous $O(r^{-1/2})$** certified upper bound.
   - *Mandatory Honesty Remark (Guided by Stage 0 P0-2/P0-3):* State clearly that Stage 0 probes confirm first-order decay (`0.909`, `0.990`) for Bernstein $C^{1,1}$ transfers while showing that neither Jackson nor Bernstein passes a general first-order coefficient-margin gate on arbitrary Lipschitz kinks (Bernstein `0.472 / 0.262`, Jackson `0.342 / 0.524`). Thus $O(r^{-1/2})$ is the honest rigorous worst-case bound under global Lipschitzness, while Exp 1 Family A empirically achieves $\sim r^{-1}$ on Asian calls—leaving sharp kink-localized SOS approximation rates as a clean open problem.
4. **Theorem 2 (Information-Theoretic $\Omega(r^{-1})$ Moment-Separation Lower Bound — Stage 0 P0-4 & Exp 1 Family B):**
   - Construct explicit pairs of strictly convex-ordered marginal sequences $(\mu^{+(r)}, \mu^{-(r)})$ on $[-1,1]^T$ (via Remez alternation nodes for the call kink, exact rational signed masses annihilating all powers $0,\dots,r$, scaling $\rho = 0.75$, and common independent Rademacher increment $\rho/(16r)$ at each transition) such that:
     1. $\mu^{+(r)}$ and $\mu^{-(r)}$ share **identical** marginal moments up to degree $r$,
     2. Both sequences are strictly in convex order,
     3. $|V^*(\mu^{+(r)}) - V^*(\mu^{-(r)})| \ge c_0 r^{-1}$ (numerically $r \times \text{gap} \to 0.396$).
   - Conclude that **no estimator or relaxation using only degree-$r$ marginal moments can achieve a uniform rate faster than $\Omega(r^{-1})$**, establishing minimax optimality of the $r^{-1}$ barrier.

### Layer 3: Finite-Sample Certification & Degree Decoupling (Theorem B)
5. **Proposition 2 (Structural Dual Unboundedness Under Unregularized Empirical Moments):**
   - Prove that whenever empirical marginal means differ across consecutive dates ($\hat{m}_{t,1} \neq \hat{m}_{t+1,1}$, which occurs almost surely for continuous marginals), empirical convex order fails and the unregularized Chain-SOS dual admits an explicit cash-neutral linear recession ray ($\alpha_1 \leftarrow \alpha_1 + c x$, $V_2 \leftarrow V_2 + c x$, $\alpha_2 \leftarrow \alpha_2 - c x$, $h_1 \leftarrow h_1 + c$) that preserves all local pathwise residuals identically while driving the empirical objective to $-\infty$.
6. **Theorem 3 (Degree-Decoupled Finite-Sample Certified Excess Risk):**
   - Under independent marginal sampling ($n$ samples per date, confidence $1-\delta$):
     - **`cheb_l1_robust`:** Using Hoeffding's inequality over the $Tr$ nonconstant Chebyshev moments ($|T_k(x)| \le 1$) with radius $\varepsilon_{n,\delta} = \sqrt{\frac{2\log(2Tr/\delta)}{n}}$ (or exact sub-Gaussian constant matching the codebase—verify exact formula in `mmot_sos/` before writing!), prove that with probability $\ge 1-\delta$:
       $$V^*(\mu) \;\le\; \widehat{V}_{r,n}^{\mathrm{cert}} \;\le\; \inf_{(\alpha,h,V) \in \mathcal{D}_r} \Bigg\{ \sum_{t=1}^T \int \alpha_t\,d\mu_t + 2 \varepsilon_{n,\delta} \sum_{t=1}^T \|\alpha_{t,1:r}\|_1 \Bigg\} + \Delta_{\mathrm{rep}}.$$
       Highlight **degree decoupling**: the statistical penalty depends on $r$ only logarithmically ($\sqrt{\log(Tr/\delta)}$) and scales with the intrinsic static complexity $\sum_t \|\alpha_{t,1:r}\|_1$, NOT the polynomial degree $r$ or Gram matrix dimension $O(r^6)$.
     - **`lipschitz_w1`:** Prove the parallel DKW-$W_1$ certified bound controlled by global derivative norm $\sum_t \|\alpha_t'\|_\infty$ (zero $\log r$ factor, larger constant).
     - **`sample_split`:** Prove that conditioning on the training half yields a single fixed feasible policy $(\hat{\alpha}, \hat{h}, \hat{V})$; evaluating on the independent held-out half ($n_{\mathrm{eval}} = \lfloor n/2 \rfloor$) with bounded range $2\|\hat{\alpha}_{t,1:r}\|_1$ per independent date gives exact $1-\delta$ coverage via the cross-period $\ell_2$-aggregated Hoeffding slack $\sqrt{\frac{\log(1/\delta)}{2 n_{\mathrm{eval}}} \sum_{t=1}^T (2\|\hat{\alpha}_{t,1:r}\|_1)^2}$—eliminating both the $\sqrt{\log(Tr)}$ union-bound factor and paying $\ell_2$ rather than $\ell_1$ across independent dates.
   - **Dual Well-Posedness Insight:** Prove/explain why the nonconstant $\ell_1$ penalty plays a triple role: (i) finite-sample concentration, (ii) coercivity that kills the Proposition 2 linear recession ray, and (iii) suppression of support-exterior near-null-space blow-up (validated by Exp 1 tie-break ablation).
7. **Proposition 3 (Fixed-Horizon $\Omega(n^{-1/2})$ Le Cam Lower Bound):**
   - Formalize the sign-preserving two-component martingale family documented in `README.md#mathematical-scope` to establish a matching $\Omega(n^{-1/2})$ minimax statistical lower bound under independent marginal sampling.

### Layer 4: Chain-Sparse Complexity & Linear Horizon Scaling (Theorem C)
8. **Theorem 4 (Linear-in-Horizon SDP Size & Per-Iteration Complexity):**
   - Analyze the correlative sparsity graph of the chain-coupled dual: value polynomials $V_t(x_t, s_t)$ link only dates $t$ and $t+1$, yielding a chordal/tree-structured Schur complement with temporal bandwidth 1.
   - Prove that each interior date adds a fixed $O(r^6)$ independent Gram entries and keeps the maximum PSD block size $O(r^3)$ **strictly independent of $T$** (`10×10` at $r=4$, `20×20` at $r=6$), reducing total SDP memory and per-iteration interior-point cost from exponential $O(\binom{T+r}{r}^\omega)$ in dense pathwise SOS to **strictly linear $O(T)$** in horizon $T$, while post-hoc verification runs in $O(T)$ time (`< 0.08s` at $T=16, r=6$).

---

## 5. Mathematical & Empirical Red Lines (STRICTLY FORBIDDEN)
Never introduce any of the following overclaims or technical errors:
1. **NO unproved $O(r^{-1})$ claim for general Lipschitz / kinked payoffs:** Stage 0 explicitly showed neither Jackson nor Bernstein passes a general first-order kinked-payoff gate. Prove $O(r^{-1})$ strictly for $C^{1,1}$ (Bernstein track) and $O(r^{-1/2})$ for general Lipschitz (mollification + Bernstein), while reporting empirical $\sim r^{-1}$ rates on Exp 1 Family A honestly.
2. **NO claiming uniform boundedness of unregularized exact-moment optimizers:** Exp 1 exact-moment Family A hit a maximum nonconstant static $\ell_1$ norm of `61,777.9`. Explicitly attribute this to the support-exterior near-null-space ($0.4 + (t-1)/32 \subset [-1,1]$), and state clearly that finite-$r$ sweeps test Theorem B empirically without proving uniform regularity as $r \to \infty$.
3. **NO hiding the independent-marginal assumption in `sample_split`:** The cross-period $\ell_2$ Hoeffding term $\sqrt{\frac{\log(1/\delta)}{2 n_{\mathrm{eval}}} \sum_t (2\|\alpha_{t,1:r}\|_1)^2}$ strictly relies on independent marginal samples across dates (standard when marginals come from separate option maturities/cross-sections). Briefly note in a remark that jointly sampled trajectories simply replace $\ell_2$ by $\ell_1$ path range.
4. **NO claiming `sample_split` uses convex-order projection:** Audit confirmed `sample_split` uses robust $\ell_1$-penalized Chain-SOS fitting on its training half (no convex-order projection), then certifies on the held-out half.
5. **NO conflating solver `optimal_inaccurate` with certificate failure:** Clarabel (MOSEK unavailable) returned `optimal_inaccurate` on 39/144 exact-moment cells in Exp 1, on some `r=4` and small-$n$ `r=12` cells in Exp 2, and on 15/28 Chain-SOS cells in Exp 4. Report these counts transparently and emphasize that independent post-hoc verification + local cash repair (`1e-8` to `3.5e-3`) guarantees 100% mathematical validity regardless of solver status.
6. **NO claiming 30/30 empirical coverage proves 100% population coverage:** Explicitly mention both the theoretical $1-\delta = 0.95$ guarantee and the two-sided exact 95% binomial lower endpoint of `0.884` for 30/30 trials.
7. **NO misinterpreting Putinar vs. Schmüdgen ordering on repaired prices:** Mathematical cone inclusion ($V^{\mathrm{Schm}} \le V^{\mathrm{Put}}$) applies to *exact* cone optima; independently repaired feasible objectives differed by `[-0.001079, 0.00213]` due to solver/repair tolerances. State this cleanly.
8. **NO misreading $D_2/D_4$ flips in Exp 1 Family A:** At $K=0$, $D_2/D_4 \in [0.085, 0.090]$, whereas at $K=0.15$, $D_2/D_4 \in [9.94, 10.96]$. Explain via kink location & Chebyshev parity effects rather than calling it anomalous.
9. **NO strawman framing of Neural MOT in Exp 3:** Explain clearly that Neural MOT's negative raw prices (`-0.02` to `-0.09`) stem from uncertified path violations (`0.15–0.30`), and that the structural bottleneck of full-box dyadic + spectral-norm certification (`1.045` at $T=3$, `3.152` at $T=4$) is its exponential dimension/Lipschitz blow-up in $T$—not merely un-tuned training penalties.
10. **NO contradicting `mmot_sos/` formulas:** Before writing any constant in Theorem 3 (`cheb_l1_robust`, `lipschitz_w1`, `sample_split` radii) or Proposition 3 (Le Cam construction), inspect `mmot_sos/` and `README.md` directly so paper equations match the verified implementation 1-to-1.

---

## 6. Key Literature & Precise Positioning
Ensure accurate BibTeX entries and sharp differentiation in Related Work:
- **Martingale Optimal Transport & Model-Free Finance:** Beiglböck, Henry-Labordère & Penkner (Finance & Stochastics 2013); Galichon, Henry-Labordère & Touzi (AoAP 2014); Dolinsky & Soner (PTRF 2014); Acciaio, Beiglböck, Penkner & Schachermayer (Math. Finance 2016); Beiglböck, Nutz & Touzi (AoP 2017); Henry-Labordère & Touzi (2016).
- **Computational MMOT (Discretization, Entropic, Neural):** Guo & Obłój (SIOPT 2019: LP discretization & stability); Alfonsi, Corbetta & Jourdain (2019: convex-order sampling/projection); De March (2018); Henry-Labordère (2019); Eckstein, Guo, Lim & Obłój (SIAM J. Finan. Math. 2021: neural penalization for MOT); Eckstein, Kupper & Pohl (2020); Neufeld & Sester (2021, 2023). Differentiate sharply: prior solvers yield *uncertified* approximations with non-trivial continuous path violations (`0.56–38.7` in Exp 3) or exponential certification overhead.
- **Polynomial Optimization, SOS Hierarchies & Quantitative Rates:** Lasserre (SIOPT 2001, 2009); Putinar (1993); Schmüdgen (1991); Parrilo (2003); Waki, Kim, Kojima & Muramatsu (SIOPT 2006: correlative sparsity); Wang, Magron & Lasserre (SIOPT 2021: chordal/term sparsity); Slot & Laurent (Math. Program. 2022, 2023: quantitative convergence rates for Lasserre hierarchies via Bernstein/Jackson kernels); Baldi & Mourrain (2023); Bach & Rudi (2023: SOS in statistical learning).
- **Certified Rational/Verified SOS & Statistical DRO:** Peyrl & Parrilo (2008); Magron & Safey El Din (2018, 2021: exact SOS certification); Mohajerin Esfahani & Kuhn (Math. Program. 2018: Wasserstein DRO); Blanchet & Murthy (MOR 2019); Backhoff-Veraguas, Bartl, Beiglböck & Eder (2020: adapted/MOT stability); Wiesel (2023).

---

## 7. Paper Layout, LaTeX & Figure Beautification Standards

### 8-Page Main Body Allocation (`paper/main.tex`)
1. **Abstract & Sec 1: Introduction + Related Work** (~1.25 pages) — Open with why model-free super-hedging in path-dependent MMOT demands *globally certified* upper bounds (not grid/neural approximations that fail off-grid PGD), state the three barriers (dense SOS $O(r^T)$ blow-up, unregularized empirical unboundedness/coefficient explosion, black-box certification blow-up), and summarize our four-layer contribution.
2. **Sec 2: Problem Formulation & Chain-Sparse SOS Duality** (~1.00 page) — Path-dependent MMOT, Markovian running-state chain decomposition, Putinar/Schmüdgen local cones, and the certify-first post-hoc repair architecture (Proposition 1).
3. **Sec 3: Quantitative Approximation & Information-Theoretic Limits** (~1.25 pages) — Lemma 1 (Chebyshev & factor-1 Bernstein dominance), Theorem 1 ($O(r^{-1})$ for $C^{1,1}$ and rigorous $O(r^{-1/2})$ for general Lipschitz), Theorem 2 ($\Omega(r^{-1})$ moment-separation lower bound via Remez/Rademacher construction), and transparent Stage 0 gate remark.
4. **Sec 4: Finite-Sample Certification, Degree Decoupling & $O(T)$ Scaling** (~1.75 pages) — Proposition 2 (empirical unboundedness recession ray), Theorem 3 (degree-decoupled excess risk for `cheb_l1_robust`, `lipschitz_w1`, `sample_split` + triple role of $\ell_1$ regularization), Proposition 3 ($\Omega(n^{-1/2})$ Le Cam lower bound), and Theorem 4 ($O(T \cdot r^6)$ chain-sparse complexity).
5. **Sec 5: Numerical Experiments** (~2.25 pages) — Concise, quantitative presentation of all 4 sealed experiments using exact numbers from `results/`:
   - *Exp 1 (Approximation, Family B Tightness & Tie-Break Ablation):* Fig 1 + compact ablation mini-table (`lambda in {0, 1e-5, 1e-4}` showing `25,290 -> 4.52` $\ell_1$ collapse & `4/4` strict monotonicity).
   - *Exp 2 (Statistical Learning & Degree Decoupling — 4,800/4,800):* Fig 2 (`T=3`, referencing `T=4` in appendix) showing 100% coverage vs 0% unregularized, 24/24 nonincreasing curves across $r$, bounded $\ell_1(12)/\ell_1(4) \in [0.75, 1.10]$, and `sample_split < cheb_l1_robust < lipschitz_w1`.
   - *Exp 3 (Price of Certification):* Main comparison table + Fig 3 showing `0.0094–0.0095` exact SOS PoC (99–323× tighter than certified Neural MOT) and `0.050–0.051` finite-sample PoC (24–72× tighter), alongside massive PGD violations for Grid LP and Entropic.
   - *Exp 4 (Horizon Scaling to $T=16$):* Fig 4 demonstrating constant max PSD block (`10×10` / `20×20`), exact linear Gram growth, `3.93–5.06s` solve + `< 0.08s` verify at $T=16, r=6$ vs. Dense SOS timeouts/OOM from $T=6$.
6. **Sec 6: Conclusion, Limitations & Open Problems** (~0.50 pages) — Recap, honest limitations (fixed Markovian state dimension, independent marginal sampling for $\ell_2$ sample-split, $O(r^6)$ interior scaling making $r \in \{6,8\}$ the practical Pareto sweet spot vs. $r=12$), and the open problem of direct $O(r^{-1})$ SOS rates for kinked payoffs.
7. **Unnumbered Required Statements (Outside 8-Page Limit):** Impact Statement, AI Disclosure Statement (ICML 2027 mandatory disclosure of AI assistance in proof auditing, code/verification engineering, and editing), References.

### Appendix Organization (`paper/appendix.tex`)
- **Appendix A:** Complete Notation Table, Proof of Proposition 1 (Chain Duality & Soundness of Post-Hoc Rational/Gram Repair), and Exact Witness Verification Protocol (`witness_verification.json`).
- **Appendix B:** Full Proof of Lemma 1 (Symbolic Chebyshev & Factor-1 Bernstein Dominance) and Stage 0 Mathematical Gate Diagnostics (`stage0_report.md`, `stage0_mart.pdf`, `stage0_transfer.pdf`).
- **Appendix C:** Full Proofs of Theorem 1 ($C^{1,1}$ $O(r^{-1})$ & Lipschitz $O(r^{-1/2})$) and Theorem 2 ($\Omega(r^{-1})$ Remez/Rademacher Moment-Separation Lower Bound).
- **Appendix D:** Full Proofs of Proposition 2 (Empirical Recession Ray), Theorem 3 (Degree-Decoupled Finite-Sample Bounds for All Three Robust Modes), and Proposition 3 ($\Omega(n^{-1/2})$ Le Cam Lower Bound).
- **Appendix E:** Full Proof of Theorem 4 ($O(T \cdot r^6)$ Chain-Sparse Schur Bandwidth-1 Complexity & Gram Count Formulas).
- **Appendix F:** Complete Experimental Tables & Diagnostics — Exp 1 full Family A/B rates & all 60 tie-break ablation rows; Exp 2 full $T=3,4$ 4,800-run summary (`fig2_stats_decoupling_T4.pdf`), solver status breakdown, and $r=12$ compute profile (`183h` vs `13h`, `0.41s` verify); Exp 3 full PoC table & Neural MOT dyadic/spectral certification details; Exp 4 complete scaling table & dense exit logs.

### Publication-Grade Figure Beautification (`paper/scripts/make_icml_figs.py`)
When polishing `fig1`–`fig4` (plus appendix `stage0` & `T=4` figures) for ICML two-column LaTeX:
- **Source of Truth:** Read strictly from `results/` CSV files (`exp1/rates.csv`, `exp2/summary.csv`, `exp3/poc_table.csv`, `exp4/scaling.csv`, `stage0/*.csv`). Never alter numerical values or overwrite `results/figures/`.
- **ICML Dimensions & Typography:** Match ICML column widths (`3.25 in` single-column, `6.75 in` full-width); `pdf.fonttype = 42` & `ps.fonttype = 42`; crisp serif/Computer Modern-compatible typography (`8–9 pt` tick/legend text, `9–10 pt` axis titles—never microscopic); consistent LaTeX math labels (`$r$`, `$T$`, `$\Vert{}\alpha_{1:r}\Vert{}_1$`, `$\mathrm{PoC}$`).
- **Visual Clarity:** Colorblind-safe Okabe–Ito / muted academic palette; distinct line styles + markers so all curves remain distinguishable in grayscale; subtle gridlines (`alpha=0.25`); clean 90% CI error bars/bands where applicable; zero overlapping legends/annotations; tight bounding boxes (`bbox_inches="tight"`, `pad_inches=0.02`).

---

## 8. Execution Protocol for Antigravity CLI
Execute work strictly in this dependency order:
1. **Step 0 — Fetch Official ICML 2027 Template & Scaffold `paper/`:**
   - Download and unpack the official ICML 2027 LaTeX style files from `icml.cc` into `paper/`.
   - Create `paper/macros.tex`, `paper/refs.bib`, `paper/main.tex`, modular `paper/sections/*.tex`, and `paper/appendix/*.tex`. Verify a minimal skeleton compiles cleanly with `latexmk -pdf`.
2. **Step 1 — Read-Only Metrics & Code Audit:**
   - Inspect `mmot_sos/` (exact penalty/radius formulas in `ChainSDP` and `certifier.certify`), `README.md` (Le Cam construction), and all CSV/JSON/MD reports under `results/` (`final_report.md`, `stage0_report.md`, `interim_summary.md`, `exp1/tiebreak_ablation.csv`, `exp2/summary.csv`, `exp3/poc_table.csv`, `exp4/scaling.csv`, `exp1/witness_verification.json`).
   - Save a verified internal summary (`paper/METRICS_LEDGER.md`) so every constant and table entry in the paper is traced verbatim to disk.
3. **Step 2 — Proof-First Verification (Mandatory):**
   - Draft complete, line-by-line rigorous proofs in Appendices A–E first. Self-audit every inequality for:
     - exact support scaling on $[-1,1]$ vs. $0.4 + (t-1)/32$ and running-sum box bounds,
     - zero gaps in factor-1 Bernstein dominance and mollification curvature tracking in Theorem 1,
     - exact convex-order preservation and moment annihilation in Theorem 2,
     - exact concentration constants (factor of 2 for Chebyshev range $[-1,1]$, independence across dates in `sample_split`, exact match with `mmot_sos/`),
     - exact $O(T \cdot r^6)$ Gram entry counting matching Exp 4's exact integers (`99, 269, 609, 1289` and `291, 1041, 2541, 5541`).
   - Do NOT write hand-wavy "it is straightforward to verify" steps.
4. **Step 3 — Draft Main Body Sections 2–4:**
   - Distill verified theorem statements, assumptions, and proof insights tightly into the 8-page budget.
5. **Step 4 — Beautify Figures & Draft Section 5 + Appendix F:**
   - Write `paper/scripts/make_icml_figs.py` to regenerate publication-grade ICML two-column vector PDFs in `paper/figures/` strictly from `results/` CSVs; inspect rendered PDFs visually (convert pages to PNG if needed to verify zero clipping/overlap); write Section 5 and Appendix F with verbatim metrics.
6. **Step 5 — Finalize Abstract, Introduction, Conclusion, Required Statements & Full Build Audit:**
   - Polish narrative cohesion so the certify-first storyline, honest Stage 0 boundary, and PoC dominance shine; compile with `latexmk -pdf` and verify:
     - zero LaTeX errors and zero undefined references/citations (`??`),
     - main text ends **strictly within 8 pages** (before Impact Statement / AI Disclosure / References),
     - minimal/zero overfull `\hbox` warnings and crisp vector figure rendering.