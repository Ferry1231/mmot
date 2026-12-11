# PAPER_REVISION.md — ICML 2027 Full Manuscript Revision Specification (For Antigravity CLI)

## 0. Mission, Scope & Hard Integrity Constraints
- **Objective:** Upgrade the existing manuscript under `paper/` from its initial draft (`main (2).pdf`) into a publication-ready **ICML 2027 Theory Track** submission (strictly **8 pages** main body, excluding Impact Statement, AI Disclosure Statement, References, and Appendices), integrating ALL new experimental evidence from `results/revision/` (commit `4955f3d`) and fixing every theoretical, bibliographic, figure, and layout defect identified in internal review.
- **Strict Read-Only Data Rule:**
  - NEVER run new heavy SDP/MC/neural experiments, and NEVER modify or delete any file under `results/` (neither the 60 sealed original files nor the newly completed `results/revision/` archives).
  - ONLY edit files under `paper/` (LaTeX sources, `macros.tex`, `refs.bib`, `paper/scripts/make_icml_figs.py`, `paper/figures/*.pdf`, and audit markdowns under `paper/`).
  - If running Python figure-generation scripts, enforce CPU `float64` and single-threaded BLAS (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`).
- **Zero-Fabrication Rule:** Every single number, coverage count, runtime, bit-length, and ratio cited in prose, tables, or figure annotations MUST be read verbatim from `results/revision/REVISION_SUMMARY.md`, `results/revision/*.csv`, `results/final_report.md`, `results/stage0_report.md`, and `results/exp*/*.csv`.
- **Template Compliance:** Keep official ICML 2027 anonymous review formatting (line numbers enabled, standard margins, font size, and column widths). Do NOT shrink global font size, alter margins, use `\resizebox{\columnwidth}{!}` to crush tables into unreadable print, or apply negative `\vspace` hacks.

---

## Phase 1: Read-Only Data Ingestion & Verified Metrics Ledger (Mandatory First Step)
Before editing any `.tex` file:
1. Read `results/revision/REVISION_SUMMARY.md` in full, alongside all CSV/JSON/MD files under `results/revision/` (`e0_*`, `e1_*`, `e2_*`, `e3_*`, `e4_*`, `witness_*.json`) and `results/final_report.md` / `results/stage0_report.md`.
2. Inspect `mmot_sos/` for exact statistical radius formulas (`cheb_l1_robust`, `lipschitz_w1`, `sample_split`, `convex_order_proj`, `strict_audit=True` rounding rules) and `ChainBernsteinLP` degree conventions.
3. Write `paper/METRICS_LEDGER_V2.md` recording:
   - Exact numbers for E0 (Family A exact rational Jensen vs 1D static SOS vs Chain-SOS), E1 (H1, H1-cont, H2a, H2b exact $L=U$ / brackets, static gaps, dynamic SOS bounds, `lambda=1e-5` ablation), E2 (96-0-0 Bernstein LP vs SOS ratios & timings), E3 (11,360 finite-sample rows: coverage, Clopper–Pearson CIs, `common_mean_plugin`, `convex_order_proj_plugin` uncertified vs certified, error floor vs statistical increment; 1,398 PoC Pareto rows: tuned Neural MOT uncapped & payoff-capped, 10-seed medians/IQRs), E4 (`T=32` scaling, Dense SOS timeouts/OOM, peak RSS, rational bit-lengths, equal-accuracy probe), and the 4 standalone zero-solver witness replay audits.
   - Explicitly note the smoothness property of `Beta(5,5)` on compact support: zero-extended outside its support it is **globally $C^3$** ($C^{3,1}$, $C^\infty$ on the interior of its support; 4th derivative jumps at support endpoints — NEVER claim global $C^4$).

---

## Phase 2: Theoretical Proof Upgrades & Mathematical Rigor Fixes (`paper/appendix/` & `paper/sections/`)
Update all proofs in Appendices A–E FIRST, then synchronize main-text theorem statements:

1. **NEW Corollary (End-to-End Degree-Decoupled Risk via Bernstein–Parseval):**
   - Place right after Theorem 3 (full proof in Appendix D.2/D.3).
   - Prove rigorously that for Theorem 1's degree-$m$ Bernstein static potential $\tilde{\alpha}_t(x) = B_m[\hat{\alpha}_t^*]((1+x)/2)$ of an $L_{\alpha,t}$-Lipschitz $\alpha_t^*$ on $[-1,1]$:
     - **Exact Derivative Bound:** By the Bernstein derivative formula, $\tilde{\alpha}_t'(x) = \frac{m}{2}\sum_{k=0}^{m-1}(\hat{\alpha}_t^*(\frac{k+1}{m}) - \hat{\alpha}_t^*(\frac{k}{m})) b_{m-1,k}(\frac{1+x}{2})$ has control points in $[-L_{\alpha,t}, L_{\alpha,t}]$. By Lemma 1(ii), $L_{\alpha,t} \pm \tilde{\alpha}_t' \in \Sigma_{2\lceil(m-1)/2\rceil}^{\mathrm{Put}}([-1,1]) \subseteq \Sigma_{d_{\mathrm{cert}}}^{\mathrm{Put}}([-1,1])$, satisfying the `Lipschitz-W1` SOS derivative constraint with **exact constant $L_t = L_{\alpha,t}$**.
     - **Explicit Degree-Independent $\ell_1$ Bound:** Let $g(\theta) := \tilde{\alpha}_t(\cos\theta) = \sum_{j=0}^m a_j \cos(j\theta)$. Then $g'(\theta) = -\sin\theta\,\tilde{\alpha}_t'(\cos\theta) = -\sum_{j=1}^m j a_j \sin(j\theta)$. By Parseval's identity on $[0,\pi]$, $\frac{\pi}{2}\sum_{j=1}^m j^2 a_j^2 = \int_0^\pi |g'(\theta)|^2\,d\theta \le L_{\alpha,t}^2 \int_0^\pi \sin^2\theta\,d\theta = \frac{\pi}{2}L_{\alpha,t}^2$. Cauchy–Schwarz gives:
       $$\|\tilde{\alpha}_{t,1:m}\|_1 = \sum_{j=1}^m |a_j| \le \Big(\sum_{j=1}^m \frac{1}{j^2}\Big)^{1/2}\Big(\sum_{j=1}^m j^2 a_j^2\Big)^{1/2} \le \frac{\pi}{\sqrt{6}}\,L_{\alpha,t}.$$
   - Plug Theorem 1's feasible comparator into Theorem 3(a) and 3(b) to state explicit end-to-end non-asymptotic excess-risk bounds:
     - Chebyshev-$\ell_1$: $C_{\mathrm{approx}} T r^{-\eta} + \frac{2\pi}{\sqrt{6}}\big(\sum_{t=1}^T L_{\alpha,t}\big)\sqrt{\frac{2\log(2Tr/\delta)}{n}} + E_{\mathrm{num}}$;
     - Lipschitz-$W_1$ (no $\log r$ factor): $C_{\mathrm{approx}} T r^{-\eta} + 2\big(\sum_{t=1}^T L_{\alpha,t}\big)\sqrt{\frac{2\log(2T/\delta)}{n}} + E_{\mathrm{num}}$.
   - Explicitly state the conditional dual-regularity assumption and keep explicit $T$-dependence (do NOT claim $\sum_t L_{\alpha,t} = O(1)$ without proof).

2. **NEW Proposition (Lossless Markovian Chain Localization / Augmented Occupation-Measure Strong Duality):**
   - In Section 2 / Appendix A, formulate the augmented-state $(X_t, S_t)$ occupation-measure LP and prove that localizing the pathwise dual via continuation potentials $U_t(x_t, s_t)$ is **lossless** (no duality gap from Markovian state augmentation on compact boxes), cleanly separating lossless localization from the regularity assumption on near-optimal continuous duals.
   - Document multi-branch terminal splitting (general piecewise-linear terminal payoffs on $s_T$, covering 2-branch straddles and 4-branch non-convex butterfly/capped straddles with one shared terminal cash repair $\Delta_T = \max_m \Delta_{T,m}$).

3. **Fix All Audited Mathematical & Technical Defects:**
   - **Line 166 typo:** Fix $m = 2\lfloor d_{\mathrm{cert}}/8 \rfloor \ge r/4$ to $\ge r/8$ (matching Appendix C.1).
   - **Theorem 1 scope & terminology:**
     - Replace "general Lipschitz payoffs" with **"Lipschitz-regular near-optimal chain duals"** in Abstract, Intro, Theorem 1, and Conclusion;
     - Specify "$h_t^*$ is $L_h$-Lipschitz in $x_t$ uniformly in $s_t$" and $\kappa \in (-1,1)$;
     - In Appendix C.1, change "strictly feasible" to "feasible" (control-point nonnegativity does not imply Slater strict PSD);
     - Replace "factor-1 zero-loss Bernstein SOS dominance" with **"unit-factor Bernstein coefficient dominance"**; note Theorem 1 applies to the Schmüdgen cone (Putinar is compared empirically).
   - **Theorem 2 honesty & Appendix C.2 fixes:**
     - NEVER call $\Omega(r^{-1})$ "matching" with Theorem 1(a)/(b) (model classes differ). Call it **"an $\Omega(r^{-1})$ exact-moment information barrier"** and state clearly that closing the $O(r^{-1/2})$ vs $\Omega(r^{-1})$ gap for Lipschitz classes remains open, and that the barrier applies to exact population moments;
     - Replace "strict convex order" with **"non-identical successive marginals in convex order"**;
     - Fix Eq. (23) sign convention (swap $\nu^+, \nu^-$ if $\sigma_0 = -1$), remove unproved zero-mean reliance after dropping one alternation endpoint, and derive $c_B > 0$ analytically from Bernstein's limit + positivity of finite $E_r$ rather than numerical monotonicity; note rationalized Remez nodes annihilate moments exactly while their separation is verified separately.
   - **Proposition 2 & Linear Gauge:**
     - Clarify in Section 4.1 why setting $\alpha_{t,1}=0$ is a lossless symmetry gauge ONLY under equal population means, whereas under unequal empirical means it is a genuine empirical arbitrage direction (and fixing $\alpha_{t,1}=0$ cannot fix higher-order convex-order violations);
     - Replace "coercivity killing Proposition 2's recession ray" with **"controls the mean-mismatch recession direction on the confidence event"**.
   - **Proposition 3 (Le Cam):**
     - Retain the true $(nT)^{-1/2}$ factor in statement and prose (fixing $T$ yields $\Omega(n^{-1/2})$);
     - Delete the flawed Markov-inequality signed-expectation remark in Appendix D.3 and replace it with a rigorous 4-line proof of the one-sided **positive-part excess lower bound** for any $(1-\delta)$-valid certified upper bound $U$:
       $$\inf_{U:\;\inf_\mu \mathbb{P}_\mu(U \ge V^*(\mu)) \ge 1-\delta}\;\sup_\mu \mathbb{E}_\mu[(U - V^*(\mu))_+] \ge \frac{c}{\sqrt{nT}}(1 - \delta - \mathrm{TV});$$
     - Transparently note that the two-component lower-bound family is attained by a static Jensen certificate (showing the statistical floor rather than dynamic necessity).
   - **Theorem 3(c) (`Sample-Split`) & Strict Numerical Verification Ledger:**
     - Explicitly combine training comparator error and holdout error via union bound ($1 - 2\delta$ or $\delta/2$ split); distinguish conditional holdout variance from end-to-end risk;
     - Upgrade Appendix A.2 / D.2 to match `strict_audit=True`: define actual cash increment $\Delta_b^{\mathrm{act}} = \mathrm{up}(\alpha_{t,0}+\Delta_b) - \alpha_{t,0}$, exact dyadic empirical moments from binary64 samples, outward-rounded statistical radii (high-precision `ROUND_CEILING`), exact rational strikes, explicit `verification_failed` / fallback handling (do NOT claim blind validity for NaN/failed Cholesky; qualify "for finite solver candidates passing the rational checks"), and treat $\eta_{\mathrm{sol}}$ honestly as an uncertified optimization-quality term.
   - **Theorem 4 (Complexity & Horizon Scaling):**
     - State exact packed Gram storage as $\Theta(r^4 + (T-2)r^6)$ for $T \ge 2$ (noting $T=2$ is $\Theta(r^4)$);
     - Describe Dense SOS at fixed $r$ accurately as **high-degree polynomial / combinatorial growth in $T$** ($\Omega(\binom{T+l}{T}^2)$), not exponential in $T$ at fixed $r$;
     - Clearly distinguish **fixed-degree $O(T)$ storage / per-step structured linear algebra** from **fixed-accuracy complexity** (pointing to E4's equal-accuracy probe), note Clarabel is a generic sparse solver, distinguish arithmetic ops from rational bit complexity (report E4's measured bit-lengths), and report per-run mean/median timings rather than raw cumulative hour totals across unequal run counts.

---

## Phase 3: Complete BibTeX Audit & Expansion (`paper/refs.bib`)
1. **Fix all 4 verified bibliographic errors:**
   - `Engström, L., Källblad, S., and Karlsson, J.` *Computation of Robust Option Prices via Structured Multimarginal Martingale Optimal Transport.* SIAM Journal on Financial Mathematics, **16(3):988–1027, 2025** (DOI: `10.1137/24M1670573`).
   - `Bach, F. and Rudi, A.` *Exponential Convergence of Sum-of-Squares Hierarchies for Trigonometric Polynomials.* **SIAM Journal on Optimization, 33(3):2137–2159, 2023**.
   - `Slot, L.` (sole author — remove Laurent) *Sum-of-Squares Hierarchies for Polynomial Optimization and the Christoffel–Darboux Kernel.* SIAM Journal on Optimization, 32(4):2612–2635, 2022.
   - `Magron, V. and Safey El Din, M.` *On Exact Reznick, Hilbert–Artin and Putinar's Representations.* **Journal of Symbolic Computation, 107:221–250, 2021**.
2. **Audit EVERY remaining entry** in `paper/refs.bib` (including `Slot & Laurent 2023`, `Guo & Obłój`, `Eckstein`, `Neufeld`, `Alfonsi`, `Backhoff-Veraguas`, `Wiesel`, `Baldi & Mourrain`, `Goulart & Chen`, etc.) to confirm exact authors, titles, journals/venues, volumes, pages, and years.
3. **Add missing essential citations:**
   - `Zhou, Blanchet, and Glynn` (*Distributionally Robust Martingale Optimal Transport*, arXiv:2106.07191) — differentiate our continuous-box SOS certification & direct approximation from their data-driven DR-MOT formulation.
   - `Vacher, Muzellec, Rudi, Bach, and Vialard` (*A Dimension-free Computational Upper-bound for Smooth Optimal Transport Estimation*, COLT 2021).
   - `Laurent and Slot` (effective version of Schmüdgen's Positivstellensatz for the hypercube — verify exact title, venue, and year before adding).
   - `Strassen, V.` (*The Existence of Probability Measures with Given Marginals*, Annals of Mathematical Statistics, 36(2):423–439, 1965).

---

## Phase 4: Publication-Grade Vector Figures (`paper/scripts/make_icml_figs.py` -> `paper/figures/*.pdf`)
Adopt one unified visual language across every figure: vector PDF (`pdf.fonttype=42`, `ps.fonttype=42`), colorblind-safe Okabe–Ito palette (e.g., Chain-SOS `#0072B2`, Jensen/Static `#009E73`, Bernstein LP/Baselines `#D55E00`, Neural/Dense `#CC79A7` or `#777777`), distinct markers + linestyles for grayscale clarity, $\ge 8$ pt rendered text at ICML widths (`3.25 in` single-column, `6.75 in` full-width), clean `(a)/(b)` panel headers, subtle gridlines (`alpha=0.25`), truthful reference brackets $[L, U]$ where $V^*$ is non-exact, and self-contained captions.

Generate **5 crisp main-body figures** + clean appendix figures:
1. **Figure 1 (Method Schematic — New):** Two-part vector diagram: (top) Dense $T$-variate pathwise constraint vs. Chain-Sparse 2D/3D local blocks linked by shared continuation potentials $U_t(x_t, s_t)$ with multi-branch terminal split; (bottom) dual-layer guarantee separating **deterministic pathwise validity** (exact rational local repair) from **$(1-\delta)$ statistical coverage** (moment/sample-split slack).
2. **Figure 2 (Approximation Rates & Moment Barrier — Replaces old Fig 1):**
   - **(a) Fixed-Instance Exact-Moment Convergence (log–log):** Plot certified excess (with reference brackets where applicable) vs. $r$ on hard benchmarks (`H1`, `H2a`) and `Family A`, contrasting `Chain-SOS (Schmüdgen/Putinar)` against `Static-Only SOS ($h=0$)`, `Exact Jensen`, and `Chain-Bernstein LP`, with anchored $r^{-1}$ and $r^{-1/2}$ slope guides.
   - **(b) Exact-Moment Information Barrier (Family B, $K=0$):** Dedicated panel plotting `Info. gap` ($V^+ - V^-$) and `Chain-SOS residual above max V*` across $T \in \{2, 3, 4\}$ (MUST include the `T=4` curve that was missing in old Fig 1!), ordered cleanly by $\max V^*$ / $\min V^*$ so there is ZERO parity zig-zag and zero caption errors.
3. **Figure 3 (Statistical Learning & Degree Decoupling — Replaces old Fig 2):**
   - **(a) Sample-Size Scaling ($n^{-1/2}$):** Log–log excess vs. $n \in \{200, 1000, 5000, 20000\}$ at fixed $r=8$ on **`H1-cont` ($T=3$)** and **`Family A` ($T=3$)** (two clean subpanels or side-by-side), comparing `Chebyshev-ℓ₁`, `Lipschitz-W₁`, `Sample-Split`, `Chain-Bernstein LP`, `Convex-Order Projected`, and `Sample Jensen`, clearly indicating the population degree-$r$ approximation floor (`exact_moment_r_value`) and $n^{-1/2}$ reference slope.
   - **(b) Degree Decoupling & Static Complexity vs. $r$:** Clean comparison at representative $n$ (e.g., $n=1000, 20000$ — avoid 12-line clutter!) showing monotone/nonincreasing excess and bounded static $\ell_1$ norms across $r=4\text{–}12$.
4. **Figure 4 (Fair Multi-Seed PoC Pareto & Pre-Repair Violations — Replaces old Fig 3):**
   - **(a) Certified Excess vs. Total Runtime (2D Pareto):** Plot 10-seed medians (with IQR bars) on **`H1`**, **`H1-cont`**, and **`H2a`** (exact & $n=5,000$, identical information budgets clearly marked) for `Chain-SOS`, `Chain-Bernstein LP`, `Static-Only SOS`, `Exact/Sample Jensen`, and **tuned & payoff-capped Neural MOT**.
   - **(b) Pre-Repair Observed Maximum PGD Violation:** Clean companion bar/dot plot showing massive off-grid violations for `Grid LP`, `Structured Entropic`, and `Neural MOT (pre-repair)` vs. near-zero/exact-zero violations for `Chain-SOS` (explicitly noting PGD is a lower bound on constraint violation, NEVER a primal MMOT bound).
5. **Figure 5 (Horizon Scaling through $T=32$ — Upgrades old Fig 4):**
   - **(a) Wall Time vs. $T \in \{2, 4, 8, 16, 32\}$ (Family S, $r \in \{4, 6\}$):** Log–log plot of `Chain-SOS (Putinar/Schmüdgen)`, `Chain-Bernstein LP`, single degree-independent `Structured Entropic` curve, and `Dense SOS` with explicit `r=4` / `r=6` annotations on Timeout (120 s) and OOM (8 GiB) markers.
   - **(b) Packed Gram Entries & Equal-Accuracy Diagnostic:** Exact linear $O(T)$ Gram growth (noting constant max PSD `10`, `20`) vs. Dense SOS combinatorial explosion, paired with a compact equal-accuracy callout/subpanel from `e4_equal_accuracy.csv`.
6. **Appendix Figures:** Split Stage 0 operator diagnostics (old Fig 5) into two clean, readable figures placed at the end of Appendix B (never interrupting Appendix C.1's proof!), unify y-axis formatting, and remove internal `Stage 0` / `P0-2` workflow labels. Keep `T=4` statistical curves in Appendix F.

---

## Phase 5: Narrative Overhaul, Symbol Unification & 8-Page Main Text Rewrite (`paper/`)

1. **Title & Abstract:**
   - **Title:** *Chain-Sparse Sum-of-Squares Certificates for Data-Driven Martingale Transport* (Running title: *Certified Martingale Transport via Chain-SOS*).
   - **Abstract (170–190 words):** Concise, sober, and compelling. Lead with the core challenge (simultaneously certifying continuous-box pathwise validity and finite-sample statistical validity without high-dimensional blow-up), state the Chain-SOS reduction (dimension $\le 3$ local blocks + exact rational verification), the Bernstein–Bellman approximation + Bernstein–Parseval end-to-end statistical risk + $\Omega(r^{-1})$ / $\Omega((nT)^{-1/2})$ lower bounds + linear $O(r^4+(T-2)r^6)$ storage, and summarize ONLY fair, benchmark-audited empirical findings (beating Exact/Sample Jensen and Static-Only SOS on zero-crossing and non-convex Asian payoffs, 96-0-0 tightness advantage over Bernstein positive control-point LP, 100% observed coverage across all certified finite-sample runs, and solving $T=32, r=6$ where Dense SOS times out at 120 s). **Strictly delete** unverified `24–323×`, `matching`, `strictly linear runtime`, and `100% certified coverage` as unconditional headlines.

2. **Unified Notation & Complete Jargon Purge (`paper/macros.tex`):**
   - **Disambiguate overloaded symbols:**
     - Continuation potentials: $U_t(x_t, s_t)$ (reserving $V^*, V_r$ strictly for optimal/SDP values and $V^{\mathrm{cert}}$ for certified upper bounds);
     - Strike: $\kappa$ (reserving $K$ or using $B$ for Binomial count in Appendix C.1);
     - Confidence level $\delta$ vs. local control-point shift $e_t$;
     - Near-optimality tolerance $\zeta$ vs. empirical decay exponent $a$.
   - **Purge ALL code/workflow identifiers from the main body:** Replace `cheb_l1_robust` $\to$ **Chebyshev-$\ell_1$**, `lipschitz_w1` $\to$ **Lipschitz-$W_1$**, `sample_split` $\to$ **Sample-Split**, `empirical_unreg` $\to$ **Unregularized Empirical**, `optimal_inaccurate` $\to$ **inaccurate-status exits**, `certifier.certify` $\to$ **independent rational verifier**, `ChainSDP` $\to$ **Chain-SOS**, `Stage 0` / `P0-1` / `gates` $\to$ **operator diagnostics**, `sealed` $\to$ **archived**, `certify-first` $\to$ **certificate-oriented optimization with independent verification**, remove `MOSEK unavailable` from main text (move solver environment notes to Appendix F). Add a compact 4-line Paper-Name $\leftrightarrow$ Code-Identifier mapping in Appendix F for reproducibility.
   - **Fix prose & LaTeX micro-defects:** Fix `by (Beiglböck ...)` $\to$ `in prior work (Beiglböck ...)` or `\citet`; replace `100% pathwise-feasible` with `everywhere pathwise-feasible on [-1,1]^T`; use `\tbinom` inline; number all key main-text equations consecutively; place EVERY table `\caption` strictly ABOVE its table (fixing Tables 3, 4, 8 and all new tables); fix missing `\mathrm{PoC}` in Table 3; fix Table 8 overflow with `\scriptsize` and clean alignment.

3. **Three-Paragraph Related Work (Section 1.1 or Section 2):**
   - Paragraph 1: MMOT duality, numerical solvers, and **data-driven / structured MMOT** — explicitly contrast **Engström, Källblad & Karlsson (2025)** (already uses augmented states for entropic Asian/Lookback MOT, but lacks continuous-box certification) and **Zhou, Blanchet & Glynn (2021)** (DR-MOT under unknown marginals, without polynomial SOS pathwise certificates).
   - Paragraph 2: Sparse SOS, Bernstein/Handelman positivity, and quantitative SOS rates (**Waki et al. 2006**, **Wang et al. 2021**, **Slot 2022**, **Slot & Laurent 2023**, **Laurent & Slot**, **Bach & Rudi 2023**, **Vacher et al. 2021**) — clarify that our novelty is the coupled Bellman affine-transfer control-net analysis and end-to-end statistical decoupling, not bare positivity of Bernstein basis functions.
   - Paragraph 3: Exact rational SOS verification (**Peyrl & Parrilo 2008**, **Magron & Safey El Din 2018; 2021**) — highlight how our dyadic Cholesky + Gershgorin + outward-rounded statistical ledger makes solver-inaccurate outputs fully sound.

4. **Strict 8-Page Main Body Allocation (`paper/main.tex`):**
   - **Page 1:** Short title, crisp 170–190 word abstract, clear Problem & Motivation, Research Question, and concise 3-bullet Contributions (do not split bullet 1 awkwardly across Pages 1–2 if avoidable).
   - **Page 2:** Three-paragraph Related Work + Section 2 (Problem Formulation, Augmented-State Lossless Localization Proposition, Chain-Sparse Local SOS Cones, Multi-Branch Terminal Split, Independent Rational Verification — Proposition 1) + **Figure 1** (Method Schematic).
   - **Pages 3–4:** Section 3 (Unit-Factor Bernstein Dominance Lemma 1, Direct Bernstein–Bellman Approximation Theorem 1 with concise 3-line Binomial–Hypergeometric control-point insight, Honest Regularity Remark referencing operator diagnostics in Appendix B, Exact-Moment $\Omega(r^{-1})$ Information Barrier Theorem 2).
   - **Page 5:** Section 4 (Empirical Unboundedness Proposition 2 with linear-gauge clarification, Unified Finite-Sample Certified Risk Theorem 3 + **NEW Bernstein–Parseval End-to-End Corollary**, Positive-Part $\Omega((nT)^{-1/2})$ Le Cam Lower Bound Proposition 3, Linear Storage & Bandwidth-1 Complexity Theorem 4). **All theory finishes cleanly by the end of Page 5.**
   - **Pages 6–7.5:** Section 5 (Numerical Experiments — structured around the 4 clean narratives):
     - *5.1 Hard Dynamic Benchmarks (`H1`, `H1-cont`, `H2a/b`) & Bernstein LP vs. SOS (E1 + E2 + E0 provenance)* + **Figure 2** + compact Table 1 (Dynamic vs Static/Jensen/Bernstein LP highlights; note Family A honestly as controlled statistical benchmark where exact Jensen is tight, and note `H1-cont`'s global $C^3$ smoothness);
     - *5.2 Finite-Sample Certification & Degree Decoupling (E3 Part A + Exp 2)* + **Figure 3** (covering `common_mean_plugin`, `convex_order_proj_plugin` uncertified vs certified, Clopper–Pearson CIs, and approximation-floor vs statistical-increment decomposition);
     - *5.3 Fair Multi-Seed Price-of-Certification Pareto (E3 Part B)* + **Figure 4** + compact Table 2 (information budget, certified upper bound, gap interval, total runtime, verification status; clearly distinguishing total excess from certification overhead);
     - *5.4 Horizon Scaling through $T=32$ & Equal-Accuracy Probe (E4)* + **Figure 5** (fixed-degree linear scaling vs equal-accuracy diagnostic, peak RSS, rational bit-lengths, standalone zero-solver replay verification).
   - **Page 7.5–8:** Section 6 (Conclusion, Limitations & Open Problems — Markovian state dimension $d_s$, degree-$r$ SDP cost vs $r \in \{6,8\}$ sweet spot, fixed-degree vs fixed-accuracy scaling, independent marginal sampling for $\ell_2$ sample-split, and the open $O(r^{-1/2})$ vs $\Omega(r^{-1})$ Lipschitz gap). **Main body ends cleanly on Page 8.**
   - **Page 9+ (Outside 8-page limit):** Unnumbered Impact Statement, accurate AI Disclosure Statement (truthfully reflecting AI assistance in proof auditing, code/experiment engineering, figure scripting, and manuscript drafting/editing), References, and cleanly organized Appendices A–F (opening with a 1-paragraph Proof & Appendix Map).

---

## Phase 6: Build, Visual Inspection & Claim-Evidence Audit
1. Compile `paper/main.tex` via `latexmk -pdf` (at least two full passes until cross-references stabilize) and verify:
   - Zero LaTeX errors, zero undefined references/citations (`??`), zero duplicate labels, minimal/zero overfull `\hbox` warnings;
   - Main body finishes **strictly on or before Page 8**;
   - Anonymous review formatting (line numbers, anonymous authors/institution) intact.
2. Convert ALL main pages (Pages 1–8), References, and key Appendix figure/table pages to PNG via `pdftoppm` and visually inspect every page for:
   - Zero mid-theorem breaks across `figure*` floats;
   - Zero clipped labels, overlapping legends, unreadable fonts, table margin overflows, or awkward half-page voids;
   - Every table `\caption` positioned strictly above its table.
   Fix any visual defect and recompile until clean.
3. Generate `paper/claim_evidence.md` mapping EVERY claim in the Abstract, Introduction, Section 5, and Conclusion to its exact Theorem/Corollary/Table/CSV source and explicit assumptions/limitations. Remove or downgrade any claim that lacks direct verified evidence.
4. Final repository integrity check:
   - Run `pytest` and confirm all 45/45 tests still pass;
   - Verify SHA-256 hashes of all 60 original sealed files under `results/` and all files under `results/revision/` are 100% unchanged;
   - Print a concise final delivery report (page count, warning count, BibTeX audit summary, key verified table numbers, and path to final compiled `paper/main.pdf`).