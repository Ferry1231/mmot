# Verified Metrics & Implementation Ledger (`paper/METRICS_LEDGER.md`)

All constants, formulas, and numerical values below are extracted verbatim from `mmot_sos/` and `results/` (read-only archives). No values are approximated or fabricated.

---

## 1. Exact Implementation Formulas (`mmot_sos/`)

### Payoff, State, and Domain (`sdp_builder.py`, `marginals.py`, `certifier.py`)
- Path space: $\mathcal{X} = [-1, 1]^T$, coordinates $x = (x_1, \dots, x_T)$.
- Markovian running average state: $s_1 = x_1$, $s_t = \frac{1}{t}\sum_{u=1}^t x_u \in [-1, 1]$, transition $s_{t+1} = \frac{t}{t+1} s_t + \frac{1}{t+1} x_{t+1}$.
- Benchmark payoff: Asian straddle $c(x) = \left|\frac{1}{T}\sum_{t=1}^T x_t - K\right| = |s_T - K|$ with $K \in \{0, 0.15\}$.
  - Martingale equivalence to Asian call: $|s_T - K| = 2(s_T - K)_+ - (s_T - K)$; for any martingale coupling with common mean $\bar{x}$, $\mathbb{E}_\pi[|S_T - K|] = 2\mathbb{E}_\pi[(S_T - K)_+] - (\bar{x} - K)$ (and for zero-mean marginals, $\mathbb{E}_\pi[|S_T - K|] = 2\mathbb{E}_\pi[(S_T - K)_+] + K$).
- Family A marginals (`marginals.py`): $X_1 \sim \text{scaled Beta}(5,5)$ on $[-R_0, R_0]$ with $R_0 = 2/5 = 0.4$; independent Rademacher increments $\pm 1/32$ per step. Support at date $t \in \{1,\dots,16\}$ is $[-R_t, R_t]$ with $R_t = 0.4 + (t-1)/32$ (at $T=16$, $R_{16} = 139/160 = 0.86875 \subset [-1,1]$).
- Dual polynomial degrees (`sdp_builder.py`):
  - Static potentials $\alpha_t(x_t)$ (`phi`): degree $\le r$, Chebyshev basis $T_0,\dots,T_r$.
  - Continuation values $V_t(x_t, s_t)$ (`v`, $t=2,\dots,T$): total degree $\le r$.
  - Hedges $h_1(x_1)$ (degree $\le r-1$), $h_t(x_t, s_t)$ ($t=2,\dots,T-1$, total degree $\le r-1$).
  - Gauge constraints: $\alpha_{t,0} = 0$ for $t=1,\dots,T-1$; in unpenalized `exact` mode (`tie_break == 0`), also $\alpha_{t,1} = 0$ for $t=1,\dots,T-1$.
  - Certificate truncation degree: $d_{\mathrm{cert}} = 2\lceil r/2 \rceil$ (even integer $\ge r$).
  - Generator subset $J \subseteq \{1,\dots,d\}$ of size $k=|J|$ has multiplier basis of total degree $\le d_{\mathrm{cert}}/2 - k$ (omitted if negative). Putinar: $k \in \{0,1\}$; Schmüdgen: $k \in \{0,\dots,d\}$.
  - Terminal split blocks ($t=T$, $d=2$):
    - `plus`: $(x_T, s_T) \in [-1,1]\times[K, 1]$, generators $g_1(x_T)=1-x_T^2$ ($\max=1$), $g_2^+(s_T)=(s_T-K)(1-s_T)$ ($\max=(1-K)^2/4$); dominates $s_T - K$.
    - `minus`: $(x_T, s_T) \in [-1,1]\times[-1, K]$, generators $g_1(x_T)=1-x_T^2$ ($\max=1$), $g_2^-(s_T)=(s_T+1)(K-s_T)$ ($\max=(K+1)^2/4$); dominates $K - s_T$.

### Statistical Radii & Certification (`sdp_builder.py`, `certifier.py`)
- Confidence parameter: $\delta = 0.05$.
- **`cheb_l1_robust`**:
  - Radius: $\varepsilon^{\mathrm{cheb}}_{n,\delta} = \sqrt{\frac{2\log(2Tr/\delta)}{n}}$.
  - Penalty / statistical slack: $\varepsilon^{\mathrm{cheb}}_{n,\delta} \sum_{t=1}^T \|\alpha_{t,1:r}\|_1$, where $\|\alpha_{t,1:r}\|_1 = \sum_{k=1}^r |\alpha_{t,k}|$.
- **`lipschitz_w1`**:
  - Radius: $\varepsilon^{\mathrm{W1}}_{n,\delta} = 2\sqrt{\frac{\log(2T/\delta)}{2n}} = \sqrt{\frac{2\log(2T/\delta)}{n}}$.
  - Derivative SOS constraints: $L_t \pm \alpha'_t(x_t) \in \Sigma_{d_{\mathrm{cert}}}([-1,1])$ ($d=1$, $t=1,\dots,T$), with post-hoc repairs added directly to $L_t$.
  - Penalty / statistical slack: $\varepsilon^{\mathrm{W1}}_{n,\delta} \sum_{t=1}^T L_t$.
- **`sample_split`**:
  - Non-overlapping 50/50 split: $n_{\mathrm{train}} = \lfloor n/2 \rfloor$, $n_{\mathrm{eval}} = n - n_{\mathrm{train}}$.
  - Training half fits the exact same `cheb_l1_robust` Chain-SOS SDP with radius $\sqrt{2\log(2Tr/\delta)/n_{\mathrm{train}}}$ (no convex-order projection).
  - Post-hoc verifier repairs pathwise feasibility, evaluates on held-out empirical moments $\hat{m}^{\mathrm{eval}}$, and adds one-sided independent cross-period Hoeffding slack:
    $$\tau_{\mathrm{split}} = \sqrt{\frac{\log(1/\delta)}{2 n_{\mathrm{eval}}} \sum_{t=1}^T \left(2\|\hat{\alpha}_{t,1:r}\|_1\right)^2}.$$
- **Post-hoc verification (`certifier.py`)**:
  - Converts all binary floats to exact dyadic rationals (`Fraction`).
  - Exact dyadic Cholesky + Gershgorin lower bound yields $\tau_{b,J} \ge 0$ proving $Q_{b,J} + \tau_{b,J} I \succeq 0$.
  - Local block cash repair: $\Delta_b = \|\mathrm{res}_b\|_1 + \sum_J M_{b,J} q_{b,J} \tau_{b,J}$, where $M_{b,J} = \max_{z \in \mathcal{B}_b} g_J(z)$ and $q_{b,J} = \dim(Q_{b,J})$.
  - Terminal split branches share one repair $\Delta_T = \max(\Delta_{T,+}, \Delta_{T,-})$ added to $\alpha_{T,0}$.
  - Saved decimal objectives use 55-digit precision rounded toward $+\infty$ (`ROUND_CEILING`, with `.next_plus()` on `ln` and `sqrt`).

---

## 2. Stage 0 Mathematical Gates (`results/stage0_report.md`, `results/stage0/`)
- **P0-1 (Symbolic SOS Dominance):** Passed Chebyshev 1st/2nd kind identities for orders $0\text{--}12$, Bernstein parity factorizations and partition of unity at degree $12$, and signed product induction. Basis counts at $r=12$: $[13, 169, 2197]$ for $d=1,2,3$. Explicit signed-tensor witnesses verified coefficient-by-coefficient in all 6 $(d, \text{basis})$ pairs.
- **P0-2 & P0-3 (Martingale & Affine-Transfer Commutators):**
  - Bernstein $C^{1,1}$ transfer coefficient margin exponents: `0.909` ($a=0.5$), `0.990` ($a=0.8$).
  - Bernstein Lipschitz transfer coefficient margin exponents: `0.472` ($a=0.5$), `0.262` ($a=0.8$).
  - Jackson Lipschitz transfer $\ell_1$ margin exponents: `0.342` ($a=0.5$), `0.524` ($a=0.8$).
  - Growing-frequency $T_{r+1}$ leakage probe: Bernstein margin exponent `0.034` (`0.03375250`).
- **P0-4 (Remez/Rademacher Moment-Separation Lower Bound, $\rho = 0.75$, $\sigma = \rho/(16r)$):**
  - $r=2$: $E_r = 0.125000000$, $T=2$ gap $= 0.178710938$, $T=3$ gap $= 0.175781250$, $r\times(T=3\text{ gap}) = 0.351562500$.
  - $r=4$: $E_r = 0.067620899$, $T=2$ gap $= 0.097217534$, $T=3$ gap $= 0.095812930$, $r\times(T=3\text{ gap}) = 0.383251718$.
  - $r=6$: $E_r = 0.045929062$, $T=2$ gap $= 0.066116972$, $T=3$ gap $= 0.065191432$, $r\times(T=3\text{ gap}) = 0.391148592$.
  - $r=8$: $E_r = 0.034689728$, $T=2$ gap $= 0.049961742$, $T=3$ gap $= 0.049270791$, $r\times(T=3\text{ gap}) = 0.394166332$.
  - $r=10$: $E_r = 0.027845119$, $T=2$ gap $= 0.040113142$, $T=3$ gap $= 0.039561631$, $r\times(T=3\text{ gap}) = 0.395616306$.
  - $r=12$: $E_r = 0.023247326$, $T=2$ gap $= 0.033493951$, $T=3$ gap $= 0.033034938$, $r\times(T=3\text{ gap}) = 0.396419250$.
  - Gap slopes: `0.9365` ($T=2$), `0.9351` ($T=3$). Max matched-moment discrepancy: `2.22e-16`. Smallest positive strict-order witness: `4.636e-04`. Bernstein constant $r E_r \to \beta \approx 0.2801695$.

---

## 3. Experiment 1 — Exact Moments, Family B & Tie-Break Ablation (`results/exp1/`)
- **Continuous Reference Values (Family A):**
  - $(T=2, K=0)$: ref `0.0999296`, continuous bracket `[0.0999196, 0.0999334]`
  - $(T=2, K=0.15)$: ref `0.162493`, continuous bracket `[0.162485, 0.162502]`
  - $(T=3, K=0)$: ref `0.101344`, continuous bracket `[0.101304, 0.101405]`
  - $(T=3, K=0.15)$: ref `0.163300`, continuous bracket `[0.163206, 0.163321]`
  - $(T=4, K=0)$: ref `0.102794`, continuous bracket `[0.102710, 0.102854]`
  - $(T=4, K=0.15)$: ref `0.164080`, continuous bracket `[0.163981, 0.164139]`
- **Family A Empirical Exponents (Schmüdgen, all 6 degrees $r \in \{2,4,6,8,10,12\}$):**
  - $(T=2, K=0)$: $\eta = 0.8179$ (`[0.8167, 0.8186]`); Putinar `0.8029`
  - $(T=2, K=0.15)$: $\eta = 1.1848$ (`[1.1829, 1.1870]`); Putinar `1.2357`
  - $(T=3, K=0)$: $\eta = 0.7578$ (`[0.7519, 0.7651]`); Putinar `0.7942`
  - $(T=3, K=0.15)$: $\eta = 1.1534$ (`[1.1353, 1.1614]`); Putinar `1.0840`
  - $(T=4, K=0)$: $\eta = 0.8145$ (`[0.8036, 0.8238]`); Putinar `0.7062`
  - $(T=4, K=0.15)$: $\eta = 1.0470$ (`[1.0292, 1.0606]`); Putinar `1.0958`
- **Doubling Ratios $D_2/D_4$ (Family A):**
  - $K=0$: `0.0853`–`0.0901` (symmetric kink parity effect).
  - $K=0.15$: `9.937`–`10.962` (off-center kink requires $r=4$ to bend asymmetrically).
- **Putinar vs. Schmüdgen Difference:** Repaired Putinar minus repaired Schmüdgen across all matched cells: `[-0.001079, 0.002130]`.
- **Unpenalized Exact-Moment Coefficient Blow-Up & Solver Status:**
  - Max nonconstant static $\ell_1$ norm: `61,777.9` (at $T=2, K=0, r=10$).
  - CLARABEL status across 144 distinct fits: `105` `optimal`, `39` `optimal_inaccurate` (MOSEK unavailable).
  - Largest local repair sum: `0.00207138`.
  - Saved representative witness (`witness_verification.json`, $T=3, r=4, K=0.15$, Family B+): `repair = 2.027e-09`, `0.0` local and global audit violation across `100,000` random + `200` PGD starts per check; `certified_decimal = 0.330344554...`.
- **Support-Exterior Tie-Break Ablation (60 rows, $T\in\{2,3\}, K\in\{0,0.15\}, r\in\{4,6,8,10,12\}$, Schmüdgen):**
  - $\lambda = 0$: `r=12 max l1 = 25,289.8`, `r=12 max repair = 1.216e-3`, `r=12 optimal = 0/4`, `total optimal = 8/20`, `strictly decreasing = 2/4`.
  - $\lambda = 10^{-5}$: `r=12 max l1 = 29.99`, `r=12 max repair = 3.386e-5`, `r=12 optimal = 4/4`, `total optimal = 14/20`, `strictly decreasing = 4/4`.
  - $\lambda = 10^{-4}$: `r=12 max l1 = 4.516`, `r=12 max repair = 1.300e-5`, `r=12 optimal = 4/4`, `total optimal = 14/20`, `strictly decreasing = 4/4`.

---

## 4. Experiment 2 — Independent Marginal Samples (Complete 4,800/4,800, `results/exp2/`)
- Design: $T \in \{3, 4\}$, $r \in \{4, 6, 8, 10, 12\}$, $n \in \{200, 1000, 5000, 20000\}$, 30 seeds ($0\text{--}29$), 4 modes, $K=0$, $\delta = 0.05$. Total `4,800` paired cells (`1,200` per mode).
- **Coverage (vs. continuous upper reference):**
  - `empirical_unreg`: `0/1,200` (`0%` across all 40 groups; `100%` unbounded via analytic recession ray because $\hat{m}_{1,1} \neq \hat{m}_{2,1}$ in `240/240` sample draws).
  - `cheb_l1_robust`, `lipschitz_w1`, `sample_split`: `30/30` (`100%`) in all `40/40` groups (`3,600/3,600` finite certified runs). Exact two-sided 95% binomial lower endpoint for 30/30 is `0.8843` (`0.884`).
- **Degree Decoupling & Monotonicity:**
  - Nonincreasing mean excess across $r \in \{4,6,8,10,12\}$: `8/8` for `cheb_l1_robust`, `8/8` for `lipschitz_w1`, `8/8` for `sample_split` (`24/24` curves total).
  - Ratio $\text{mean }\ell_1(r=12)/\text{mean }\ell_1(r=4)$ across all 8 $(T,n)$ settings:
    - `cheb_l1_robust`: `[0.753, 0.934]`
    - `lipschitz_w1`: `[0.798, 1.096]` (`~1.10`)
    - `sample_split`: `[0.763, 0.991]`
  - Strict mean excess ordering `sample_split < cheb_l1_robust < lipschitz_w1`: holds in **40/40** $(T, n, r)$ cells!
- **Solver Status & Compute Profile (3,600 finite runs):**
  - `cheb_l1_robust`: `820` optimal, `380` `optimal_inaccurate`.
  - `lipschitz_w1`: `1,016` optimal, `184` `optimal_inaccurate`.
  - `sample_split`: `774` optimal, `426` `optimal_inaccurate`.
  - By degree: $r=4$: `66/654`; $r=6$: `720/0`; $r=8$: `719/1`; $r=10$: `651/69`; $r=12$: `454/266` (`optimal / optimal_inaccurate`).
  - Max post-hoc local repair across all 3,600 finite runs: `0.00351513` (`3.52e-3`).
  - Cumulative wall time: `r <= 10` (2,880 fits) = `13.44 h`; `r = 12` (720 fits) = `182.89 h` (total `196.33 h`); verification at $r=12$: median `0.352 s`, mean `0.359 s`, max `1.023 s` (`< 0.41 s` typical / sub-second).

---

## 5. Experiment 3 — Price of Certification (`results/exp3/poc_table.csv`)
- Benchmark: Family A, $K=0$, $T \in \{3, 4\}$, exact marginals ($n=0$) and finite samples ($n=5,000$, seed `2027`), SOS degrees $r \in \{6, 8\}$ (exact SOS uses training-only $\lambda = 10^{-4}$ tie-break; certified on true unpenalized moments).
- **Exact ($n=0$):**
  - $T=3$: Grid LP raw `0.101405`, PGD viol `0.7292` (uncertified); Structured entropic raw `0.058689`, PGD viol `5.1760` (uncertified); Neural MOT raw `-0.020041`, PGD viol `0.1564`, cert `1.044878`, **PoC `0.943533`** (verify `0.39 s`, `33^3 = 35,937` grid pts, Lip `29.09`); SOS exact ($r=6$) cert `0.116161`, **PoC `0.014816`**; SOS exact ($r=8$) cert `0.110874`, **PoC `0.009530`** (**99.0× tighter** than Neural MOT).
  - $T=4$: Grid LP raw `0.102854`, PGD viol `0.5570` (uncertified); Structured entropic raw `0.038015`, PGD viol `5.3705` (uncertified); Neural MOT raw `-0.091250`, PGD viol `0.3021`, cert `3.151953`, **PoC `3.049159`** (verify `12.07 s`, `33^4 = 1,185,921` grid pts, Lip `94.48`); SOS exact ($r=6$) cert `0.117429`, **PoC `0.014635`**; SOS exact ($r=8$) cert `0.112237`, **PoC `0.009443`** (**322.9× tighter** than Neural MOT).
- **Finite-Sample ($n=5,000$, seed `2027`, $\delta=0.05$):**
  - $T=3$: Grid LP raw `0.099665`, PGD viol `0.7228`; Entropic raw `0.060028`, PGD viol `34.3693`; Neural MOT raw `-0.016033`, PGD viol `0.1540`, cert `1.289572`, **PoC `1.188228`** (verify `3.05 s`); SOS Chebyshev $\ell_1$ ($r=8$) cert `0.151498`, **PoC `0.050154`** (**23.7× tighter**); SOS Lipschitz $W_1$ ($r=8$) cert `0.182790`, **PoC `0.081446`**.
  - $T=4$: Grid LP raw `0.102615`, PGD viol `0.6172`; Entropic raw `0.044271`, PGD viol `38.6985`; Neural MOT raw `-0.082699`, PGD viol `0.3029`, cert `3.776380`, **PoC `3.673586`** (verify `15.27 s`); SOS Chebyshev $\ell_1$ ($r=8$) cert `0.153840`, **PoC `0.051047`** (**72.0× tighter**); SOS Lipschitz $W_1$ ($r=8$) cert `0.186164`, **PoC `0.083370`**.

---

## 6. Experiment 4 — Horizon Scaling (`results/exp4/scaling.csv`)
- Horizons $T \in \{2, 3, 4, 6, 8, 12, 16\}$, degrees $r \in \{4, 6\}$, Family A $K=0$, $\lambda = 10^{-4}$ tie-break. Dense SOS limits: `120 s` deadline, `8 GiB` RLIMIT_AS.
- **Exact Chain-SOS Gram Counts & Max PSD Block:**
  - $r=4$: `max_psd = 6` ($T=2$), `10` ($T \ge 3$).
    - Putinar `gram_floats`: $99 + 85(T-2) \implies 99, 184, 269, 439, 609, 949, 1289$.
    - Schmüdgen `gram_floats`: $102 + 88(T-2) \implies 102, 190, 278, 454, 630, 982, 1334$.
  - $r=6$: `max_psd = 10` ($T=2$), `20` ($T \ge 3$).
    - Putinar `gram_floats`: $291 + 375(T-2) \implies 291, 666, 1041, 1791, 2541, 4041, 5541$.
    - Schmüdgen `gram_floats`: $309 + 406(T-2) \implies 309, 715, 1121, 1933, 2745, 4369, 5993$.
  - Temporal Schur bandwidth = `1` for every Chain-SOS instance.
- **Timings at $T=16$:**
  - $r=4$: Putinar `0.632 s` wall (`0.031 s` verify), Schmüdgen `0.925 s` wall (`0.041 s` verify).
  - $r=6$: Putinar `3.930 s` wall (`0.064 s` verify), Schmüdgen `5.056 s` wall (`0.079 s` verify).
  - Structured entropic (uncertified): `26.01–26.11 s` at $T=16$ (`40,012` vars).
- **Dense SOS Failures:**
  - $r=4$: `T=12` (`timeout_120s`, `max_psd=91`, `10,688` gram floats), `T=16` (`memory_limit`, `max_psd=153`, `28,698` gram floats).
  - $r=6$: `T=6` (`timeout_120s`, `max_psd=84`, `12,892` gram floats), `T=8` (`memory_limit`, `max_psd=165`, `46,582` gram floats), `T=12` (`memory_limit`, `max_psd=455`, `320,396` gram floats), `T=16` (`timeout_120s`, `max_psd=969`, `1,354,762` gram floats).
- **Solver Status Counts (28 Chain-SOS cells):** Putinar `5 optimal / 9 optimal_inaccurate`; Schmüdgen `8 optimal / 6 optimal_inaccurate` (15/28 `optimal_inaccurate` total; max repair `4.22e-6`, 100% certified).
