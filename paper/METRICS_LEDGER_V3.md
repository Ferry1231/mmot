# ICML 2027 Manuscript — Verbatim Metrics Ledger V3 (Oral Upgrade O1–O6 + Revision E0–E4 + Original Exp 1–4)

All numbers below were read verbatim from read-only archives under `results/`, `results/revision/`, and `results/oral_upgrade/` (commit `0406881`, 1,042 total archive files). Zero re-simulation and zero numerical edits were performed.

---

## 1. O1: Jackson–Neumann Inverse-Kernel Gates & Family B Alignment (`results/oral_upgrade/o1_*.csv`, `summary_o1.csv`)
- **Overall O1 Gate Status (`ORAL_UPGRADE_SUMMARY.md`):** Overall second-order gate **did not pass** (finite-degree smooth transfer slopes did not reach order 2); **O1-a PASS**, **O1-b PASS**, **O1-c PARTIAL PASS** (explicit contraction sufficient condition verified; sharp multidimensional threshold open), **O1-d PASS** (36/36 closed-form Lipschitz Family B alignment).
- **O1-a (`o1_jackson_eigenvalues.csv`):** $m \in \{2,\dots,6\}$, $d \in \{1,2,3\}$, 420 records across 4 exact rational angles: `0` identity discrepancy and `0` tensor coefficient discrepancy; $\lambda_0^{(m)}=1$, $1-\lambda_1^{(m)} = \frac{3}{2m^2+1}$, $0 \le 1-\lambda_j^{(m)} \le \frac{3j^2}{2m^2+1}$; $2^d$ Schmüdgen terms of total certificate degree $\le 2d(m-1)$.
- **O1-b (`o1_lipschitz_preservation.csv`, `summary_o1.csv`, $k \in \{32, 64, 128\}$):**
  - $|x|$: error slope `-0.9659`, max deriv/Lip `0.9996`, max $\ell_1 / (\frac{\pi}{\sqrt{6}}\|(\mathcal{J}_k f)'\|_\infty) = 0.4807$.
  - $|x - 0.15|$: slope `-0.9659`, max deriv/Lip `0.9996`, $\ell_1$ ratio `0.6943`.
  - $|x - 0.9|$: slope `-0.9685`, max deriv/Lip `0.9996`, $\ell_1$ ratio `0.889`.
  - $(0.25 - |x|)_+$: slope `-0.9567`, max deriv/Lip `0.9977`, $\ell_1$ ratio `0.3007`.
  - $\sqrt{x^2 + 0.01}$: slope `-1.704`, max deriv/Lip `0.9996`, $\ell_1$ ratio `0.4286`.
- **O1-c (`o1_operator_norm_enclosures.csv`, `o1_neumann_sos_rates.csv`, `o1_tensor_after_pullback.csv`):**
  - 60 inverse-kernel tests across 57 distinct $(d,m,k)$: `35/57` proved $\|I - \mathcal{K}_m\|_\infty \le 1/2$ by axis-telescoping bound $d q_k$; `13/57` disproved by single mode $\cos(k\theta)$; analytic sufficient contraction condition $k/m \le \sqrt{4/(3\pi^2 d)}$ (and $2k/m \le \sqrt{4/(3\pi^2 d)}$ for coordinate degree $\le 2k$ after affine pullback).
  - 160/160 affine-transfer instances have exact zero inverse-kernel negative part (all repair margin comes from approximation error); Lipschitz slopes `-0.78` to `-0.51`, smooth slopes `-1.26` to `-0.69`.
- **O1-d (`o1_familyB_lipschitz_alignment.csv`):**
  - Closed-form chain dual $\alpha_t(x) = |x|/T$, $h_t \equiv 0$, $U_t(x,s) = |ts - x|/T$ satisfies $R_1 \equiv 0$, $R_t = (|x_t| + |t s_t - x_t| - |t s_t|)/T \ge 0$, $R_{T,m} = (|x_T| + |T s_T - x_T| - (\pm T s_T))/T \ge 0$ everywhere on $[-1,1]^2, [-1,1]^3$.
  - Uniform Lipschitz constants independent of $r, T$: $\sum_t \operatorname{Lip}(\alpha_t) = 1$, $L_h = 0$, $\operatorname{Lip}(U_t) = \sqrt{t^2+1}/T \le \sqrt{5}/2$.
  - 36/36 instances independently verified with exact rational lower bounds; max observed objective gap upper bound `0.00219727` ($\le 2\sigma\bar{\tau}_T = O(r^{-1})$); Jackson–Neumann certified increment shrinks from `[0.5705, 0.9576]` at $r=2$ to `[0.2259, 0.3454]` at $r=12$.

---

## 2. O2: Dynamic Chain-SOS vs. Chain-Bernstein LP Separation (`results/oral_upgrade/o2_*.csv`, `summary_o2.csv`)
- **Screening (`o2_screening.csv`):** `13/16` candidates passed (interior support, feasible martingale, non-unique coupling, static-dynamic gap $\ge 15\%$, bracket width $< 0.2\%$). Continuous Huber-Asian (`H1-cont`) widths: `0.061%` ($T=3$), `0.177%` ($T=4$).
- **Verification (`summary_status.csv`, `o2_separation_sweep.csv`):** `704/704` rationally verified (`632` `optimal`, `72` `optimal_inaccurate`).
- **Fitted Excess Exponents $\eta$ ($\lambda = 0$, `summary_o2.csv`):**
  - $C^{1,1}$ Huber-Asian (4 instances): Schmüdgen `2.193–3.230`, Putinar `2.126–2.399` vs. same-degree LP `0.6461–0.8650`, LP+2 `0.4853–0.6148`, LP+4 `0.3365–0.3647`.
  - Polynomial payoffs (9 instances: `cubic`, `inverted`, `quartic`): Schmüdgen `2.338–6.672`, Putinar `2.284–6.991` vs. LP `1.272–2.345`, LP+2 `1.052–1.618`, LP+4 `0.9547–1.463`.
  - **Honesty check:** `0/9` polynomial instances achieved certified excess $< 10^{-7}$ at $r \le 6$.
- **Fixed-residual toy saturation (`o2_toy_saturation_witness.csv`):** 2-period fixed quadratic residual: SOS repair is exact `0`, Bernstein $r/2$-th control point equals $-1/(r-1)$ across all 8 even degrees.

---

## 3. O3: Dual Regularity Audit (`results/oral_upgrade/o3_*.csv`, `summary_o3.csv`)
- **Scope:** `60` fits (`30 optimal`, `30 optimal_inaccurate`), 4 families $\times$ 5 horizons ($T \in \{2,3,4,6,8\}$) $\times$ 3 degrees, $\lambda = 10^{-5}$.
- **S1 ($r=10$, full-box Lobatto grid lower bounds):**
  - $T=2$: $\sum\|\alpha'\|=143.5$, $\max\|\alpha''\|=3605$, $\max\|\nabla U\|=94.51$, $\max\|\nabla^2 U\|=1202$, $\max\|\partial_x h\|=1044$, $\sum\|\alpha\|_1=7.769$, concave-envelope $xx=1868$.
  - $T=3$: `363.2`, `4487`, `6258`, `1.226e+05`, `8694`, `13.34`, `3313`.
  - $T=4$: `159.9`, `978.5`, `1.377e+04`, `3.161e+05`, `1636`, `11.5`, `2202`.
  - $T=6$: `129.3`, `683.5`, `6570`, `8.438e+04`, `1069`, `10.15`, `1099`.
  - $T=8$: `173`, `1640`, `5063`, `3.522e+04`, `1206`, `7.01`, `2489`.
- **Conclusion:** Full-box derivative norms are non-monotone in $T$ due to support-exterior oscillations; uniform $O(1)$ and unconditional $C^{1,1}$ dual regularity remain explicit assumptions and open problems.

---

## 4. O4: Same-Weights Chain-Neural vs. Full-Path Neural vs. Chain-SOS (`results/oral_upgrade/o4_*.csv`, `summary_o4.csv`)
- **Scope:** `36` tuning runs (`trained`) + `720` comparison rows (`390 optimal`, `240 trained`, `90 optimal_inaccurate`) across `H1-cont`, `H2a`, `S1`, $T \in \{3,4\}$, $n \in \{0, 5000\}$, 10 paired seeds; local 3D covering uses `35,937` nodes/block.
- **Pooled Medians (`summary_o4.csv`):**
  - $n=0$ (exact): `chain_neural` raw `0.3881`, PGD `0.07013`, repair `1.23`, cert `1.803`, cap `0.925`, verify `0.5942 s`; `full_path_neural_same_weights` repair `0.4694`, cert `0.9978`, cap `0.925`, verify `6.062 s`; `lp0` cert `0.2771`, verify `0.003955 s`; `schmudgen` cert `0.2299`, repair `4.107e-05`, verify `0.02186 s`.
  - $n=5000$: `chain_neural` raw `0.3866`, PGD `0.07061`, repair `1.229`, cert `2.065`, cap `0.925`, verify `0.5938 s`; `full_path_neural_same_weights` repair `0.4704`, cert `1.311`, cap `0.925`, verify `6.035 s`; `lp0` cert `0.3141`, verify `0.003933 s`; `schmudgen` cert `0.2645`, repair `2.233e-06`, verify `0.02189 s`.
- **Per-family $T=3, n=5000$ medians (`o4_chain_neural_comparison.csv`):**
  - `H1-cont`: `chain_neural` `1.9556` (cap `1.0`, ver `0.424 s`), `full_path` `1.2256` (cap `1.0`, ver `0.259 s`), `lp0` `0.4243`, `schmudgen` `0.3638` (ver `0.0181 s`).
  - `H2a`: `chain_neural` `1.4132` (cap `0.25`), `full_path` `0.9815` (cap `0.25`), `lp0` `0.2029`, `schmudgen` `0.0733` (ver `0.0221 s`).
  - `S1`: `chain_neural` `1.8997` (cap `0.925`), `full_path` `1.1538` (cap `0.925`), `lp0` `0.3361`, `schmudgen` `0.2884` (ver `0.0203 s`).

---

## 5. O5: `H1-long` Equal-Accuracy Scaling, Tightened `H1-cont` Brackets & Pure Statistical Slopes (`results/oral_upgrade/o5_*.csv`, `summary_o5_*.csv`)
- **`H1-long` (`o5_h1_long_degrees.csv`, `o5_h1_long_equal_accuracy.csv`, `summary_o5_horizon.csv`, 81 runs: 77 optimal, 4 opt_inacc):**
  - Support radius $\le 215/256$ for all $T \in \{2,4,8,12,16,32\}$; static gap `20.61%–24.59%`, zero-crossing `29.57%–37.14%`.
  - Equal-accuracy hits (5% / 2% / 1% relative excess, $r \le 10$):
    - $T=2$ ($V^*=0.4877$): Schm. `4/4/4`, Put. `4/4/4`, LP `–/–/–`; $r=6$ time `0.19/0.17/0.08 s`.
    - $T=4$ ($V^*=0.4414$): Schm. `4/4/4`, Put. `4/4/4`, LP `–/–/–`; $r=6$ time `0.85/0.73/0.39 s`.
    - $T=8$ ($V^*=0.4436$): Schm. `4/4/6`, Put. `4/4/6`, LP `–/–/–`; $r=6$ time `1.98/1.66/1.54 s`.
    - $T=12$ ($V^*=0.4441$): Schm. `4/6/6`, Put. `4/6/6`, LP `–/–/–`; $r=6$ time `3.29/2.64/3.26 s`.
    - $T=16$ ($V^*=0.4449$): Schm. `4/6/6`, Put. `4/6/6`, LP `–/–/–`; $r=6$ time `4.87/3.80/6.13 s`.
    - $T=32$ ($V^*=0.4453$, fixed degree): $r=6$ time `16.85/11.78/19.87 s` (Putinar `0.126 s` verify, Schmüdgen `0.165 s` verify, relative gap `0.384%` at $r=6$!).
  - Chain-SOS achieves `15/15` equal-accuracy hits (Putinar and Schmüdgen) across $T \le 16$ at $r^* \in \{4, 6\}$ (`0.17–4.87 s`), while Chain-Bernstein LP achieves `0/15` hits.
  - Measured Clarabel wall-clock log-slope in $T$: `1.12–1.28` ($r=4$), `1.45–2.00` ($r=6$).
- **Tightened `H1-cont` Brackets (`o5_h1_cont_tight_bracket.json`, `summary_o5_cont.csv`, 8 $r=12$ runs: 7 opt, 1 opt_inacc):**
  - $T=3$: feasible $L = 0.329673$, $r=12$ SOS $U = 0.330168$ (`0.150%` width), tightest $U = 0.329839$ (`0.050%` width).
  - $T=4$: feasible $L = 0.279357$, $r=12$ SOS $U = 0.280100$ (`0.266%` width), tightest $U = 0.279556$ (`0.071%` width).
- **Pure Statistical Slopes (`o5_pure_stat_slopes.csv`, `summary_o5_slopes.csv`, 42 revision cells, 5,000 paired bootstraps):**
  - `cheb_l1_robust` (14 cells): median `-0.3942` (range `[-0.4301, -0.1829]`, `0/14` CIs contain `-0.5`).
  - `lipschitz_w1` (14 cells): median `-0.3791` (`[-0.4068, -0.1706]`, `0/14`).
  - `sample_split` (14 cells): median `-0.3762` (`[-0.4238, -0.1764]`, `0/14`).

---

## 6. O6: Calibrated Synthetic Heston Volatility-Smile Benchmark (`results/oral_upgrade/o6_*.csv`, `summary_o6_*.csv`, `o6_replay.json`)
- **Model:** Parameterized synthetic Heston lattice ($\kappa=2, \theta=v_0=0.04, \xi=0.5, \rho=-0.7$, 4 substeps/month, support radius $\le 0.875$, NOT live market quotes).
- **Smile Marginals (`summary_o6_smile.csv`):**
  - Month 4: skew `-0.6945`, excess kurtosis `+0.8458`, IV($K=0.90$) `0.2278`, ATM IV `0.1912`, IV($K=1.10$) `0.1606`.
  - Month 6: skew `-0.7037`, excess kurtosis `+0.9677`, IV($K=0.90$) `0.2206`, ATM IV `0.1873`, IV($K=1.10$) `0.1604`.
  - Across all 10 horizon-month records: `10/10` negative skew, `8/10` positive excess kurtosis.
- **Reference Brackets (`o6_reference.csv`):**
  - $T=4$ `straddle`: `[0.065355, 0.069078]` (SOS upper `0.077220`); $T=4$ `band`: `[0.085438, 0.114594]`.
  - $T=6$ `straddle`: `[0.074981, 0.079858]` (SOS upper `0.088624`); $T=6$ `band`: `[0.077410, 0.114633]`.
- **520-Run Benchmark (`summary_o6_risk.csv`, $T \in \{4,6\}$, $n \in \{1\text{k}, 5\text{k}\}$, 10 seeds; 360 opt, 80 trained, 40 analytic, 40 opt_inacc):**
  - **Coverage:** `440/440` certified runs cover the reference upper bound; uncertified `projected_plugin` covers only `42/80` (`2/40 = 5%` on `band`, `40/40` on `straddle`).
  - **`band` (non-convex, cap `0.15`) medians:** `sample_split` `0.1449` (`40/40`, `1.045 s` sol, `0.0257 s` ver) < `cheb_l1` `0.1460` (`40/40`, `0.974 s`, `0.0254 s`) < `chain_bernstein` `0.1500` (`40/40`) = `static_only` `0.1500` (`40/40`) < `chain_neural` `2.511` (`40/40`, `6.03 s` sol, `1.014 s` ver); uncertified `projected_plugin` `0.1136` (`2/40` coverage!).
  - **`straddle` (convex) medians:** `sample_jensen` `0.08752` (`40/40`) < `sample_split` `0.1202` (`40/40`) < `cheb_l1` `0.1508` (`40/40`) < `static_only` `0.1707` (`40/40`) < `chain_bernstein` `0.2917` (`40/40`) < `chain_neural` `7.282` (`40/40`); uncertified `projected_plugin` `0.08268` (`40/40`).
- **Standalone Zero-Solver Replay (`o6_replay.json`):** `witness_smile_sample.json` replays under `python3 -S` to `0.1679700865861181348935470947921600040842034329253595070` with `0.0` local and `0.0` global path PGD violation (100,000 random pts/box, 200 PGD starts).
- **Test Suite (`results/oral_upgrade/pytest.md`):** `64 passed, 17 warnings in 7.24s`.
