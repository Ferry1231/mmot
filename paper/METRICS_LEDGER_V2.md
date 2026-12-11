# Verified Metrics Ledger v2 (`paper/METRICS_LEDGER_V2.md`)

Single source of truth for all numbers cited in the revised ICML 2027 manuscript. Every value below is extracted verbatim from read-only archives under `results/` and `results/revision/` (commit `4955f3d`). **Never approximate or extrapolate.**

---

## 0. Verification, Integrity & Implementation Provenance

- **Test suite:** `45 passed` (`results/revision/r1_tests.log`; includes `test_strict_audit_fail_closed`, `test_strict_audit_exact_rounding`, `test_strict_audit_no_fallback`, `test_multi_branch_payoffs`, `test_h1_cont_moments_and_witness`, `test_chain_bernstein_lp`, `test_standalone_witness_replay`).
- **Sealed archive integrity:** `60` original files under `results/` unchanged (`results/revision/archive_audit_before.json` vs `archive_audit_after.json`); total baseline files under `results/` = `988` (SHA-256 snapshotted before paper revision).
- **Strict verification (`mmot_sos/certifier.py`, `strict_audit=True`):**
  - Fail-closed: catches `(ValueError, ArithmeticError, LinAlgError)` and returns `status="verification_failed"`, `fallback=False`.
  - Exact dyadic rational evaluation of empirical moments $\hat m_{t,k}$ and rational strikes $\kappa$.
  - Tracks actual upward-rounded cash shift $\Delta_b^{\mathrm{act}} = \mathrm{fl}_{\uparrow}(\alpha_{b,0} + \Delta_b) - \alpha_{b,0}$ in exact `Fraction` arithmetic, plus 55-digit `ROUND_CEILING` decimal rounding.
  - Statistical radii computed via 55-digit outward `ROUND_CEILING` arithmetic (`D = ceil(1/delta)`, `.ln().next_plus()`, `.sqrt().next_plus()`):
    - Chebyshev-$\ell_1$ radius: $\varepsilon_{n,\delta} = \sqrt{\frac{2\ln(2Tr/\delta)}{n}}$ (`cheb_l1_robust`).
    - DKW-$W_1$ radius: $\eta_{n,\delta} = \sqrt{\frac{2\ln(2T/\delta)}{n}}$ (`lipschitz_w1`).
    - Holdout sample-split slack: $\sqrt{\frac{\ln(1/\delta)}{2 n_{\mathrm{eval}}} \sum_{t=1}^T (2\|\hat\alpha_{t,1:r}\|_1)^2}$ (`sample_split`, $n_{\mathrm{eval}} = \lfloor n/2 \rfloor$).
    - Sample-Jensen bound: $\frac{1}{nT}\sum_{t,i} |X_t^{(i)} - \kappa| + (1+|\kappa|)\sqrt{\frac{\ln(1/\delta)}{2nT}}$ (60-digit `ROUND_CEILING`).
- **4 Standalone Zero-Solver Witness Replays (`python3 -S`, stdlib-only, no site-packages, no optimizer):**
  - `witness_h1_exact.json`: objective `0.3272586013800372526740264721242510589806538231203748846`, local viol `0.0`, global PGD viol `0.0`.
  - `witness_h1_sample.json`: objective `0.3642845170433856241212345373275508975589989828094561762`, local viol `0.0`, global PGD viol `0.0`.
  - `witness_h1_cont_sample.json`: objective `0.3648060412347643033237521852934573288441232002197390485`, local viol `0.0`, global PGD viol `0.0`.
  - `witness_h2a_exact.json`: objective `0.02692032360199222979934455730575326899440408157104798193`, local viol `0.0`, global PGD viol `0.0`.
  - Exact 55-digit decimal match between `r3_stdlib_replay.jsonl` and `r3_witness_replay.jsonl` across all 4 files.

---

## 1. E0 — Family A Provenance & Static-Bound Audit (`results/revision/e0_familyA_baselines.csv`, `e0_reference_provenance.md`)

- **Exact rational Jensen vs archived continuous brackets (6 cells: $T\in\{2,3,4\}$, $\kappa\in\{0,0.15\}$):**
  - Exact Jensen matches archived continuous upper brackets within `3.52e-17` (archived upper brackets cover outward).
  - Exact Jensen values ($T=2,3,4$ at $\kappa=0$): `0.194801` ($T=2$), `0.195944` ($T=3$), `0.197074` ($T=4$) [averaged with $\kappa=0.15$ across both strikes in table above: `0.131218`, `0.132363`, `0.133497`].
- **1D Univariate Static SOS audit:** `3,640/3,640` new solves verified (`100%` pass).
- **Finite-sample Family A ($\kappa=0.15$, $n=5{,}000$, $r=8$, 30 paired seeds, Chebyshev-$\ell_1$):**
  - $T=3$: Sample Jensen mean `0.111236` (median `0.111414`), 1D Univariate Static SOS `0.152580`, Archived Chain-SOS `0.151496`.
  - $T=4$: Sample Jensen mean `0.111322` (median `0.111323`), 1D Univariate Static SOS `0.154822`, Archived Chain-SOS `0.153517`.
- **Framing rule:** Family A is a **controlled statistical/degree-decoupling benchmark** where exact static Jensen is already tight for $V^*(\mu)$; genuinely dynamic martingale structure is benchmarked on `H1`, `H1-cont`, `H2a`, and `H2b`.

---

## 2. E1 — Hard Dynamic Benchmarks (`H1`, `H1-cont`, `H2a`, `H2b`) (`e1_hard_exact_sweep.csv`, `e1_reference_brackets.json`, `e1_h1_cont_references.json`, `e1_tiebreak_check.csv`)

### 2.1 Discrete Exact-Reference Families ($L = U$, 7/7 Exact Rational Primal/Dual LP Witnesses)
Dynamic Chain-SOS values below are for $r=10$, Schmüdgen, $\lambda=0$ (`e1_hard_exact_sweep.csv`):

| Family | Payoff $c(x)$ | $T$ | Exact $V^*(\mu)$ ($L=U$) | Coupling Spread | Static Gap | Exact Jensen | Static-Only SOS ($r=10$) | Chain-SOS ($r=10$) | Excess ($V_{\mathrm{SOS}}-U$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `H1` | $|S_T|$ (zero-crossing straddle) | 3 | `1151/3520` (`0.326989`) | `0.01042` | `26.0%` | `211/512` (`0.412109`) | `0.412111` | `0.327054` | `0.000065` |
| `H1` | $|S_T|$ | 4 | `31177/112640` (`0.276784`) | `0.01722` | `32.8%` | `753/2048` (`0.367676`) | `0.367679` | `0.277868` | `0.001084` |
| `H1` | $|S_T|$ | 6 | `2407793/11827200` (`0.203581`) | `0.01404` | `42.1%` | `889/3072` (`0.289388`) | `0.289391` | `0.204475` | `0.000894` |
| `H2a` | $(1/4 - |S_T|)_+$ (butterfly, cap `0.25`) | 3 | `559/21504` (`0.025995`) | `0.00321` | `661.4%` | n/a (non-convex) | `0.199545` | `0.026297` | `0.000302` |
| `H2a` | $(1/4 - |S_T|)_+$ | 4 | `905/28672` (`0.031564`) | `0.00269` | `630.2%` | n/a | `0.233272` | `0.035001` | `0.003437` |
| `H2b` | $\min(1/4, |S_T|)$ (capped straddle, cap `0.25`) | 3 | `4651/24576` (`0.189250`) | `0.01130` | `24.2%` | n/a | `0.235111` | `0.189832` | `0.000582` |
| `H2b` | $\min(1/4, |S_T|)$ | 4 | `34329/194560` (`0.176444`) | `0.01479` | `32.8%` | n/a | `0.235169` | `0.180037` | `0.003593` |

- `H1` strict zero-crossing probability across martingale paths: `48.0%` ($T=3$), `56.3%` ($T=4$), `68.7%` ($T=6$).
- **E1 tie-break ablation ($\lambda = 10^{-5}$ vs $\lambda = 0$, 62 pairs across `H1`, `H2a`, `H2b`):**
  - Max nonconstant static $\ell_1$ norm drops across all 3 families:
    - `H1`: `8545.8` $\to$ `37.1` (strict `optimal` improves `7/26` $\to$ `19/26`).
    - `H2a`: `13607.1` $\to$ `77.9` (strict `optimal` drops `2/18` $\to$ `0/18`; max repair increases `0.000781` $\to$ `0.002310`).
    - `H2b`: `20849.4` $\to$ `146.0`.

### 2.2 Continuous Smooth-Density Family `H1-cont` (`e1_h1_cont_references.json`, `e1_h1_cont_check.csv`)
- **Construction:** $X_t = D_t + U$ where $D_t$ follows the `H1` discrete martingale and $U = (2B - 1)/25$ with $B \sim \mathrm{Beta}(5,5)$ independent of $D$.
- **Exact regularity:** **Globally $C^3$** ($C^{3,1}$, $C^\infty$ on interior of each support band; 4th derivative jumps at band endpoints — **NEVER claim global $C^4$**). Maximum support radius: `1439/1600 = 0.899375` $\subset [-1,1]$.
- **$T=3$:** Certified reference bracket `[0.326989, 0.330499]` (relative width `1.07%`; refined spline upper `0.332578`), Exact Jensen `0.412520`, static gap `24.7%` (Jensen gap `24.8%`), Chain-SOS ($r=8$) `0.330499`, Static-Only SOS ($r=8$) `0.413459`, Chain-Bernstein LP ($r=8$) `0.386133`.
- **$T=4$:** Certified reference bracket `[0.276784, 0.280210]` (relative width `1.24%`; refined spline upper `0.283272`), Exact Jensen `0.367983`, static gap `31.2%`, Chain-SOS ($r=10$) `0.280210`, Static-Only SOS ($r=10$) `0.368067`, Chain-Bernstein LP ($r=10$) `0.330402`.

---

## 3. E2 — Chain-Bernstein LP vs Chain-SOS (`results/revision/e2_bernstein_lp.csv`)

- **96 non-degenerate matched pairs** across `H1`, `H2a`, `H2b`, `A`: Chain-SOS beats Chain-Bernstein LP **96–0–0** (win/tie/loss; 0 exceptions). (At $r=4,6$, the theorem-matched degree $m = 2\lfloor d_{\mathrm{cert}}/8\rfloor = 0$ is degenerate.)
- **Exact, same-degree (32 pairs):** `32 / 0 / 0`, median relative gap `(LP - SOS)/U = +46.37%`, median solve `0.527s` (LP) vs `2.052s` (SOS), LP verify `0.004s`.
- **Exact, theorem-matched (16 pairs):** `16 / 0 / 0`, median `+241.06%`, median solve `0.042s` (LP) vs `11.620s` (SOS), LP verify `0.003s`.
- **Sample ($n=5{,}000$, seed 0), same-degree (32 pairs):** `32 / 0 / 0`, median `+62.48%`, median solve `0.533s` (LP) vs `1.477s` (SOS), LP verify `0.004s`.
- **Sample ($n=5{,}000$, seed 0), theorem-matched (16 pairs):** `16 / 0 / 0`, median `+223.53%`, median solve `0.046s` (LP) vs `9.849s` (SOS), LP verify `0.002s`.

---

## 4. E3A — Finite-Sample Statistical Certification (`e3_stats_upgraded.csv`, `e3_stats_summary.csv`, `results/exp2/summary.csv`)

- **Upgraded E3A sweep:** `11,360` total rows ($\delta = 0.05$; 30 seeds on Family A, 20 seeds on `H1`, `H1-cont`, `H2a`; $n \in \{200, 1000, 5000, 20000\}$; $r \in \{4, 6, 8\}$; $T \in \{3, 4\}$).
- **Overall observed coverage of reference upper bound (`e3_stats_summary.csv`):**
  - **Certified methods (`100%` observed across every cell):**
    - `cheb_l1_robust`: `1200/1200`, `lipschitz_w1`: `1200/1200`, `sample_split`: `1200/1200`, `chain_bernstein_lp_l1`: `1200/1200`, `static_only_sos_l1`: `1200/1200`, `convex_order_proj_cert`: `1200/1200`, `moment_static_sos_l1`: `880/880`, `sample_jensen`: `880/880`.
    - Exact two-sided 95% Clopper–Pearson lower endpoint: **`0.8843`** for `30/30` cells; **`0.8316`** for `20/20` cells (theoretical target $1 - \delta = 0.95$).
  - **Uncertified plug-in baselines fail:**
    - `common_mean_plugin`: `1103/1200` available (`68` unbounded + `18` unbounded_inaccurate + `11` solver_error), `955/1200` covered (`11/20 = 55%` on `H1-cont T=3 r=8 n=20000`, CP95 low `0.315`).
    - `convex_order_proj_plugin`: `1134/1200` covered (`12/20 = 60%` on `H1-cont T=3 r=8 n=20000`, CP95 low `0.361`).
    - `convex_order_proj_cert`: covers `1200/1200`, but certified upper bounds blow up to `63.8` (`A T=3`), `381.0` (`H1-cont T=3`), `768.2` (`H1 T=3`), `1,685.6` (`H1 T=4`), and up to `17,222` on `H2a` due to $W_1$ projection displacement $\times$ derivative norm.
- **Key $n = 20{,}000$, $r = 8$ median certified upper bounds (ordering across families):**
  - **`H1-cont` ($T=3$, ref `[0.326989, 0.330499]`):** Sample-Split `0.343350` (mean `0.343385`) $<$ Chebyshev-$\ell_1$ `0.349325` (mean `0.349419`) $<$ DKW-$W_1$ `0.370876` $<$ Chain-Bernstein LP `0.402415` $<$ Sample Jensen `0.417398` $<$ Static-Only SOS `0.430256` $\ll$ Projected-Cert `380.95`.
  - **`H1-cont` ($T=4$, ref `[0.276784, 0.280210]`):** Sample-Split `0.292550` $<$ Chebyshev-$\ell_1$ `0.300054` $<$ DKW-$W_1$ `0.322596` $<$ Chain-Bernstein LP `0.359729` $<$ Sample Jensen `0.3724` $<$ Static-Only SOS `0.3860` $\ll$ Projected-Cert `835.88`.
  - **`H1` ($T=3$, exact `0.326989`):** Sample-Split `0.342577` $<$ Chebyshev-$\ell_1$ `0.348674` $<$ DKW-$W_1$ `0.370474` $<$ Chain-Bernstein LP `0.402200` $<$ Sample Jensen `0.417041` $<$ Static-Only SOS `0.429918`.
  - **`H2a` ($T=3$, exact `0.025995`):** Sample-Split `0.0493` $<$ Chebyshev-$\ell_1$ `0.0534` $<$ DKW-$W_1$ `0.0846` $<$ Chain-Bernstein LP `0.1934` $<$ Static-Only SOS `0.2367`.
  - **`Family A` ($T=3$, $\kappa=0.15$):** Sample Jensen `0.106287` $<$ Sample-Split `0.128314` $<$ Chebyshev-$\ell_1$ `0.135410` $<$ 1D Static SOS `0.136360` $<$ Static-Only SOS `0.139683` $<$ DKW-$W_1$ `0.152770` $<$ Chain-Bernstein LP `0.223606`.
- **Archived Exp 2 degree-decoupling sweep (`results/exp2/stats.csv`, 4,800 rows, $r \in \{4,6,8,10,12\}$):**
  - `24/24` monotone nonincreasing curves in $r$ across all 3 robust estimators ($T\in\{3,4\}$, $n\in\{200,1000,5000,20000\}$).
  - Static $\ell_1$ stability ratio $\|\hat\alpha_{1:12}\|_1 / \|\hat\alpha_{1:4}\|_1 \in [0.75, 1.10]$.
  - Per-run timings (single solve, replacing raw cumulative hours): $r=4$: median `0.149s` (mean `0.141s`); $r=6$: median `0.447s` (mean `0.501s`); $r=8$: median `3.73s` (mean `3.94s`); $r=10$: median `40.5s` (mean `62.6s`); $r=12$: median `804.0s` (mean `914.5s`, verify median `0.352s`).

---

## 5. E3B — Price of Certification (PoC) Pareto (`e3_poc_pareto_summary.csv`, `e3_poc_pareto_raw.csv`, `e3_neural_tuning.csv`)

- **Scope:** `1,398` rows across `A`, `H1`, `H1-cont`, `H2a` ($T \in \{3, 4\}$; exact + 10 seeds at $n = 5{,}000$; $r = 8$).
- **Tuned & Payoff-Capped Neural MOT (`e3_neural_tuning.csv`):** Grid search over penalty $\in \{10, 50, 200, 1000\}$ and steps $\in \{2000, 6000\}$ selected `(penalty=1000, steps=2000)`. Still incurs pre-repair PGD violations `0.038–0.078` and spectral Lipschitz constants `15.4–38.1`, yielding uncapped certified bounds `1.27–1.85` (capped at trivial payoff ceiling `1.0` on straddles / `0.25` on butterfly).
- **Grid LP & Structured Entropic:** Uncertified; suffer large continuous off-grid PGD violations (`0.29–0.95` on hard dynamic families; `4.29` and `88.9` on Family A at $n=5{,}000$).
- **Headline 10-seed $n = 5{,}000$, $T = 3$ medians (`e3_poc_pareto_summary.csv` & `e3_poc_pareto_raw.csv`):**
  - **`H1-cont` ($T=3$, ref `[0.326989, 0.330499]`):**
    - Sample-Split Chain-SOS: cert `0.351985` (excess `[0.0215, 0.0250]`), `2.21s` total, `0.0` PGD viol.
    - Chebyshev-$\ell_1$ Chain-SOS: cert `0.363031` (excess `[0.0325, 0.0360]`), `2.23s` total, `0.0` PGD viol.
    - DKW-$W_1$ Chain-SOS: cert `0.398955`, `1.75s` total, `0.0` PGD viol.
    - Chain-Bernstein LP: cert `0.416587`, `0.64s` total, `0.0` PGD viol.
    - Sample Jensen: cert `0.421739`, `0.12s` total, `0.0` PGD viol.
    - Static-Only Chain-SOS: cert `0.445133`, `2.09s` total, `0.0` PGD viol.
    - Tuned Neural MOT: uncapped `1.8269` / capped `1.0000`, `3.41s` total, pre-repair PGD viol `0.038–0.078`.
  - **`H2a` ($T=3$, exact `0.025995`, cap `0.25`):**
    - Sample-Split Chain-SOS: cert `0.057608` (excess `0.0316`), `2.38s` total.
    - Chebyshev-$\ell_1$ Chain-SOS: cert `0.064433` (excess `0.0384`), `2.33s` total.
    - Chain-Bernstein LP: cert `0.196727`, `0.73s` total.
    - Static-Only Chain-SOS: cert `0.244478`, `2.74s` total.
    - Tuned Neural MOT: uncapped `1.8459` / capped `0.2500`, `3.20s` total.

---

## 6. E4 — Horizon Scaling Through $T = 32$ & Equal-Accuracy Probe (`e4_scaling_extended.csv`, `e4_equal_accuracy.csv`)

- **Family S ($T \in \{2, 4, 8, 16, 32\}$):** Initial radius `0.10`, symmetric steps `0.50/(T-1)` keeping every marginal supported in `[-0.60, 0.60]`.
- **Headline $T = 32$, $r = 6$ metrics (`e4_scaling_extended.csv`):**
  - **Putinar Chain-SOS:** total `14.32s` (`12.76s` solve, `0.130s` verify), peak RSS `3,166 MB`, `11,541` packed Gram entries, max PSD block `20 × 20`, witness JSON `961,694` bytes, max rational bit-length `187`.
  - **Schmüdgen Chain-SOS:** total `24.80s` (`23.00s` solve, `0.171s` verify), peak RSS `6,428 MB`, `12,489` packed Gram entries, max PSD block `20 × 20`, witness JSON `1,056,048` bytes, max rational bit-length `186`.
  - **Chain-Bernstein LP:** total `22.18s` (`0.030s` verify), peak RSS `392 MB`.
  - **Dense SOS:** fails with `memory_limit` (8 GiB cap: $T=8, r=6$; $T=16, r=4$) and `timeout_120s` ($T=16, 32$ at $r=6$; $T=32$ at $r=4$). Nominal $T=32, r=6$ dense instance requires `53,499,026` Gram entries and a `6,545 × 6,545` PSD block.
  - **Structured Entropic (3-point grid, degree-independent, uncertified):** `11.34s` at $T=32$.
  - **Rational bit-length range across all $T \in \{2,4,8,16,32\}$:** `177–199` bits.
- **Equal-accuracy probe (`e4_equal_accuracy.csv`, targets $10\%$ and $5\%$ relative excess, $r \le 10$):**
  - On `H1` ($T = 2, 4, 8$): Putinar & Schmüdgen Chain-SOS hit $\le 10\%$ at $r^* = 2$ (`0.08–0.23s`), and hit $\le 5\%$ at $r^* = 6$ ($T=2$: `0.33s`; $T=4$: `1.55–2.10s`) and $r^* = 4$ ($T=8$: `0.68–0.77s`). Chain-Bernstein LP records `no_certified_hit` across $r \le 10$ on every horizon.
  - On Family S ($T = 4, 8$): neither Chain-SOS nor Chain-Bernstein LP hits $\le 10\%$ within $r \le 10$ against the loose explicit random-walk lower bound (reported transparently to distinguish fixed-degree $O(T)$ storage from fixed-accuracy scaling).

---

## 7. Archived Family B Barrier (`results/exp1/rates.csv`, $T \in \{2, 3, 4\}$, $\kappa = 0$)

- For every even $r \in \{2, 4, 6, 8, 10\}$ and $T \in \{2, 3, 4\}$, $\mu^{+(r)}$ and $\mu^{-(r)}$ share identical exact marginal moments up to degree $r$ (so Chain-SOS outputs identical certified upper bounds on both) while $|V^*(\mu^{+(r)}) - V^*(\mu^{-(r)})| \ge c_B r^{-1}$ with scaled product $r \cdot \mathrm{gap} \to 0.396$.
- Figure 2(b) plots both $|V^*(\mu^{+(r)}) - V^*(\mu^{-(r)})|$ and the SOS residual $V_r^{\mathrm{SOS}} - \max(V^*(\mu^{+(r)}), V^*(\mu^{-(r)}))$ across **all three horizons $T \in \{2, 3, 4\}$**.
