# Certified path-dependent MMOT study

## Direct SOS gates

Bernstein has an exact factor-one coefficient dominance identity. Its affine-transfer exponents for the C¹,¹ probe are 0.909 and 0.990. For the Lipschitz probe they are 0.472 and 0.262. The Jackson coefficient exponents for the Lipschitz probe are 0.342 and 0.524. The first-order proof track is supported empirically for the smoother Bernstein transfer. These tests leave first-order decay for general kinked payoffs unresolved. The finite-sweep Asian moment-separation exponents are 0.937 and 0.935 at two and three periods. [Full gate results](stage0_report.md)

## Exact moments and reference accuracy

Each fixed-family fit uses all six degrees. The rate interval propagates the rigorous uncertainty in the continuous price. Both moment-matched alternatives at a given degree share the same SDP objective. Their exact reference prices differ. Across degrees the alternative distributions themselves change.

| T | K | eta | eta_lower | eta_upper |
|---|---|---|---|---|
| 2 | 0 | 0.817888 | 0.816696 | 0.81862 |
| 2 | 0.15 | 1.1848 | 1.18295 | 1.18698 |
| 3 | 0 | 0.757752 | 0.751863 | 0.765063 |
| 3 | 0.15 | 1.15336 | 1.13534 | 1.16135 |
| 4 | 0 | 0.814514 | 0.803584 | 0.823788 |
| 4 | 0.15 | 1.04703 | 1.02916 | 1.06063 |

| T | K | reference | continuous lower | continuous upper |
|---|---|---|---|---|
| 2 | 0 | 0.0999296 | 0.0999196 | 0.0999334 |
| 2 | 0.15 | 0.162493 | 0.162485 | 0.162502 |
| 3 | 0 | 0.101344 | 0.101304 | 0.101405 |
| 3 | 0.15 | 0.1633 | 0.163206 | 0.163321 |
| 4 | 0 | 0.102794 | 0.10271 | 0.102854 |
| 4 | 0.15 | 0.16408 | 0.163981 | 0.164139 |

Across matched cells the repaired Putinar price minus the repaired Schmüdgen price ranged from -0.001079 to 0.00213. The mathematical ordering applies to the exact cone optima. The table reports independently repaired feasible objectives.

The maximum nonconstant static coefficient ℓ₁ norm among the exact-moment solutions was 61777.9. The observed optimizer sequence provides no uniform regularity certificate.

CLARABEL returned 105 optimal and 39 optimal-inaccurate statuses across 144 distinct exact-moment fits. MOSEK was unavailable. The largest exact-study local repair sum was 0.00207138. The saved three-period witness needed 2.027e-09 and returned zero observed local and trajectory violation. Independent verification uses exact rational coefficient residuals, Gram shifts and local cash additions. [Rates](exp1/rates.csv) · [Witness verification](exp1/witness_verification.json)

## Support-exterior tie-break ablation

The initial support radius is 0.4 and the date-t radius is 0.4 + (t−1)/32. The ℓ₁ penalty controls coefficients over the full certified box. It enters training only. Both prices use true unpenalized population moments. The repaired price includes the independently verified local cash corrections. Strict decrease is checked at every adjacent pair from r=4 through r=12 for each horizon and strike.

| lambda | r12 max l1 | r12 max repair | r12 optimal of 4 | optimal of 20 | strictly decreasing of 4 |
|---|---|---|---|---|---|
| 0 | 25289.8 | 0.00121597 | 0 | 8 | 2 |
| 1e-05 | 29.9888 | 3.38601e-05 | 4 | 14 | 4 |
| 0.0001 | 4.51647 | 1.29967e-05 | 4 | 14 | 4 |

[All 60 ablation rows](exp1/tiebreak_ablation.csv) · [Interim diagnostics with Family A raw slopes and Family B information gaps](interim_summary.md)

## Independent marginal samples

Each setting uses 30 seeds and δ = 0.05. The unregularized estimator has an unbounded empirical objective in all 1,200 fits because unequal sample means allow cash-neutral linear positions with a negative objective slope. The sample-split estimator uses robust fitting on its training half. A 90% Student interval accompanies each mean excess. Coverage below uses the continuous upper reference, so a successful comparison also covers the unknown population value.

| mode | minimum_coverage | maximum_coverage | groups |
|---|---|---|---|
| cheb_l1_robust | 1 | 1 | 40 |
| empirical_unreg | 0 | 0 | 40 |
| lipschitz_w1 | 1 | 1 | 40 |
| sample_split | 1 | 1 | 40 |

For cheb_l1_robust, the ratio of the mean coefficient ℓ₁ norm at degree 12 to its value at degree 4 ranged from 0.753 to 0.934 across horizons and sample sizes. Mean excess was nonincreasing across all five degrees in 8/8 settings.

For lipschitz_w1, the ratio of the mean coefficient ℓ₁ norm at degree 12 to its value at degree 4 ranged from 0.798 to 1.1 across horizons and sample sizes. Mean excess was nonincreasing across all five degrees in 8/8 settings.

For sample_split, the ratio of the mean coefficient ℓ₁ norm at degree 12 to its value at degree 4 ranged from 0.763 to 0.991 across horizons and sample sizes. Mean excess was nonincreasing across all five degrees in 8/8 settings.

| n | r | mode | mean | median | ci90_lo | ci90_hi | l1 | derivative_norm |
|---|---|---|---|---|---|---|---|---|
| 200 | 4 | cheb_l1_robust | 0.197627 | 0.197483 | 0.197046 | 0.198208 | 0.625749 | 3.2472 |
| 200 | 4 | lipschitz_w1 | 0.363127 | 0.36325 | 0.362759 | 0.363496 | 0.518929 | 1.25719 |
| 200 | 4 | sample_split | 0.163241 | 0.163279 | 0.158154 | 0.168328 | 0.581612 | 2.81876 |
| 200 | 12 | cheb_l1_robust | 0.17197 | 0.17212 | 0.171141 | 0.172798 | 0.582111 | 2.44927 |
| 200 | 12 | lipschitz_w1 | 0.260209 | 0.26083 | 0.259555 | 0.260863 | 0.566814 | 1.05945 |
| 200 | 12 | sample_split | 0.126569 | 0.117332 | 0.120102 | 0.133037 | 0.573878 | 2.15531 |
| 20000 | 4 | cheb_l1_robust | 0.0415267 | 0.0415425 | 0.0414285 | 0.0416249 | 0.827676 | 5.78436 |
| 20000 | 4 | lipschitz_w1 | 0.0722422 | 0.0722375 | 0.0721695 | 0.0723149 | 0.755923 | 2.01579 |
| 20000 | 4 | sample_split | 0.0333046 | 0.0332135 | 0.0331699 | 0.0334393 | 0.809954 | 5.60471 |
| 20000 | 12 | cheb_l1_robust | 0.0299764 | 0.0299626 | 0.0298827 | 0.0300702 | 0.623321 | 6.1036 |
| 20000 | 12 | lipschitz_w1 | 0.042835 | 0.0428127 | 0.042749 | 0.0429209 | 0.603418 | 1.23049 |
| 20000 | 12 | sample_split | 0.0227062 | 0.0226571 | 0.0225811 | 0.0228313 | 0.618218 | 5.26089 |

The 3600 finite fits had maximum repair 0.00351513. A sign-preserving two-component martingale family gives a separate fixed-horizon Le Cam lower bound of order n⁻¹ᐟ² under independent marginal sampling. [Construction](../README.md#mathematical-scope) Even 30 successes in 30 trials have a two-sided exact 95% binomial lower endpoint of about 0.884. [All statistical cells](exp2/stats.csv) · [Grouped estimates](exp2/summary.csv)

## Price of certification

PGD reports an observed lower bound on the repair required. The neural certificate separately covers the full path box with a dyadic grid and spectral-norm bounds. Finite-sample certificates include their statistical allowance.

| T | n | Method | raw_value | pgd_violation | cert_value | poc | certified |
|---|---|---|---|---|---|---|---|
| 3 | 0 | Grid LP | 0.101405 | 0.729167 | — | — | No |
| 3 | 0 | Neural MOT | -0.0200412 | 0.156447 | 1.04488 | 0.943533 | Yes |
| 3 | 0 | SOS exact (r=6) | 0.116158 | 6.21805e-07 | 0.116161 | 0.0148163 | Yes |
| 3 | 0 | SOS exact (r=8) | 0.110872 | 0 | 0.110874 | 0.00952963 | Yes |
| 3 | 0 | Structured entropic | 0.0586888 | 5.17595 | — | — | No |
| 3 | 5000 | Grid LP | 0.0996647 | 0.722756 | — | — | No |
| 3 | 5000 | Neural MOT | -0.0160327 | 0.153961 | 1.28957 | 1.18823 | Yes |
| 3 | 5000 | SOS Chebyshev L1 (r=6) | 0.121229 | 1.53704e-07 | 0.154918 | 0.0535741 | Yes |
| 3 | 5000 | SOS Chebyshev L1 (r=8) | 0.119136 | 1.38654e-06 | 0.151498 | 0.0501536 | Yes |
| 3 | 5000 | SOS Lipschitz W1 (r=6) | 0.129605 | 1.11148e-07 | 0.196455 | 0.095111 | Yes |
| 3 | 5000 | SOS Lipschitz W1 (r=8) | 0.124632 | 3.05465e-07 | 0.18279 | 0.0814462 | Yes |
| 3 | 5000 | Structured entropic | 0.0600281 | 34.3693 | — | — | No |
| 4 | 0 | Grid LP | 0.102854 | 0.557025 | — | — | No |
| 4 | 0 | Neural MOT | -0.0912504 | 0.302068 | 3.15195 | 3.04916 | Yes |
| 4 | 0 | SOS exact (r=6) | 0.117426 | 0 | 0.117429 | 0.0146355 | Yes |
| 4 | 0 | SOS exact (r=8) | 0.112232 | 0 | 0.112237 | 0.00944268 | Yes |
| 4 | 0 | Structured entropic | 0.0380148 | 5.3705 | — | — | No |
| 4 | 5000 | Grid LP | 0.102615 | 0.617188 | — | — | No |
| 4 | 5000 | Neural MOT | -0.0826992 | 0.302905 | 3.77638 | 3.67359 | Yes |
| 4 | 5000 | SOS Chebyshev L1 (r=6) | 0.123341 | 7.78977e-08 | 0.157534 | 0.05474 | Yes |
| 4 | 5000 | SOS Chebyshev L1 (r=8) | 0.120924 | 8.17314e-07 | 0.15384 | 0.0510466 | Yes |
| 4 | 5000 | SOS Lipschitz W1 (r=6) | 0.131737 | 0 | 0.200118 | 0.0973238 | Yes |
| 4 | 5000 | SOS Lipschitz W1 (r=8) | 0.126554 | 0 | 0.186164 | 0.08337 | Yes |
| 4 | 5000 | Structured entropic | 0.0442715 | 38.6985 | — | — | No |

The CSV includes separate solve and verification times and continuous-reference uncertainty in PoC. [Full comparison](exp3/poc_table.csv)

## Horizon scaling

The dense run has a 120-second end-to-end deadline and an 8 GiB per-process memory limit. Packed storage counts independent Gram entries. Zero-dimensional product slots below their generator degree contribute no entries. The order convention caps the local certificate degree at the next even integer at least r. The split terminal blocks share one cash repair.

| T | r | cone | variables | max_psd | gram_floats | wall_seconds | iteration_seconds | verify_seconds | repair |
|---|---|---|---|---|---|---|---|---|---|
| 2 | 4 | putinar | 136 | 6 | 99 | 0.0704978 | 0.000381819 | 0.00548379 | 1.02079e-08 |
| 2 | 4 | schmudgen | 139 | 6 | 102 | 0.0794955 | 0.000364878 | 0.00592583 | 4.52601e-11 |
| 2 | 6 | putinar | 351 | 10 | 291 | 0.104862 | 0.00156673 | 0.00667375 | 2.07553e-06 |
| 2 | 6 | schmudgen | 369 | 10 | 309 | 0.117408 | 0.0016391 | 0.00786021 | 2.62882e-06 |
| 4 | 4 | putinar | 374 | 10 | 269 | 0.131569 | 0.00127491 | 0.00853601 | 8.162e-07 |
| 4 | 4 | schmudgen | 383 | 10 | 278 | 0.148635 | 0.00128759 | 0.00988391 | 2.18761e-07 |
| 4 | 6 | putinar | 1225 | 20 | 1041 | 1.18592 | 0.0180433 | 0.0141653 | 3.01171e-06 |
| 4 | 6 | schmudgen | 1305 | 20 | 1121 | 0.927253 | 0.021015 | 0.0175781 | 2.91595e-06 |
| 8 | 4 | putinar | 850 | 10 | 609 | 0.266678 | 0.00326178 | 0.0154608 | 9.05437e-09 |
| 8 | 4 | schmudgen | 871 | 10 | 630 | 0.364156 | 0.00327559 | 0.0217628 | 2.94935e-08 |
| 8 | 6 | putinar | 2973 | 20 | 2541 | 1.61786 | 0.047908 | 0.0307421 | 1.30219e-06 |
| 8 | 6 | schmudgen | 3177 | 20 | 2745 | 1.89703 | 0.0536257 | 0.0387663 | 1.7775e-06 |
| 16 | 4 | putinar | 1802 | 10 | 1289 | 0.632028 | 0.00725367 | 0.0306006 | 3.48764e-08 |
| 16 | 4 | schmudgen | 1847 | 10 | 1334 | 0.925282 | 0.00736081 | 0.0409814 | 2.22392e-07 |
| 16 | 6 | putinar | 6469 | 20 | 5541 | 3.92984 | 0.119256 | 0.0635479 | 1.21873e-06 |
| 16 | 6 | schmudgen | 6921 | 20 | 5993 | 5.05646 | 0.1331 | 0.0786592 | 1.0221e-06 |

Dense degree 4 resource or solver exits: T=12 (timeout_120s), T=16 (memory_limit).

Dense degree 6 resource or solver exits: T=6 (timeout_120s), T=8 (memory_limit), T=12 (memory_limit), T=16 (timeout_120s).

| method | status | cells |
|---|---|---|
| Chain SOS (Putinar) | optimal | 5 |
| Chain SOS (Putinar) | optimal_inaccurate | 9 |
| Chain SOS (Schmudgen) | optimal | 8 |
| Chain SOS (Schmudgen) | optimal_inaccurate | 6 |
| Dense SOS | memory_limit | 3 |
| Dense SOS | optimal | 4 |
| Dense SOS | optimal_inaccurate | 4 |
| Dense SOS | timeout_120s | 3 |
| Structured entropic | converged | 14 |

The chain shares value-polynomial coefficients only between neighboring dates. Its local Schur block graph has temporal bandwidth one. A fixed-order interior date adds a fixed number of Gram entries. The order dependence of that count is O(r⁶). [Complete scaling data and solver iteration logs](exp4/scaling.csv)

## Figures

[Certificate rates](figures/fig1_rates.pdf) · [Statistical rates and regularity](figures/fig2_stats_decoupling.pdf) · [Four-period statistical results](figures/fig2_stats_decoupling_T4.pdf) · [Price of certification](figures/fig3_poc.pdf) · [Horizon scaling](figures/fig4_scaling.pdf)
