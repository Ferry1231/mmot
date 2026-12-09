# Experiment 2 final pairing and reference audit

The 90-minute rule selected the complete design. Every one of the 40 horizon/degree/sample-size configurations contains seeds 0 through 29. Each of the 1,200 seed groups has all four modes. In particular, T=3, r=12 has all four modes for seeds 16 and 17 at each of the four sample sizes.

The original merged table is preserved in stats.csv.bak. The deterministic synchronization used the Family A strike-zero rows of exp1/rates.csv. All price, error and coverage comparisons in the final table use those brackets.

| T | reference | reference_lower | reference_upper | distinct references before sync |
|---|---|---|---|---|
| 3 | 0.101344 | 0.101304 | 0.101405 | 3 |
| 4 | 0.102794 | 0.10271 | 0.102854 | 3 |

| mode | minimum_coverage | maximum_coverage | groups |
|---|---|---|---|
| cheb_l1_robust | 1 | 1 | 40 |
| empirical_unreg | 0 | 0 | 40 |
| lipschitz_w1 | 1 | 1 | 40 |
| sample_split | 1 | 1 | 40 |

