# Path-dependent martingale transport with direct SOS certificates

The Stage 0 report contains the fitted exponents and the decision for each regularity class. All programs run from this directory with Python 3.10. Set `OPENBLAS_NUM_THREADS=1` and `OMP_NUM_THREADS=1` for parallel sweeps. `MMOT_WORKERS` controls the number of simultaneous experimental fits. Each large degree-12 four-period SDP can require several GiB of memory.

```sh
python3 -m pip install -r requirements.txt
python3 -m pytest -q
python3 scripts/run_stage0_math_gates.py
python3 scripts/run_exp1_rates.py
python3 scripts/run_exp2_stats.py
python3 scripts/run_exp1_tiebreak_ablation.py
python3 scripts/run_exp3_poc.py
python3 scripts/run_exp4_scaling.py
python3 scripts/make_plots.py
python3 scripts/summarize_results.py
```

## Interpreting the numbers

The continuous diffusion starts at a scaled Beta(5,5) variate and adds an independent Rademacher increment of magnitude 1/32 per period. Its support remains strictly inside the box through period 16. Polynomial moments and expectations of piecewise-linear functions are rational integrals. Independent marginal samples use separate reproducible random streams. The Asian payoff uses the arithmetic mean including the initial and terminal prices.

The finite-state reference LP keeps both the current price and the cumulative sum. Rounding the initial continuous law changes the marginal problem. The continuous comparison also includes an exact lower bound from the feasible Rademacher diffusion and an exact upper bound from the triangle inequality applied to each path. In the rate and statistical tables, `reference` is the grid estimate, and `excess_lower` and `excess_upper` propagate the continuous reference interval. For atomic alternatives the LP works directly on their supports. A common call-potential equality barrier prevents crossing by any martingale. This allows the same finite LP to be solved on each irreducible component.

The empirical unregularized problem has a recession direction whenever two empirical means differ. Add cx to the first static position, subtract cx from the second, add cx to the second-date value polynomial, and add c to the first hedge. Every pathwise inequality remains identical, while the objective changes by c times the difference of the two means. This gives an analytic unboundedness certificate. Robust fitting on the first half of the sample makes the sample-split estimator well defined. Its held-out independent marginal observations allow Hoeffding with total squared range bounded by the sum of the squared period ranges.

The coefficient verifier treats every binary solver output as an exact rational. It reconstructs the local residuals using rational coefficient maps, checks the shifts using exact dyadic Cholesky residuals and Gershgorin, then rounds each static cash repair upward. The terminal branches share one cash repair. Derivative constraints have separate repairs to their Lipschitz constants. Each saved decimal objective is rounded toward positive infinity. The floating plotting columns may round to nearest. A pathwise SOS certificate uses exact expectations or the stated statistical confidence procedure to obtain its population price interpretation.

The grid and entropic baselines extend static potentials by linear interpolation and constant boundary extension. Hedges interpolate in both price and accumulated sum. For finite samples the grid fits a nonnegative initial mass vector to all period histograms under the known binomial transition kernel, enforcing convex order. The neural model uses fully connected ReLU potentials, values and hedges. Its separate global repair covers a dyadic path grid with a Lipschitz bound from the network weight matrices. A simultaneous Wasserstein allowance covers empirical static expectations. The PGD adjustment only measures an observed violation.

## Mathematical scope

For an atomic lower-bound pair, convex order and equality of the moments are preserved under a common bounded martingale spread. The initial absolute-value gap is twice the minimax error, scaled by ρ. For any admissible martingale with these marginals, E[(Xₜ−X₁)²] equals the difference of second moments and is (t−1)σ². Jensen and Cauchy–Schwarz therefore bound the change in Asian value from E|X₁| by σ times the mean of √(t−1) over dates. Taking σ=ρ/(16r) preserves a positive multiple of the classical Bernstein approximation gap for the tested fixed horizons.

A separate two-point experiment gives the statistical information limit. Mix two symmetric initial laws at ±1/4 and ±3/4 with weights p and 1−p. Add independent symmetric increments small enough that the signs of both components stay fixed over the horizon. These marginals have strict convex order. The constructed coupling attains the triangle upper bound, giving Asian value p/4+(1−p)3/4 at strike zero. Choose p=1/2±c/√(nT). Observing a marginal is a randomization of the component label. The KL divergence between the two experiments is at most nT times the Bernoulli KL divergence, which stays bounded for fixed small c. Pinsker and the two-point testing inequality give a constant multiple of 1/√n in estimation risk for fixed T.

Each order-r, three-coordinate Gram vector has O(r³) entries. The packed Gram storage is O(T r⁶). For the chain, a local equation uses fields at its own date and the next date. After local cone contributions are eliminated, equality blocks couple only to the adjacent date through a shared value polynomial. The two terminal signs and derivative constraints can be grouped with their own date. Reported timings use the actual generic conic backend. Structural sparsity alone gives no linear-time guarantee for that backend.

## Reference construction and independent replay

The continuous price interval uses a positive Bernstein expansion of the initial Beta density on congruent lattice cells. Each component is a lattice random variable plus an independent bounded Beta offset. The discrete LP optimizes the payoff integrated over that offset. The verifier rounds the numerical flow into integer, two-successor, mean-preserving trades. It scales the resulting sublaw until the residual masses are nonnegative and their call curves are ordered at every lattice knot. A martingale for the residual exists by convex order. Its first-date Jensen bound completes the lower witness. For the four-date fine grid, once all continuations are on the same side of the strike, the LP books their conditional affine payoff and merges settled histories with the same current price. Full reduced-cost pricing checks every omitted column. The separate grid estimate is projected into the resulting continuous interval. The tables preserve the unprojected grid value. For Family B, exact rational simplex-basis reconstruction checks the primal and dual prices in each component.

A saved representative certificate can be checked without calling a solver.

```sh
python3 scripts/verify_witness.py
```

Use `--create` to regenerate the witness. After all sweeps, `python3 scripts/summarize_results.py` builds the numerical report. The finite-sample and scaling experiments use strike zero. The PoC comparison uses degrees six and eight and the fixed finite-sample seed 2027. The exact-moment PoC and scaling fits use a training-only coefficient penalty of 10⁻⁴. Certified prices use unpenalized true moments. The compact-coordinate option `ChainSDP(T, r, K, basis="bernstein")` accepts Bernstein basis expectations on [0,1]. It pulls the local positivity problem back to the canonical box by an exact affine change and exposes physical control points with `bernstein_coefficients`. The dual hierarchy uses total certificate degree 2⌈r/2⌉. Product slots whose generator already exceeds that degree have a zero-dimensional multiplier.

The entropic baseline implements state-augmented path-space marginal projections with a conditional martingale tilt and forward/backward messages. Limited-memory quasi-Newton acceleration uses the same log-partition gradient. The neural baseline adapts dual penalization to the Asian Bellman recursion with explicit value functions. [Engström, Källblad and Karlsson](https://epubs.siam.org/doi/10.1137/24M1670573) · [Eckstein, Guo, Lim and Obłój](https://epubs.siam.org/doi/10.1137/19M1286256)

For the Bernstein Bellman transfer, a control point of the composed polynomial is an expectation under the binomial allocation and hypergeometric degree-elevation weights. Conditional on the control-net indices (i,j), the random grid arguments have means j/(2r) and a·i/r+(1−a)·j/(2r). Each coordinate has variance O(1/r) by bounded sampling without replacement and the binomial variance formula. A Lipschitz value function therefore gives an O(1/√r) coefficient bound by Cauchy–Schwarz. A Lipschitz gradient gives O(1/r) by Taylor expansion because the linear term has zero expectation. The coefficient bound transfers directly to the Schmüdgen margin. Applying the smoother estimate to a kinked pricing problem would require the corresponding regularity of the value or dual strategy.

For the theoretical extremal measures before numerical rounding, r times the minimax error for the absolute value tends to about 0.2801695. Combining this with the increment estimate above leaves a positive asymptotic lower constant at T=2,3. The spread amplitude in the experiment depends on r, and the strict-order witness is reported separately for each r. [Bernstein's approximation constant](https://mathworld.wolfram.com/BernsteinsConstant.html)
