# Stage 0 mathematical gates

P0-1 passed symbolic first- and second-kind Chebyshev identities at orders 0–12, Bernstein parity factorizations and partition of unity at degree 12, and the signed product induction. The resulting degree-12 coordinate basis counts are [13, 169, 2197] in dimensions 1–3. Distinct coordinates multiply squares and concatenate generator subsets. Weighting 1 ± Tα by |cα| proves Chebyshev dominance. Weighting bα by max|c| − cα proves Bernstein dominance with factor one. Explicit signed-tensor witnesses in all six dimension/basis combinations reconstructed the target exactly, coefficient by coefficient.

## P0-2 and P0-3

Each entry is η in norm ≍ r⁻η, from unweighted least squares in log coordinates over every specified degree. Supremum estimates use Lobatto grids with at least 513 points per axis and both martingale endpoints. Coefficient margins use the whole tensor. Jackson projections use extended-precision Gauss–Chebyshev DCT with N = 16r + 96 per axis. Quadrature integrates the polynomial leakage probes exactly in exact arithmetic. For the nonsmooth inputs it approximates the integrals. Bernstein uses exact degree identities evaluated in floating point. Leakage probes use shifted Chebyshev on [0,1].

|Gate|a|Input|Jackson sup η|Jackson ℓ₁ η|Bernstein sup η|Bernstein coefficient η|Final margin/sup J, B|
|---|---:|---|---:|---:|---:|---:|---:|
|mart|0|smooth|1.64878425|1.65531678|0.93174277|1.01151886|1.16, 1.02|
|mart|0|C11|1.49480538|1.44679814|0.92366543|1.03615151|1.59, 1.04|
|mart|0|Lip|1.64343944|1.38752239|0.94600258|0.98318844|2.1, 1.25|
|mart|0|leak|2.54200476|2.54200476|0.22684503|0.03375250|1, 5.7|
|mart|0|series|1.47102101|1.53935602|1.08785595|1.30977263|1.58, 1.01|
|transfer|0.5|smooth|1.42566497|1.33703484|0.91729393|1.03964231|1.5, 1.05|
|transfer|0.8|smooth|1.43443249|1.37914276|0.94219212|1.04132476|1.13, 1.04|
|transfer|0.5|C11|1.12679996|0.79170779|0.89690094|0.90912971|2.97, 1|
|transfer|0.8|C11|1.22291515|1.02096245|0.99035789|0.99035789|1.65, 1|
|transfer|0.5|Lip|0.73950372|0.34165397|0.47245543|0.47245543|3.61, 1|
|transfer|0.8|Lip|0.86847714|0.52350414|0.36516688|0.26233970|1.97, 2.68|

## P0-4

|r|Minimax error Eᵣ|T=2 gap|T=3 gap|r × T=3 gap|
|---:|---:|---:|---:|---:|
|2|0.125000000|0.178710938|0.175781250|0.351562500|
|4|0.067620899|0.097217534|0.095812930|0.383251718|
|6|0.045929062|0.066116972|0.065191432|0.391148592|
|8|0.034689728|0.049961742|0.049270791|0.394166332|
|10|0.027845119|0.040113142|0.039561631|0.395616306|
|12|0.023247326|0.033493951|0.033034938|0.396419250|

Gap slopes for T=2,3 are 0.93652948, 0.93505488. Maximum matched-moment discrepancy is 2.22e-16. Successive call transforms checked at all atomic knots. The smallest positive strict-order witness over the families is 4.636e-04. The saved alternation nodes are rounded binary approximations to the Remez extrema. Their rational signed masses annihilate powers exactly and attain twice the computed minimax error to floating-point precision. Full-history finite support LPs allow every martingale coupling at strike zero. Scaling uses ρ=0.75 and a common independent Rademacher increment of amplitude ρ/(16r) at each transition.

## Gate decision

Bernstein C¹,¹ transfer margins have exponents 0.909 and 0.990, supporting first-order decay in these tests. For Lipschitz transfer, 0.472 at a=0.5 is close to half-order, whereas 0.262 at a=0.8 falls short over this sweep. Jackson Lipschitz margins give 0.342 and 0.524. The zero-loss Bernstein dominance identity controls the conversion from coefficients to SOS, but does not imply fast coefficient decay. The raw CSV includes changes in the Jackson margin when the quadrature order doubles, and a cosine-grid interpolation error allowance using coordinate second derivatives. The growing-frequency Tᵣ₊₁ probes have degree-dependent Lipschitz constants. Their Bernstein margin exponent is 0.034. Neither operator passes a general first-order kinked-payoff proof gate. Bernstein is the better supported C¹,¹ track. Finite sweeps do not prove uniform regularity. Raw norms, LP diagnostics and value gaps are in stage0/. Solid curves show margins and dotted curves show grid suprema in figures/stage0_{mart,transfer}.{pdf,png}.
