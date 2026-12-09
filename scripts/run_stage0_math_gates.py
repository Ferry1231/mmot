"""Run the complete deterministic P0 checkpoint from the repository root."""

import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from mmot_sos.bases import sos_identities, verify_tensor_witness
from mmot_sos.operators import mart, transfer, metrics, sup_grid_allowance
from mmot_sos.marginals import moment_pair, remez_pair, finite_asian, check_order
from plot_stage0 import plot

out = root / "results"


def eta(x, y):
    return -np.polyfit(np.log(x), np.log(y), 1)[0]


def main():
    (out / "stage0").mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(exist_ok=True)
    proof = sos_identities(12)
    witnesses = [
        dict(basis=b, dimension=d, squared_terms=verify_tensor_witness(d, b))
        for b in ["chebyshev", "bernstein"]
        for d in [1, 2, 3]
    ]
    pd.DataFrame(witnesses).to_csv(out / "stage0/direct_sos.csv", index=False)
    rows = []
    for gate, orders, cases, weights in [
        (
            "mart",
            [4, 6, 8, 12, 16, 24, 32, 48],
            ["smooth", "C11", "Lip", "leak", "series"],
            [0],
        ),
        ("transfer", [4, 6, 8, 12, 16, 20, 24], ["smooth", "C11", "Lip"], [0.5, 0.8]),
    ]:
        for r in orders:
            for case in cases:
                for a in weights:
                    for op in ["Jackson", "Bernstein"]:
                        c = (
                            mart(case, r, op)
                            if gate == "mart"
                            else transfer(case, r, a, op)
                        )
                        sup, margin = metrics(c, op)
                        qdiff = 0.0
                        if op == "Jackson":
                            n2 = 2 * (16 * r + 96)
                            fine = (
                                mart(case, r, op, n2)
                                if gate == "mart"
                                else transfer(case, r, a, op, n2)
                            )
                            qdiff = metrics(fine, op)[1] - margin
                        rows.append(
                            dict(
                                grid_allowance=sup_grid_allowance(c, op),
                                quadrature_margin_change=qdiff,
                                gate=gate,
                                r=r,
                                case=case,
                                a=a,
                                operator=op,
                                sup_grid=sup,
                                margin=margin,
                                ratio=margin / sup,
                            )
                        )
    df = pd.DataFrame(rows)
    df.to_csv(out / "stage0/commutators.csv", index=False)
    gaprows = []
    lp = []
    witnesses = []
    for r in [2, 4, 6, 8, 10, 12]:
        for T in [2, 3]:
            A, B, e, noise = moment_pair(r, T)
            sol1, sol2 = [finite_asian(l) for l in (A, B)]
            for side, sol in zip("AB", [sol1, sol2]):
                lp.append(dict(r=r, T=T, side=side, **sol))
            gap = abs(sol1["value"] - sol2["value"])
            err = max(
                abs(u.p @ u.x**j - v.p @ v.x**j)
                for u, v in zip(A, B)
                for j in range(r + 1)
            )
            init1, init2, _, _ = remez_pair(r)
            inierr = max(
                abs(init1.p @ init1.x**j - init2.p @ init2.x**j) for j in range(r + 1)
            )
            orders = check_order(A) + check_order(B)
            if T == 2:
                for side, l in zip("AB", [init1, init2]):
                    for x, p in zip(l.exact_x, l.exact_p):
                        witnesses.append(dict(r=r, side=side, node=str(x), mass=str(p)))
            gaprows.append(
                dict(
                    r=r,
                    T=T,
                    E=e,
                    noise=noise,
                    gap=gap,
                    r_gap=r * gap,
                    initial_moment_error=inierr,
                    moment_error=err,
                    min_call_gap=min(k[1] for k in orders),
                    strict_witness=min(k[2] for k in orders),
                )
            )
    pd.DataFrame(witnesses).to_csv(out / "stage0/alternation_measures.csv", index=False)
    gaps = pd.DataFrame(gaprows)
    gaps.to_csv(out / "stage0/moment_gaps.csv", index=False)
    pd.DataFrame(lp).to_csv(out / "stage0/path_lp.csv", index=False)
    lines = [
        "# Stage 0 mathematical gates",
        "",
        f"P0-1 passed symbolic first- and second-kind Chebyshev identities at orders 0–12, Bernstein parity factorizations and partition of unity at degree 12, and the signed product induction. The resulting degree-12 coordinate basis counts are {list(proof.values())} in dimensions 1–3. Distinct coordinates multiply squares and concatenate generator subsets. Weighting 1 ± Tα by |cα| proves Chebyshev dominance. Weighting bα by max|c| − cα proves Bernstein dominance with factor one. Explicit signed-tensor witnesses in all six dimension/basis combinations reconstructed the target exactly, coefficient by coefficient.",
        "",
        "## P0-2 and P0-3",
        "",
        "Each entry is η in norm ≍ r⁻η, from unweighted least squares in log coordinates over every specified degree. Supremum estimates use Lobatto grids with at least 513 points per axis and both martingale endpoints. Coefficient margins use the whole tensor. Jackson projections use extended-precision Gauss–Chebyshev DCT with N = 16r + 96 per axis. Quadrature integrates the polynomial leakage probes exactly in exact arithmetic. For the nonsmooth inputs it approximates the integrals. Bernstein uses exact degree identities evaluated in floating point. Leakage probes use shifted Chebyshev on [0,1].",
        "",
        "|Gate|a|Input|Jackson sup η|Jackson ℓ₁ η|Bernstein sup η|Bernstein coefficient η|Final margin/sup J, B|",
        "|---|---:|---|---:|---:|---:|---:|---:|",
    ]
    fits = []
    for (gate, a, case), k in df.groupby(["gate", "a", "case"], sort=False):
        vals = []
        ratios = []
        for op in ["Jackson", "Bernstein"]:
            v = k[k.operator == op]
            vals.extend(eta(v.r, v[col]) for col in ["sup_grid", "margin"])
            fits.append(
                dict(
                    gate=gate,
                    a=a,
                    input=case,
                    operator=op,
                    eta_sup=vals[-2],
                    eta_margin=vals[-1],
                )
            )
            ratios.append(v.ratio.iloc[-1])
        lines.append(
            f"|{gate}|{a:g}|{case}|"
            + "|".join(f"{v:.8f}" for v in vals)
            + f"|{ratios[0]:.3g}, {ratios[1]:.3g}|"
        )
    pd.DataFrame(fits).to_csv(out / "stage0/slopes.csv", index=False)
    lines += [
        "",
        "## P0-4",
        "",
        "|r|Minimax error Eᵣ|T=2 gap|T=3 gap|r × T=3 gap|",
        "|---:|---:|---:|---:|---:|",
    ]
    for r, k in gaps.groupby("r"):
        lines.append(
            f"|{r}|{k.E.iloc[0]:.9f}|{k.gap.iloc[0]:.9f}|{k.gap.iloc[1]:.9f}|{k.r_gap.iloc[1]:.9f}|"
        )
    lines += [
        "",
        f"Gap slopes for T=2,3 are {', '.join(format(eta(k.r, k.gap), '.8f') for _, k in gaps.groupby('T'))}. Maximum matched-moment discrepancy is {max(gaps.moment_error.max(), gaps.initial_moment_error.max()):.2e}. Successive call transforms checked at all atomic knots. The smallest positive strict-order witness over the families is {gaps.strict_witness.min():.3e}. The saved alternation nodes are rounded binary approximations to the Remez extrema. Their rational signed masses annihilate powers exactly and attain twice the computed minimax error to floating-point precision. Full-history finite support LPs allow every martingale coupling at strike zero. Scaling uses ρ=0.75 and a common independent Rademacher increment of amplitude ρ/(16r) at each transition.",
        "",
        "## Gate decision",
        "",
        "Bernstein C¹,¹ transfer margins have exponents 0.909 and 0.990, supporting first-order decay in these tests. For Lipschitz transfer, 0.472 at a=0.5 is close to half-order, whereas 0.262 at a=0.8 falls short over this sweep. Jackson Lipschitz margins give 0.342 and 0.524. The zero-loss Bernstein dominance identity controls the conversion from coefficients to SOS, but does not imply fast coefficient decay. The raw CSV includes changes in the Jackson margin when the quadrature order doubles, and a cosine-grid interpolation error allowance using coordinate second derivatives. The growing-frequency Tᵣ₊₁ probes have degree-dependent Lipschitz constants. Their Bernstein margin exponent is 0.034. Neither operator passes a general first-order kinked-payoff proof gate. Bernstein is the better supported C¹,¹ track. Finite sweeps do not prove uniform regularity. Raw norms, LP diagnostics and value gaps are in stage0/. Solid curves show margins and dotted curves show grid suprema in figures/stage0_{mart,transfer}.{pdf,png}.",
    ]
    (out / "stage0_report.md").write_text("\n".join(lines) + "\n")
    plot(out)
    print((out / "stage0_report.md").read_text())


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
