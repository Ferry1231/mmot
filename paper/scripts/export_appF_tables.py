"""Read-only generator for Appendix F LaTeX tables strictly from results/ and results/revision/ CSVs."""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from fractions import Fraction
from pathlib import Path
import pandas as pd
import numpy as np

REPO = Path(__file__).resolve().parents[2]
RESULTS = REPO / "results"
REV = RESULTS / "revision"
ORAL = RESULTS / "oral_upgrade"
OUT_TEX = REPO / "paper/appendix/appF_experiments.tex"


def parse_frac(v):
    if pd.isna(v):
        return np.nan
    s = str(v).strip()
    return float(Fraction(s)) if "/" in s else float(s)


def fmt(x, prec=6):
    if pd.isna(x):
        return "---"
    return f"{x:.{prec}g}"


def fmt_sci(x):
    if pd.isna(x):
        return "---"
    if x == 0:
        return "0"
    if abs(x) >= 1e-3 and abs(x) < 1e4:
        return f"{x:.5g}"
    s = f"{x:.2e}"
    mant, exp = s.split("e")
    return rf"${mant}\times 10^{{{int(exp)}}}$"


def fmt_sci_always(x):
    if pd.isna(x):
        return "---"
    if x == 0:
        return "$0$"
    s = f"{x:.2e}"
    mant, exp = s.split("e")
    return rf"${mant}\times 10^{{{int(exp)}}}$"


def build_appF():
    lines = []
    lines.append(r"\section{Complete Experimental Tables, Solver Environment, and Diagnostics}")
    lines.append(r"\label{app:experiments}")
    lines.append("")
    lines.append(
        r"All tables in this appendix are exported programmatically and verbatim from read-only CSV and JSON archives under \texttt{results/}, \texttt{results/revision/}, and \texttt{results/oral\_upgrade/}. "
        r"All SDPs were solved in CPU double precision (\texttt{float64}) with single-threaded BLAS using Clarabel~\cite{goulart2024clarabel} (commercial MOSEK was not installed in the compute environment), and all Chain-Bernstein LPs were solved with HiGHS IPM (Clarabel LP fallback). "
        r"All verification uses strict fail-closed exact rational arithmetic (\Cref{prop:chain_duality}(ii)). "
        r"\Cref{tab:appF_namemap} maps the method names used in the main text to their software identifiers."
    )
    lines.append("")

    # Table F.0: Paper Name <-> Code Identifier Map
    lines.append(r"\begin{table}[htbp]")
    lines.append(r"\centering")
    lines.append(r"\caption{Mapping between paper method names and code identifiers in \texttt{mmot\_sos/} and \texttt{results/}.}")
    lines.append(r"\label{tab:appF_namemap}")
    lines.append(r"\begin{footnotesize}")
    lines.append(r"\setlength{\tabcolsep}{5.5pt}")
    lines.append(r"\begin{tabular}{@{}ll@{\hspace{18pt}}ll@{}}")
    lines.append(r"\toprule")
    lines.append(r"Paper name & Code identifier & Paper name & Code identifier \\")
    lines.append(r"\midrule")
    lines.append(r"\MCheb & \texttt{cheb\_l1\_robust} & \MBernLP & \texttt{chain\_bernstein\_lp\_l1} \\")
    lines.append(r"\MLip & \texttt{lipschitz\_w1} & \MStaticSOS & \texttt{static\_only\_sos\_l1} \\")
    lines.append(r"\MSplit & \texttt{sample\_split} & \MUniSOS & \texttt{moment\_static\_sos\_l1} \\")
    lines.append(r"\MCommonMean & \texttt{common\_mean\_plugin} & \MProjPlug\ / Cert. & \texttt{convex\_order\_proj\_plugin} / \texttt{\_cert} \\")
    lines.append(r"\MChainNeural & \texttt{chain\_neural} & \MFullNeural & \texttt{full\_path\_neural\_same\_weights} \\")
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{footnotesize}")
    lines.append(r"\end{table}")
    lines.append("")

    # ------------------------------------------------------------------
    # F.1 Family A Audit, Dynamic Benchmarks, Family B, Tie-Break
    # ------------------------------------------------------------------
    lines.append(r"\subsection{Family~A Static-Bound Audit, Dynamic Benchmarks, and Tie-Break Ablations}")
    lines.append(r"\label{app:exp_e0}")
    lines.append(r"\label{app:exp_e1}")
    lines.append("")
    lines.append(
        r"\paragraph{Family~A static-bound provenance.} "
        r"Exact rational Jensen evaluation matches all six archived continuous upper reference brackets on Family~A ($T \in \{2,3,4\}$, $\strike \in \{0, 0.15\}$) within $3.52\times 10^{-17}$, and all $3{,}640$ univariate static SOS solves pass strict verification. "
        r"At $n=5{,}000, r=8$ ($30$ paired seeds, Chebyshev-$\ell_1$), Sample-Jensen attains $0.111236$ ($T=3$) and $0.111322$ ($T=4$), compared with $0.152580$ / $0.154822$ for Univariate Static SOS and $0.151496$ / $0.153517$ for Chain-SOS. "
        r"Family~A therefore serves as a controlled statistical and degree-decoupling benchmark, whereas dynamic hedging gains are evaluated on H1, H1-cont, H2a, and H2b."
    )
    lines.append("")

    # Exact dynamic sweep summary table (Schmüdgen lambda=0)
    e1 = pd.read_csv(REV / "e1_hard_exact_sweep.csv")
    e1["ref_u"] = e1["ref_upper"].apply(parse_frac)
    sub_e1 = e1[(e1.method == "Chain SOS") & (e1.cone == "schmudgen") & (e1.tie_break == 0.0)].sort_values(["family", "T", "r"])
    lines.append(r"\begin{table}[htbp]")
    lines.append(r"\centering")
    lines.append(r"\caption{Exact-moment dynamic benchmark sweep (H1, H2a, H2b; Schm\"udgen cone, $\lambda=0$). Source: \texttt{results/\allowbreak revision/\allowbreak e1\_hard\_exact\_sweep.csv}.}")
    lines.append(r"\label{tab:appF_e1_hard}")
    lines.append(r"\begin{scriptsize}")
    lines.append(r"\setlength{\tabcolsep}{4pt}")
    lines.append(r"\begin{tabular}{cccrrrrrrl}")
    lines.append(r"\toprule")
    lines.append(r"Family & $T$ & $r$ & Exact $\Vstar$ & $\Vcert$ & Excess & Static $\ell_1$ & Repair & Solve (s) & Status \\")
    lines.append(r"\midrule")
    for _, row in sub_e1.iterrows():
        st = r"\texttt{opt}" if row["status"] == "optimal" else r"\texttt{opt\_inacc}"
        lines.append(
            f"{row['family']} & {int(row['T'])} & {int(row['r'])} & {row['ref_u']:.6f} & "
            f"{row['cert_value']:.6f} & {fmt_sci_always(row['cert_value'] - row['ref_u'])} & "
            f"{row['static_l1_norm']:.2f} & {fmt_sci_always(row['repair'])} & {row['solve_seconds']:.3f} & {st} \\\\"
        )
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{scriptsize}")
    lines.append(r"\end{table}")
    lines.append("")

    # Family B K=0 exact moment-matched pairs (all T=2,3,4)
    r1 = pd.read_csv(RESULTS / "exp1/rates.csv")
    lines.append(r"\begin{table}[htbp]")
    lines.append(r"\centering")
    lines.append(r"\caption{Family~B ($\strike=0$) exact moment-matched pairs $(\mu^{+(r)}, \mu^{-(r)})$ across $T \in \{2,3,4\}$. Both members share identical degree-$r$ moments and identical Chain-SOS certificates. Source: \texttt{results/\allowbreak exp1/\allowbreak rates.csv}.}")
    lines.append(r"\label{tab:appF_exp1_famB}")
    lines.append(r"\begin{scriptsize}")
    lines.append(r"\begin{tabular}{ccrrrrrrr}")
    lines.append(r"\toprule")
    lines.append(r"$T$ & $r$ & $\max \Vstar$ & $\min \Vstar$ & Info.\ gap & Putinar $\Vcert$ & Put.\ res. & Schm\"udgen $\Vcert$ & Schm.\ res. \\")
    lines.append(r"\midrule")
    rb = r1[(r1.family.isin(["B+", "B-"])) & (r1.K == 0)]
    for (T, r), g in rb.groupby(["T", "r"]):
        v_max = g["reference"].max()
        v_min = g["reference"].min()
        gap = v_max - v_min
        p_val = g[(g.family == "B+") & (g.cone == "putinar")]["cert_value"].iloc[0]
        s_val = g[(g.family == "B+") & (g.cone == "schmudgen")]["cert_value"].iloc[0]
        lines.append(
            f"{int(T)} & {int(r)} & {v_max:.6f} & {v_min:.6f} & {gap:.6f} & "
            f"{p_val:.6f} & {fmt_sci_always(p_val - v_max)} & {s_val:.6f} & {fmt_sci_always(s_val - v_max)} \\\\"
        )
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{scriptsize}")
    lines.append(r"\end{table}")
    lines.append("")

    # Tie-break ablation summary
    tb = pd.read_csv(RESULTS / "exp1/tiebreak_ablation.csv").sort_values(["T", "K", "r", "lambda"])
    lines.append(r"\begin{table}[htbp]")
    lines.append(r"\centering")
    lines.append(r"\caption{Support-exterior tie-break ablation on Family~A ($T\in\{2,3\}, \strike\in\{0,0.15\}, r\in\{4,\dots,12\}$, Schm\"udgen; $60$ fits). Source: \texttt{results/\allowbreak exp1/\allowbreak tiebreak\_ablation.csv}. On the dynamic families ($\lambda=10^{-5}$ vs.\ $0$, $62$ pairs), peak static $\ell_1$ similarly drops ($8{,}545.8 \to 37.1$ on H1, $13{,}607.1 \to 77.9$ on H2a, $20{,}849.4 \to 146.0$ on H2b), improving strict solver optimality on H1 ($7/26 \to 19/26$) while increasing peak repair on H2a ($7.81\times 10^{-4} \to 2.31\times 10^{-3}$).}")
    lines.append(r"\label{tab:appF_tiebreak_all}")
    lines.append(r"\begin{scriptsize}")
    lines.append(r"\setlength{\tabcolsep}{3.4pt}")
    lines.append(r"\begin{tabular}{@{}ccc@{\hspace{7pt}}rrr@{\hspace{7pt}}rrr@{\hspace{7pt}}rrr@{}}")
    lines.append(r"\toprule")
    lines.append(r" & & & \multicolumn{3}{c}{$\lambda = 0$} & \multicolumn{3}{c}{$\lambda = 10^{-5}$} & \multicolumn{3}{c}{$\lambda = 10^{-4}$} \\")
    lines.append(r"\cmidrule(lr){4-6}\cmidrule(lr){7-9}\cmidrule(lr){10-12}")
    lines.append(r"$T$ & $\strike$ & $r$ & $\Vcert$ & $\ell_1$ & Repair & $\Vcert$ & $\ell_1$ & Repair & $\Vcert$ & $\ell_1$ & Repair \\")
    lines.append(r"\midrule")
    for (T, K, r), g in tb.groupby(["T", "K", "r"]):
        row_cells = [f"{int(T)}", f"{K:g}", f"{int(r)}"]
        for lam in [0.0, 1e-5, 1e-4]:
            sub = g[np.isclose(g["lambda"], lam)].iloc[0]
            star = "" if sub.status == "optimal" else r"$^\dagger$"
            row_cells.append(f"{sub.cert_value:.6f}{star}")
            row_cells.append(f"{sub.l1:.2f}" if sub.l1 >= 100 else f"{sub.l1:.3f}")
            row_cells.append(fmt_sci_always(sub.repair))
        lines.append(" & ".join(row_cells) + r" \\")
    lines.append(r"\bottomrule")
    lines.append(r"\multicolumn{12}{l}{\footnotesize $^\dagger$Solver exited inaccurately; certificate remains deterministically valid after fail-closed repair.}")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{scriptsize}")
    lines.append(r"\end{table}")
    lines.append("")

    # ------------------------------------------------------------------
    # F.2 Chain-Bernstein LP vs Chain-SOS (96 non-degenerate pairs)
    # ------------------------------------------------------------------
    lines.append(r"\FloatBarrier")
    lines.append(r"\subsection{Chain-Bernstein LP versus Chain-SOS Cone Comparison}")
    lines.append(r"\label{app:exp_e2}")
    lines.append("")
    e2 = pd.read_csv(REV / "e2_bernstein_lp.csv")
    e2["ref_u"] = e2["ref_upper"].apply(parse_frac)
    e2["rel_gap_pct"] = 100.0 * (e2["cert_value"] - e2["matched_sos_value"]) / e2["ref_u"]

    lines.append(r"\begin{table}[htbp]")
    lines.append(r"\centering")
    lines.append(r"\caption{Matched comparison of Chain-Bernstein LP against Chain-SOS across all $96$ non-degenerate pairs (H1, H2a, H2b, Family~A; exact and $n=5{,}000$, seed $0$). At $r\in\{4,6\}$, the theorem-matched base degree $m = 2\lfloor \dcert/8\rfloor = 0$ is degenerate and excluded. Source: \texttt{results/\allowbreak revision/\allowbreak e2\_bernstein\_lp.csv}.}")
    lines.append(r"\label{tab:appF_e2}")
    lines.append(r"\begin{footnotesize}")
    lines.append(r"\setlength{\tabcolsep}{4pt}")
    lines.append(r"\begin{tabular}{llrrrrrr}")
    lines.append(r"\toprule")
    lines.append(r"Regime & Convention & Pairs & Win/tie/loss & Med.\ $(\mathrm{LP}{-}\mathrm{SOS})/U$ & LP (s) & SOS (s) & LP ver.\ (s) \\")
    lines.append(r"\midrule")
    for (n_val, conv, lbl_n, lbl_c) in [
        (0, "same", "Exact", "Same-degree"),
        (0, "theorem", "Exact", "Theorem-matched"),
        (5000, "same", "$n=5{,}000$", "Same-degree"),
        (5000, "theorem", "$n=5{,}000$", "Theorem-matched"),
    ]:
        g = e2[(e2.n == n_val) & (e2.convention == conv) & (e2.cert_value.notna()) & (e2.matched_sos_value.notna())]
        if conv == "theorem":
            g = g[g.theorem_applicable == True]
        wins = int((g.matched_sos_value < g.cert_value - 1e-12).sum())
        ties = int((np.abs(g.matched_sos_value - g.cert_value) <= 1e-12).sum())
        losses = int((g.matched_sos_value > g.cert_value + 1e-12).sum())
        lines.append(
            f"{lbl_n} & {lbl_c} & {len(g)} & {wins}/{ties}/{losses} & "
            f"+{g.rel_gap_pct.median():.2f}\\% & {g.solve_seconds.median():.3f} & "
            f"{g.matched_sos_solve_seconds.median():.3f} & {g.verify_seconds.median():.3f} \\\\"
        )
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{footnotesize}")
    lines.append(r"\end{table}")
    lines.append("")

    # ------------------------------------------------------------------
    # F.3 Statistical Certification & T=4 Curves
    # ------------------------------------------------------------------
    lines.append(r"\FloatBarrier")
    lines.append(r"\subsection{Finite-Sample Statistical Certification, $T=4$ Decoupling, and Per-Run Timings}")
    lines.append(r"\label{app:exp_e3a}")
    lines.append("")
    lines.append(
        r"\Cref{fig:app_stats_T4} provides the four-period ($T=4$) companion to \Cref{fig:stats_decoupling}. "
        r"\Cref{tab:appF_e3a_cov} summarizes overall coverage across all $11{,}360$ finite-sample runs ($\delta=0.05$) and median certified values at $n=20{,}000, r=8$, while \Cref{tab:appF_exp2_timings} reports per-run solve and verification timings across degrees $r=4\text{--}12$ from the $4{,}800$-run Family~A degree sweep."
    )
    lines.append("")
    lines.append(r"\begin{figure}[htbp]")
    lines.append(r"\centering")
    lines.append(r"\includegraphics[width=0.90\linewidth]{figures/fig_app_stats_T4.pdf}")
    lines.append(r"\caption{Four-period ($T=4$, $\delta=0.05$) companion to \Cref{fig:stats_decoupling}: (a) finite-sample scaling on continuous $C^3$ H1-cont ($r=8$, $20$ seeds); (b--c) degree decoupling and bounded static $\ell_1$ norm across $r=4\text{--}12$ on Family~A ($30$ seeds).}")
    lines.append(r"\label{fig:app_stats_T4}")
    lines.append(r"\end{figure}")
    lines.append("")

    es = pd.read_csv(REV / "e3_stats_summary.csv")
    method_disp = {
        "sample_split": r"\MSplit",
        "cheb_l1_robust": r"\MCheb",
        "lipschitz_w1": r"\MLip",
        "chain_bernstein_lp_l1": r"\MBernLP",
        "sample_jensen": r"\MSampJensen",
        "moment_static_sos_l1": r"\MUniSOS",
        "static_only_sos_l1": r"\MStaticSOS",
        "convex_order_proj_cert": r"\MProjCert",
        "convex_order_proj_plugin": r"\MProjPlug\ (uncert.)",
        "common_mean_plugin": r"\MCommonMean\ (uncert.)",
    }
    lines.append(r"\begin{table}[htbp]")
    lines.append(r"\centering")
    lines.append(r"\caption{Finite-sample statistical summary ($11{,}360$ total runs, $\delta=0.05$). Overall coverage pools all $(T, r, n)$ cells; median certified values are shown at $n=20{,}000, r=8$ ($T=3$). Exact two-sided $95\%$ Clopper--Pearson lower endpoints are $0.884$ ($30/30$ cells) and $0.832$ ($20/20$ cells). Source: \texttt{results/\allowbreak revision/\allowbreak e3\_stats\_summary.csv}.}")
    lines.append(r"\label{tab:appF_e3a_cov}")
    lines.append(r"\begin{scriptsize}")
    lines.append(r"\setlength{\tabcolsep}{4pt}")
    lines.append(r"\begin{tabular}{lrrrrrr}")
    lines.append(r"\toprule")
    lines.append(r"Method & Total covered & Avail. & H1-cont ($T{=}3$) & H1 ($T{=}3$) & H2a ($T{=}3$) & Fam.\ A ($T{=}3$) \\")
    lines.append(r"\midrule")
    for m_key, m_lbl in method_disp.items():
        gm = es[es.method == m_key]
        cov_s = f"{int(gm.covered.sum())}/{int(gm.seeds.sum())}"
        av_s = f"{int(gm.available.sum())}/{int(gm.seeds.sum())}"
        vals = []
        for fam in ["H1-cont", "H1", "H2a", "A"]:
            hit = gm[(gm.family == fam) & (gm["T"] == 3) & (gm.r == 8) & (gm.n == 20000)]
            if hit.empty:
                vals.append("---")
            else:
                v = float(hit.iloc[0].median_value)
                vals.append(f"{v:.1f}" if v >= 10 else f"{v:.4f}")
        lines.append(f"{m_lbl} & {cov_s} & {av_s} & " + " & ".join(vals) + r" \\")
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{scriptsize}")
    lines.append(r"\end{table}")
    lines.append("")

    # Per-run timings from archived exp2/stats.csv
    st2 = pd.read_csv(RESULTS / "exp2/stats.csv")
    st2_f = st2[st2["mode"] != "empirical_unreg"]
    lines.append(r"\begin{table}[htbp]")
    lines.append(r"\centering")
    lines.append(r"\caption{Per-run single-solve and verification wall-clock timings across polynomial degrees $r \in \{4,6,8,10,12\}$ from the $4{,}800$-run Family~A statistical sweep ($720$ finite robust runs per degree). Source: \texttt{results/\allowbreak exp2/\allowbreak stats.csv}.}")
    lines.append(r"\label{tab:appF_exp2_timings}")
    lines.append(r"\begin{footnotesize}")
    lines.append(r"\begin{tabular}{crrrrr}")
    lines.append(r"\toprule")
    lines.append(r"Degree $r$ & Runs & Med.\ solve (s) & Mean solve (s) & Med.\ verify (s) & Mean verify (s) \\")
    lines.append(r"\midrule")
    for r_val, g in st2_f.groupby("r"):
        t_col = "solve_seconds" if "solve_seconds" in g else "wall_seconds"
        v_col = "verify_seconds" if "verify_seconds" in g else None
        v_med = f"{g[v_col].median():.3f}" if v_col else "---"
        v_mean = f"{g[v_col].mean():.3f}" if v_col else "---"
        lines.append(
            f"{int(r_val)} & {len(g)} & {g[t_col].median():.3f} & {g[t_col].mean():.3f} & {v_med} & {v_mean} \\\\"
        )
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{footnotesize}")
    lines.append(r"\end{table}")
    lines.append("")

    # ------------------------------------------------------------------
    # F.4 Full PoC Pareto Summary (T=3 and T=4)
    # ------------------------------------------------------------------
    lines.append(r"\clearpage")
    lines.append(r"\subsection{Price-of-Certification Pareto Summary Across $T \in \{3, 4\}$}")
    lines.append(r"\label{app:exp_e3b}")
    lines.append("")
    lines.append(
        r"\Cref{tab:appF_e3b} reports the complete $10$-seed Price-of-Certification Pareto comparison across H1-cont, H2a, and Family~A for both $T=3$ and $T=4$ ($n=5{,}000$, $r=8$ with degree-independent baselines, $\delta=0.05$)."
    )
    lines.append("")
    raw = pd.read_csv(REV / "e3_poc_pareto_raw.csv")
    raw["tot_s"] = raw["solve_seconds"].fillna(0.0) + raw["verify_seconds"].fillna(0.0)
    lines.append(r"\begin{table}[htbp]")
    lines.append(r"\centering")
    lines.append(r"\caption{Ten-seed Pareto summary at $n=5{,}000$, $r = 8$ (with degree-independent baselines) across H1-cont, H2a, and Family~A ($T \in \{3,4\}$, $\delta=0.05$). Tuned Neural MOT uses penalty $1{,}000$ and $2{,}000$ steps. Source: \texttt{results/\allowbreak revision/\allowbreak e3\_poc\_pareto\_raw.csv}.}")
    lines.append(r"\label{tab:appF_e3b}")
    lines.append(r"\begin{scriptsize}")
    lines.append(r"\setlength{\tabcolsep}{3.5pt}")
    lines.append(r"\begin{tabular}{cclrrrrr}")
    lines.append(r"\toprule")
    lines.append(r"Family & $T$ & Method & Med.\ uncapped & Med.\ capped & Med.\ PGD viol. & Med.\ solve (s) & Med.\ verify (s) \\")
    lines.append(r"\midrule")
    e3b_methods = [
        ("sample_split", "Sample-Split SOS"),
        ("cheb_l1_robust", r"Chebyshev-$\ell_1$ SOS"),
        ("lipschitz_w1", r"DKW-$W_1$ SOS"),
        ("chain_bernstein_lp_l1", "Chain-Bernstein LP"),
        ("sample_jensen", "Sample-Jensen"),
        ("static_only_sos_l1", "Static-Only SOS"),
        ("neural_mot", "Tuned Neural MOT"),
        ("grid_lp", "Grid LP (uncert.)"),
        ("structured_entropic", "Entropic (uncert.)"),
    ]
    for fam in ["H1-cont", "H2a", "A"]:
        for T_val in [3, 4]:
            sub = raw[(raw.family == fam) & (raw["T"] == T_val) & (raw.n == 5000) & (raw.r.isin([0, 8]))]
            for m_key, m_lbl in e3b_methods:
                gm = sub[sub.method == m_key]
                if gm.empty:
                    continue
                unc = fmt(gm.cert_value.median(), 5) if gm.cert_value.notna().any() else "---"
                cap = fmt(gm.capped_cert_value.median(), 5) if gm.capped_cert_value.notna().any() else "---"
                pgd = fmt_sci(gm.observed_max_pgd_violation.median()) if gm.observed_max_pgd_violation.notna().any() else "0"
                sol = f"{gm.solve_seconds.median():.3f}" if gm.solve_seconds.notna().any() else "---"
                ver = f"{gm.verify_seconds.median():.3f}" if gm.verify_seconds.notna().any() else "---"
                lines.append(f"{fam} & {T_val} & {m_lbl} & {unc} & {cap} & {pgd} & {sol} & {ver} \\\\")
            if not (fam == "A" and T_val == 4):
                lines.append(r"\midrule")
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{scriptsize}")
    lines.append(r"\end{table}")
    lines.append("")

    # ------------------------------------------------------------------
    # F.5 Horizon Scaling Through T=32 & Equal-Accuracy Probe
    # ------------------------------------------------------------------
    lines.append(r"\clearpage")
    lines.append(r"\subsection{Extended Horizon Scaling Through $T=32$ and Equal-Accuracy Benchmarks}")
    lines.append(r"\label{app:exp_scaling}")
    lines.append("")
    lines.append(
        r"\Cref{tab:appF_e4} reports the complete fixed-degree scaling sweep on Family~S across $T \in \{2,4,8,16,32\}$ and $r \in \{4,6\}$, confirming \Cref{thm:scaling}'s exact affine-linear packed Gram counts, constant max PSD block size, and flat verification bit-lengths ($[177, 199]$ bits). "
        r"\Cref{tab:appF_equal_acc} documents the equal-accuracy probe ($r \le 10$) on H1 and Family~S, complementing the long-horizon \texttt{H1-long} sweep in \Cref{tab:appF_o5_long}."
    )
    lines.append("")
    e4 = pd.read_csv(REV / "e4_scaling_extended.csv").sort_values(["r", "T", "method"])
    m4_map = {
        "putinar": "Chain-SOS (Put.)",
        "schmudgen": r"Chain-SOS (Schm.)",
        "chain_bernstein": "Chain-Bernstein LP",
        "dense": "Dense SOS",
        "structured_entropic": "Entropic (3-pt)",
    }
    s4_map = {
        "optimal": r"\texttt{optimal}",
        "optimal_inaccurate": r"\texttt{opt\_inacc}",
        "converged": r"\texttt{converged}",
        "timeout_120s": r"\texttt{timeout\_120s}",
        "memory_limit": r"\texttt{memory\_limit}",
    }
    lines.append(r"\begin{table}[htbp]")
    lines.append(r"\centering")
    lines.append(r"\caption{Extended fixed-degree horizon scaling on Family~S ($T \in \{2,4,8,16,32\}$, $r \in \{4,6\}$; Entropic is degree-independent, marked ``---''). Source: \texttt{results/\allowbreak revision/\allowbreak e4\_scaling\_extended.csv}.}")
    lines.append(r"\label{tab:appF_e4}")
    lines.append(r"\begin{scriptsize}")
    lines.append(r"\setlength{\tabcolsep}{3.0pt}")
    lines.append(r"\begin{tabular}{ccllrrrrrrr}")
    lines.append(r"\toprule")
    lines.append(r"$r$ & $T$ & Method & Status & Max PSD & Gram floats & Total (s) & Verify (s) & RSS (MB) & JSON (KB) & Max bits \\")
    lines.append(r"\midrule")
    for _, row in e4.iterrows():
        r_disp = "---" if int(row["r"]) == 0 else str(int(row["r"]))
        psd = f"{int(row['max_psd']):,}" if pd.notna(row["max_psd"]) and row["max_psd"] > 0 else "---"
        gfl = f"{int(row['gram_floats']):,}" if pd.notna(row["gram_floats"]) and row["gram_floats"] > 0 else "---"
        ver = f"{row['verify_seconds']:.3f}" if pd.notna(row["verify_seconds"]) else "---"
        rss = f"{row['peak_rss_mb']:.0f}" if pd.notna(row["peak_rss_mb"]) else "---"
        jsb = f"{row['witness_json_bytes']/1024.0:.1f}" if pd.notna(row["witness_json_bytes"]) and row["witness_json_bytes"] > 0 else "---"
        bits = f"{int(row['max_rational_bitlen'])}" if pd.notna(row["max_rational_bitlen"]) and row["max_rational_bitlen"] > 0 else "---"
        lines.append(
            f"{r_disp} & {int(row['T'])} & {m4_map.get(row['method'], row['method'])} & "
            f"{s4_map.get(row['status'], row['status'])} & {psd} & {gfl} & "
            f"{row['total_seconds']:.3f} & {ver} & {rss} & {jsb} & {bits} \\\\"
        )
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{scriptsize}")
    lines.append(r"\end{table}")
    lines.append("")

    # Equal-accuracy probe table
    eq = pd.read_csv(REV / "e4_equal_accuracy.csv")
    lines.append(r"\clearpage")
    lines.append(r"\begin{table}[htbp]")
    lines.append(r"\centering")
    lines.append(r"\caption{Equal-accuracy probe ($r \le 10$): smallest degree $r^*$ and cumulative wall time required to certify relative excess $\le 10\%$ or $\le 5\%$ on H1 ($T \in \{2,4,8\}$) and Family~S ($T \in \{4,8\}$). Source: \texttt{results/\allowbreak revision/\allowbreak e4\_equal\_accuracy.csv}.}")
    lines.append(r"\label{tab:appF_equal_acc}")
    lines.append(r"\begin{scriptsize}")
    lines.append(r"\begin{tabular}{cclclcrr}")
    lines.append(r"\toprule")
    lines.append(r"Family & $T$ & Method & Target & Status & Hit degree $r^*$ & Hit time (s) & Cumul.\ time (s) \\")
    lines.append(r"\midrule")
    for _, row in eq.iterrows():
        rstar = f"{int(row['r_star'])}" if pd.notna(row["r_star"]) else "---"
        ht = f"{row['hit_cell_seconds']:.3f}" if pd.notna(row["hit_cell_seconds"]) else "---"
        ct = f"{row['cumulative_seconds']:.3f}" if pd.notna(row["cumulative_seconds"]) else "---"
        st_lbl = "Hit" if row["status"] == "hit" else "No hit ($r{\\le}10$)"
        lines.append(
            f"{row['family']} & {int(row['T'])} & {m4_map.get(row['method'], row['method'])} & "
            f"$\\le {int(round(100*row['epsilon_rel']))}\\%$ & {st_lbl} & {rstar} & {ht} & {ct} \\\\"
        )
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{scriptsize}")
    lines.append(r"\end{table}")
    lines.append("")

    # ------------------------------------------------------------------
    # F.6 SOS vs. Elevated Bernstein LP Separation and Dual Regularity Diagnostics
    # ------------------------------------------------------------------
    lines.append(r"\subsection{SOS vs.\ Elevated Bernstein LP Separation and Dual-Regularity Diagnostics}")
    lines.append(r"\label{app:exp_o2_o3}")
    lines.append("")
    lines.append(
        r"\Cref{tab:appF_o2} reports fitted certified excess exponents $\eta$ ($\lambda=0$, relative to reference lower bounds) across all $13$ non-degenerate dynamic separation instances ($704/704$ rationally verified; $632$ \texttt{optimal}, $72$ \texttt{optimal\_inaccurate}). "
        r"Across the nine polynomial instances, finite-precision residuals remain above $10^{-7}$ at $r\le 6$. "
        r"\Cref{tab:appF_o3} summarizes full-box Lobatto derivative diagnostics ($60$ fits at $\lambda=10^{-5}$; H1-Huber at $r=10$ shown), illustrating non-monotone full-box derivatives induced by support-exterior oscillations."
    )
    lines.append("")

    o2 = pd.read_csv(ORAL / "summary_o2.csv")
    marg_disp = {"asym_skew": "Asym.\\ skew"}
    pay_disp = {"cubic": "Cubic", "huber": "Huber", "inverted": "Inverted", "quartic": "Quartic"}
    lines.append(r"\begin{table}[htbp]")
    lines.append(r"\centering")
    lines.append(r"\caption{Dynamic separation fitted excess exponents $\eta$ ($\lambda=0$) across $13$ non-degenerate benchmarks comparing Schm\"udgen and Putinar Chain-SOS against same-degree (\texttt{LP}) and degree-elevated (\texttt{LP+2}, \texttt{LP+4}) \MBernLP. Source: \texttt{results/\allowbreak oral\_upgrade/\allowbreak summary\_o2.csv}.}")
    lines.append(r"\label{tab:appF_o2}")
    lines.append(r"\begin{scriptsize}")
    lines.append(r"\setlength{\tabcolsep}{4.5pt}")
    lines.append(r"\begin{tabular}{lclrrrrrr}")
    lines.append(r"\toprule")
    lines.append(r"Marginal & $T$ & Payoff & Static gap (\%) & Schm.\ $\eta$ & Put.\ $\eta$ & LP $\eta$ & LP+2 $\eta$ & LP+4 $\eta$ \\")
    lines.append(r"\midrule")
    for _, row in o2.iterrows():
        raw_m = str(row.iloc[0])
        marg = marg_disp.get(raw_m, raw_m.replace("_", r"\_"))
        pay = pay_disp.get(str(row.iloc[2]), str(row.iloc[2]))
        lines.append(
            f"{marg} & {int(row.iloc[1])} & {pay} & {float(row.iloc[3]):.2f}\\% & "
            f"{float(row.iloc[4]):.3f} & {float(row.iloc[5]):.3f} & {float(row.iloc[6]):.4f} & "
            f"{float(row.iloc[7]):.4f} & {float(row.iloc[8]):.4f} \\\\"
        )
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{scriptsize}")
    lines.append(r"\end{table}")
    lines.append("")

    o3 = pd.read_csv(ORAL / "summary_o3.csv")
    lines.append(r"\begin{table}[htbp]")
    lines.append(r"\centering")
    lines.append(r"\caption{Full-box Lobatto derivative diagnostics on H1-Huber ($r=10$, $\lambda=10^{-5}$; $60$ fits across four families). Finite-grid maxima lower-bound continuous suprema; the final column reports the $129$-point backward concave-envelope second difference. Source: \texttt{results/\allowbreak oral\_upgrade/\allowbreak summary\_o3.csv}.}")
    lines.append(r"\label{tab:appF_o3}")
    lines.append(r"\begin{scriptsize}")
    lines.append(r"\setlength{\tabcolsep}{4.5pt}")
    lines.append(r"\begin{tabular}{crrrrrrr}")
    lines.append(r"\toprule")
    lines.append(r"$T$ & $\sum\|\alpha'_t\|_\infty$ & $\max\|\alpha''_t\|_\infty$ & $\max\|\nabla\Uval_t\|_\infty$ & $\max\|\nabla^2\Uval_t\|_\infty$ & $\max\|\partial_x h_t\|_\infty$ & $\sum\|\alpha_{t,1:r}\|_1$ & Concave env.\ $xx$ \\")
    lines.append(r"\midrule")
    for _, row in o3.iterrows():
        lines.append(
            f"{int(row.iloc[0])} & {float(row.iloc[1]):.1f} & {float(row.iloc[2]):.1f} & "
            f"{fmt_sci(float(row.iloc[3]))} & {fmt_sci_always(float(row.iloc[4]))} & "
            f"{float(row.iloc[5]):.1f} & {float(row.iloc[6]):.3f} & {float(row.iloc[7]):.1f} \\\\"
        )
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{scriptsize}")
    lines.append(r"\end{table}")
    lines.append("")

    # F.7 Same-Weights Chain-Neural, H1-long, Tight H1-cont, Pure Stat Slopes
    lines.append(r"\FloatBarrier")
    lines.append(r"\subsection{Matched-Weight Neural Certification, \texttt{H1-long} Scaling, Tight \texttt{H1-cont} Brackets, and Statistical Slopes}")
    lines.append(r"\label{app:exp_o4_o5}")
    lines.append("")
    lines.append(
        r"\Cref{tab:appF_o4} compares \MChainNeural\ (local 3D covering, $35{,}937$ nodes/block) against \MFullNeural\ using identical trained weights ($720$ comparison rows across H1-cont, H2a, and H1-Huber; $T\in\{3,4\}$). "
        r"\Cref{tab:appF_o5_long} reports the long-horizon \texttt{H1-long} equal-accuracy and $T=32$ scaling benchmark ($81$ runs; Clarabel wall-time log-slopes $1.12$--$1.28$ at $r=4$, $1.45$--$2.00$ at $r=6$), while \Cref{tab:appF_o5_cont_slopes} summarizes the tightened continuous $C^3$ \texttt{H1-cont} reference brackets ($r=12$) and pure statistical log-slopes ($42$ cells, $5{,}000$ paired bootstraps)."
    )
    lines.append("")

    o4 = pd.read_csv(ORAL / "summary_o4.csv")
    m_o4 = {
        "chain_neural": r"\MChainNeural",
        "full_path_neural_same_weights": r"\MFullNeural",
        "lp0": r"\MBernLP",
        "schmudgen": "Chain-SOS (Schm.)",
    }
    lines.append(r"\begin{table}[htbp]")
    lines.append(r"\centering")
    lines.append(r"\caption{Pooled medians across H1-cont, H2a, and H1-Huber ($T\in\{3,4\}$, $10$ paired seeds, $720$ rows; $n=0$ denotes exact moments) comparing matched-weight neural certification with \MBernLP\ and Chain-SOS. Source: \texttt{results/\allowbreak oral\_upgrade/\allowbreak summary\_o4.csv}.}")
    lines.append(r"\label{tab:appF_o4}")
    lines.append(r"\begin{scriptsize}")
    lines.append(r"\setlength{\tabcolsep}{4.0pt}")
    lines.append(r"\begin{tabular}{clrrrrrrr}")
    lines.append(r"\toprule")
    lines.append(r"$n$ & Method & Rows & Raw & Local PGD & Repair & Cert.\ price & Capped & Verify (s) \\")
    lines.append(r"\midrule")
    for _, row in o4.iterrows():
        n_lbl = "Exact" if int(row.iloc[0]) == 0 else f"{int(row.iloc[0]):,}"
        lines.append(
            f"{n_lbl} & {m_o4.get(row.iloc[1], row.iloc[1])} & {int(row.iloc[2])} & "
            f"{float(row.iloc[3]):.4f} & {fmt_sci_always(float(row.iloc[4])) if float(row.iloc[4]) > 0 else '$0$'} & "
            f"{fmt_sci_always(float(row.iloc[5]))} & {float(row.iloc[6]):.4f} & "
            f"{float(row.iloc[7]):.4f} & {float(row.iloc[8]):.4f} \\\\"
        )
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{scriptsize}")
    lines.append(r"\end{table}")
    lines.append("")

    o5h = pd.read_csv(ORAL / "summary_o5_horizon.csv")
    lines.append(r"\begin{table}[htbp]")
    lines.append(r"\centering")
    lines.append(r"\caption{Long-horizon \texttt{H1-long} equal-accuracy scaling ($T \in \{2,4,8,12,16,32\}$, support radius $\le 215/256$, $81$ runs). Hit columns report the smallest $r^* \le 10$ achieving $5\%/2\%/1\%$ relative excess (``---'' indicates no hit). Source: \texttt{results/\allowbreak oral\_upgrade/\allowbreak summary\_o5\_horizon.csv}.}")
    lines.append(r"\label{tab:appF_o5_long}")
    lines.append(r"\begin{scriptsize}")
    lines.append(r"\setlength{\tabcolsep}{4.2pt}")
    lines.append(r"\begin{tabular}{crrrcccc}")
    lines.append(r"\toprule")
    lines.append(r"$T$ & Exact $\Vstar$ & Static gap & Zero-cross & Schm.\ (5/2/1\%) & Put.\ (5/2/1\%) & LP (5/2/1\%) & $r=6$ time S/P/LP (s) \\")
    lines.append(r"\midrule")
    for _, row in o5h.iterrows():
        sch = str(row.iloc[4]).replace("仅固定阶", "Fixed $r$")
        put = str(row.iloc[5]).replace("仅固定阶", "Fixed $r$")
        lp = str(row.iloc[6]).replace("仅固定阶", "Fixed $r$").replace("–", "---")
        lines.append(
            f"{int(row.iloc[0])} & {float(row.iloc[1]):.4f} & {float(row.iloc[2]):.2f}\\% & "
            f"{float(row.iloc[3]):.2f}\\% & {sch} & {put} & {lp} & {row.iloc[7]} \\\\"
        )
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{scriptsize}")
    lines.append(r"\end{table}")
    lines.append("")

    o5c = pd.read_csv(ORAL / "summary_o5_cont.csv")
    o5s = pd.read_csv(ORAL / "summary_o5_slopes.csv")
    lines.append(r"\begin{table}[htbp]")
    lines.append(r"\centering")
    lines.append(r"\caption{Tightened continuous $C^3$ \texttt{H1-cont} reference brackets ($r=12$; left) and pure statistical log-slopes subtracting population $V_{\mathrm{exact}}(r)$ ($42$ benchmark cells, $5{,}000$ paired bootstraps; right). Sources: \texttt{results/\allowbreak oral\_upgrade/\allowbreak summary\_o5\_cont.csv} and \texttt{summary\_o5\_slopes.csv}.}")
    lines.append(r"\label{tab:appF_o5_cont_slopes}")
    lines.append(r"\begin{scriptsize}")
    lines.append(r"\setlength{\tabcolsep}{3.5pt}")
    lines.append(r"\begin{tabular}{@{}crrrr@{\hspace{14pt}}lrrrr@{}}")
    lines.append(r"\toprule")
    lines.append(r"$T$ & Feas.\ $L$ & $r{=}12$ SOS $U$ & Tight $U$ & SOS / Tight width & Estimator & Cells & Med.\ slope & Range & CI$\ni{-}0.5$ \\")
    lines.append(r"\midrule")
    m_sl = {"cheb_l1_robust": r"Cheb.-$\ell_1$", "lipschitz_w1": r"DKW-$W_1$", "sample_split": "Sample-Split"}
    for idx in range(3):
        if idx < len(o5c):
            rc = o5c.iloc[idx]
            left = f"{int(rc.iloc[0])} & {float(rc.iloc[1]):.4f} & {float(rc.iloc[2]):.4f} & {float(rc.iloc[3]):.4f} & {float(rc.iloc[4]):.3f}\\% / {float(rc.iloc[5]):.3f}\\%"
        else:
            left = " & & & & "
        rs = o5s.iloc[idx]
        right = f"{m_sl.get(rs.iloc[0], rs.iloc[0])} & {int(rs.iloc[1])} & ${float(rs.iloc[2]):.4f}$ & $[{float(rs.iloc[3]):.3f},{float(rs.iloc[4]):.3f}]$ & {int(rs.iloc[5])}"
        lines.append(f"{left} & {right} \\\\")
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{scriptsize}")
    lines.append(r"\end{table}")
    lines.append("")

    # F.8 Calibrated Synthetic Heston Volatility-Smile Benchmark
    lines.append(r"\FloatBarrier")
    lines.append(r"\subsection{Calibrated Synthetic Heston Volatility-Smile Benchmark}")
    lines.append(r"\label{app:exp_o6}")
    lines.append("")
    lines.append(
        r"To test asymmetric, heavy-tailed marginals with downward-sloping implied-volatility skew, we generate a synthetic Heston stochastic-volatility lattice ($\kappa=2, \theta=v_0=0.04, \xi=0.5, \rho=-0.7$, $4$ substeps/month, support radius $\le 0.875$, generated analytically from these model parameters rather than empirical market quotes). "
        r"Across all $10$ horizon--month marginals, $10/10$ exhibit negative skewness and $8/10$ positive excess kurtosis (\Cref{tab:appF_o6_smile}). "
        r"\Cref{tab:appF_o6_risk} reports the complete $520$-run finite-sample comparison ($T \in \{4,6\}$, $n \in \{1{,}000, 5{,}000\}$, $10$ seeds): all $440/440$ statistically certified runs cover the reference upper bound, while uncertified \MProjPlug\ collapses to $2/40$ ($5\%$) on the non-convex \texttt{band} payoff."
    )
    lines.append("")

    o6s = pd.read_csv(ORAL / "summary_o6_smile.csv")
    lines.append(r"\begin{table}[htbp]")
    lines.append(r"\centering")
    lines.append(r"\caption{Synthetic Heston lattice marginal smile statistics at months $4$ and $6$. Source: \texttt{results/\allowbreak oral\_upgrade/\allowbreak summary\_o6\_smile.csv}.}")
    lines.append(r"\label{tab:appF_o6_smile}")
    lines.append(r"\begin{footnotesize}")
    lines.append(r"\begin{tabular}{crrrrr}")
    lines.append(r"\toprule")
    lines.append(r"Month & Skewness & Excess kurtosis & IV ($K=0.90$) & ATM IV & IV ($K=1.10$) \\")
    lines.append(r"\midrule")
    for _, row in o6s.iterrows():
        lines.append(
            f"{int(row.iloc[0])} & ${float(row.iloc[1]):.4f}$ & $+{float(row.iloc[2]):.4f}$ & "
            f"{float(row.iloc[3]):.4f} & {float(row.iloc[4]):.4f} & {float(row.iloc[5]):.4f} \\\\"
        )
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{footnotesize}")
    lines.append(r"\end{table}")
    lines.append("")

    o6r = pd.read_csv(ORAL / "summary_o6_risk.csv")
    m_o6 = {
        "sample_split": r"\MSplit",
        "cheb_l1": r"\MCheb",
        "sample_jensen": r"\MSampJensen",
        "static_only": r"\MStaticSOS",
        "chain_bernstein": r"\MBernLP",
        "chain_neural": r"\MChainNeural",
        "projected_plugin": r"\MProjPlug\ (uncert.)",
    }
    o6_order = {k: idx for idx, k in enumerate(m_o6.keys())}
    o6r["_p_ord"] = o6r.iloc[:, 0].map({"band": 0, "straddle": 1}).fillna(9)
    o6r["_m_ord"] = o6r.iloc[:, 1].map(o6_order).fillna(99)
    o6r = o6r.sort_values(["_p_ord", "_m_ord"])

    lines.append(r"\begin{table}[htbp]")
    lines.append(r"\centering")
    lines.append(r"\caption{Synthetic Heston volatility-smile benchmark ($520$ runs across $T\in\{4,6\}$, $n\in\{1\text{k},5\text{k}\}$, $10$ seeds). Reference brackets: \texttt{band} $[0.0854, 0.1146]$ ($T=4$) and $[0.0774, 0.1146]$ ($T=6$); \texttt{straddle} $[0.0654, 0.0691]$ ($T=4$) and $[0.0750, 0.0799]$ ($T=6$). Source: \texttt{results/\allowbreak oral\_upgrade/\allowbreak summary\_o6\_risk.csv}.}")
    lines.append(r"\label{tab:appF_o6_risk}")
    lines.append(r"\begin{footnotesize}")
    lines.append(r"\setlength{\tabcolsep}{4.5pt}")
    lines.append(r"\begin{tabular}{llrrrrr}")
    lines.append(r"\toprule")
    lines.append(r"Payoff & Method & Runs & Covered & Med.\ price & Med.\ solve (s) & Med.\ verify (s) \\")
    lines.append(r"\midrule")
    prev_p = None
    for _, row in o6r.iterrows():
        p = str(row.iloc[0])
        if prev_p is not None and p != prev_p:
            lines.append(r"\midrule")
        prev_p = p
        lines.append(
            f"{p} & {m_o6.get(row.iloc[1], row.iloc[1])} & {int(row.iloc[2])} & "
            f"{int(row.iloc[3])}/{int(row.iloc[2])} & {float(row.iloc[4]):.4f} & "
            f"{float(row.iloc[5]):.3f} & {float(row.iloc[6]):.4f} \\\\"
        )
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{footnotesize}")
    lines.append(r"\end{table}")
    lines.append("")

    OUT_TEX.write_text("\n".join(lines) + "\n")
    print(f"Wrote {OUT_TEX} ({len(lines)} lines)")


if __name__ == "__main__":
    build_appF()
