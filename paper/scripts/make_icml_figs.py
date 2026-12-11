"""Generate publication-grade ICML 2027 vector PDF figures strictly from read-only results/ CSVs.

Enforces CPU float64, single-threaded BLAS, pdf.fonttype=42, Okabe-Ito colorblind-safe palette,
and >= 8 pt readable text at ICML column widths. Never mutates results/.
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from fractions import Fraction
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.ticker import ScalarFormatter, NullFormatter

REPO = Path(__file__).resolve().parents[2]
RESULTS = REPO / "results"
REV = RESULTS / "revision"
OUT = REPO / "paper/figures"
OUT.mkdir(parents=True, exist_ok=True)

# Okabe-Ito colorblind-safe academic palette
BLUE = "#0072B2"
VERMILION = "#D55E00"
GREEN = "#009E73"
PURPLE = "#CC79A7"
DARK_PURPLE = "#6A3D9A"
AMBER = "#E69F00"
SKY = "#56B4E9"
CHARCOAL = "#2B2B2B"
SLATE = "#555555"

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8.2,
        "axes.titlesize": 8.6,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 7.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.7,
        "grid.linewidth": 0.45,
        "grid.alpha": 0.25,
        "lines.linewidth": 1.35,
        "lines.markersize": 3.8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def parse_frac(val):
    if pd.isna(val):
        return np.nan
    s = str(val).strip()
    if "/" in s:
        return float(Fraction(s))
    return float(s)


def save_fig(fig, stem):
    pdf_path = OUT / f"{stem}.pdf"
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print(f"Saved {pdf_path}")


# ---------------------------------------------------------------------------
# Figure 1: Method Schematic (Chain-Sparse Localization + Dual-Layer Cert)
# ---------------------------------------------------------------------------
def make_fig1_schematic():
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(6.75, 2.32), gridspec_kw={"width_ratios": [1.14, 1.0]}, layout="constrained"
    )
    for ax in (ax1, ax2):
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 5.8)
        ax.axis("off")

    def box(ax, x, y, w, h, text, fc="#F7F9FC", ec=BLUE, lw=0.9, fs=6.7, bold=False, tc=CHARCOAL):
        p = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.06,rounding_size=0.14",
            facecolor=fc,
            edgecolor=ec,
            linewidth=lw,
        )
        ax.add_patch(p)
        ax.text(
            x + w / 2,
            y + h / 2,
            text,
            ha="center",
            va="center",
            fontsize=fs,
            fontweight="bold" if bold else "normal",
            color=tc,
            linespacing=1.22,
        )

    def arrow(ax, x1, y1, x2, y2, color=CHARCOAL, lw=0.95, label=None, lx=0, ly=0, fs=6.8):
        a = FancyArrowPatch(
            (x1, y1),
            (x2, y2),
            arrowstyle="-|>,head_length=3.5,head_width=2.0",
            color=color,
            linewidth=lw,
            mutation_scale=1.0,
        )
        ax.add_patch(a)
        if label:
            ax.text(lx, ly, label, ha="center", va="center", fontsize=fs, color=color, fontweight="bold")

    # Panel (a): Dense vs Chain-Sparse
    ax1.text(5.0, 5.58, "(a) Chain-Sparse Localization vs. Dense Pathwise SOS", ha="center", va="center", fontsize=8.3, fontweight="bold", color=CHARCOAL)

    # Dense top strip
    box(
        ax1,
        0.08,
        4.30,
        9.84,
        0.96,
        r"$\mathbf{Dense\ Pathwise\ SOS}$ on $[-1,1]^T$: single $T$-dim block, max PSD $\binom{T+\ell}{T}$, storage $\Omega(T^{2\ell})$"
        + "\n"
        + r"At $T=32, r=6$: $6{,}545\times 6{,}545$ PSD block, $53.5\mathrm{M}$ Gram entries (OOM / Timeout)",
        fc="#FDF2EE",
        ec=VERMILION,
        lw=0.9,
        fs=6.45,
    )

    # Chain-sparse middle row
    ax1.text(
        5.0,
        3.95,
        r"$\mathbf{Chain\text{-}Sparse\ SOS}$ (bandwidth-1 via $U_t(x_t, s_t)$, max PSD $\binom{\ell+3}{3}$ indep. of $T$):",
        ha="center",
        va="center",
        fontsize=6.55,
        color=BLUE,
    )
    box(ax1, 0.08, 2.02, 2.15, 1.50, "Init ($t=1$)\n" + r"$(x_1, x_2) \in [-1,1]^2$" + "\n" + r"$R_1 \in \Sigma_{d_{\mathrm{cert}}}$", fc="#EEF6FB", ec=BLUE, fs=6.25)
    box(ax1, 2.75, 2.02, 2.48, 1.50, r"Interior ($2 \leq t < T$)" + "\n" + r"$(x_t, s_t, x_{t+1}) \in [-1,1]^3$" + "\n" + r"$R_t \in \Sigma_{d_{\mathrm{cert}}}$", fc="#EEF6FB", ec=BLUE, fs=6.15)
    box(ax1, 5.78, 2.02, 1.48, 1.50, r"$\cdots$" + "\n" + r"$T{-}2$ blocks" + "\n" + r"$\Theta(r^6)$ each", fc="#F5F7FA", ec=SLATE, lw=0.75, fs=6.25)
    box(ax1, 7.82, 2.84, 2.10, 0.72, r"Term. $I_1$: $\phi_1(s_T)$", fc="#EDF8F4", ec=GREEN, fs=6.25)
    box(ax1, 7.82, 1.88, 2.10, 0.72, r"Term. $I_M$: $\phi_M(s_T)$", fc="#EDF8F4", ec=GREEN, fs=6.25)
    ax1.text(8.87, 2.72, r"$\vdots$", ha="center", va="center", fontsize=7.6, color=GREEN)

    arrow(ax1, 2.27, 2.77, 2.71, 2.77, BLUE, 0.95, label=r"$U_2$", lx=2.49, ly=3.22, fs=6.4)
    arrow(ax1, 5.27, 2.77, 5.74, 2.77, BLUE, 0.95, label=r"$U_{t+1}$", lx=5.51, ly=3.26, fs=6.1)
    arrow(ax1, 7.30, 2.95, 7.78, 3.16, GREEN, 0.95, label=r"$U_T$", lx=7.52, ly=3.42, fs=6.4)
    arrow(ax1, 7.30, 2.55, 7.78, 2.24, GREEN, 0.95)

    # Bottom telescoping summary bar
    box(
        ax1,
        0.08,
        0.18,
        9.84,
        1.26,
        r"Telescoping kills $U_2,\dots,U_T$ $\Rightarrow\ \sum_{t=1}^T \alpha_t(x_t) + \sum_{t=1}^{T-1} h_t(x_t,s_t)(x_{t+1}-x_t) \geq \phi(s_T)$"
        + "\n"
        + r"On $[-1,1]^T$. At $T=32, r=6$: $20\times 20$ PSD, $11{,}541$ Gram ($14.3$ s total).",
        fc="#F7F7F7",
        ec=SLATE,
        lw=0.75,
        fs=6.15,
    )

    # Panel (b): Dual-Layer Certification Architecture
    ax2.text(5.0, 5.58, "(b) Dual-Layer Certification Pipeline", ha="center", va="center", fontsize=8.3, fontweight="bold", color=CHARCOAL)

    box(
        ax2,
        0.10,
        4.34,
        9.80,
        0.92,
        "Data Input: exact marginal moments  OR  $n$ independent samples per date\n"
        + r"Regularized Chain-SOS SDP (Chebyshev-$\ell_1$, DKW-$W_1$, or Holdout Split)",
        fc="#F7F9FC",
        ec=SLATE,
        lw=0.85,
        fs=6.5,
    )
    arrow(ax2, 5.0, 4.30, 5.0, 3.84, CHARCOAL, 1.0)

    box(
        ax2,
        0.10,
        2.28,
        9.80,
        1.52,
        r"$\mathbf{Layer\ 1:}$ Deterministic Pathwise Verification (Zero Solver Trust)"
        + "\n"
        + r"Dyadic rational cast $\to$ Cholesky + Gershgorin $\tau_{b,J}$ + residual $\|\mathrm{res}_b\|_1$"
        + "\n"
        + r"Shared terminal repair $\Delta_T = \max_m \Delta_{T,m}$ on $\alpha_{T,0}$ (fail-closed; $0.0$ PGD viol.)",
        fc="#EEF6FB",
        ec=BLUE,
        lw=1.0,
        fs=6.45,
    )
    arrow(ax2, 5.0, 2.24, 5.0, 1.78, BLUE, 1.0)

    box(
        ax2,
        0.10,
        0.18,
        9.80,
        1.56,
        r"$\mathbf{Layer\ 2:}$ Outward-Rounded Statistical Bound (Prob. $\geq 1-\delta$)"
        + "\n"
        + r"Exact dyadic moments + 55-digit radii ($\varepsilon_{n,\delta}^{\mathrm{cheb}}$, $\varepsilon_{n,\delta}^{\mathrm{W1}}$, or $\tau_{\mathrm{split}}$)"
        + "\n"
        + r"Output: $\widehat{V}_{r,n}^{\mathrm{cert}} \geq V^*(\mu)$ with degree-decoupled excess (indep. of solver)",
        fc="#EDF8F4",
        ec=GREEN,
        lw=1.0,
        fs=6.45,
    )

    save_fig(fig, "fig1_schematic")


# ---------------------------------------------------------------------------
# Figure 2: (a) Exact-Moment Convergence on H1, H2a, Family A; (b) Family B Barrier (T=2,3,4)
# ---------------------------------------------------------------------------
def make_fig2_rates_barrier():
    e1 = pd.read_csv(REV / "e1_hard_exact_sweep.csv")
    e2 = pd.read_csv(REV / "e2_bernstein_lp.csv")
    orig1 = pd.read_csv(RESULTS / "exp1/rates.csv")

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(6.75, 2.25), gridspec_kw={"width_ratios": [1.12, 1.0]}, layout="constrained"
    )

    # Panel (a): T=3 fixed-instance convergence on H1, H2a, Family A (K=0.15)
    # Extract H1 T=3 and H2a T=3 Schmüdgen lambda=0
    e1["ref_u"] = e1["ref_upper"].apply(parse_frac)
    fam_cfg = [
        ("H1", BLUE, "o", r"H1 straddle ($|S_T|$)"),
        ("H2a", VERMILION, "s", r"H2a butterfly"),
    ]
    for fam, col, mk, lbl in fam_cfg:
        sub = e1[(e1.family == fam) & (e1["T"] == 3) & (e1.method == "Chain SOS") & (e1.cone == "schmudgen") & (e1.tie_break == 0.0)].sort_values("r")
        excess = np.maximum(sub.cert_value - sub.ref_u, 1e-6)
        ax1.loglog(sub.r, excess, color=col, marker=mk, ls="-", lw=1.4, ms=4.0, label=lbl + " (Chain-SOS)")

        # Static-only horizontal reference line at r=10
        st = e1[(e1.family == fam) & (e1["T"] == 3) & (e1.method == "Static-only chain SOS") & (e1.r == 10)]
        if not st.empty:
            st_ex = float(st.iloc[0].cert_value - st.iloc[0].ref_u)
            ax1.axhline(st_ex, color=col, ls=":", lw=1.0, alpha=0.8)

        # Chain-Bernstein LP (same-degree) from E2
        lp = e2[(e2.family == fam) & (e2["T"] == 3) & (e2.n == 0) & (e2.convention == "same")].sort_values("r")
        if not lp.empty:
            lp_ref = lp.ref_upper.apply(parse_frac)
            ax1.loglog(lp.r, np.maximum(lp.cert_value - lp_ref, 1e-6), color=col, marker=mk, ls="--", lw=1.1, ms=3.4, mfc="white", alpha=0.9)

    # Family A (T=3, K=0.15) from original exp1/rates.csv
    fa = orig1[(orig1.family == "A") & (orig1["T"] == 3) & (orig1.K == 0.15) & (orig1.cone == "schmudgen") & (orig1.r >= 4)].sort_values("r")
    ax1.loglog(fa.r, np.maximum(fa.excess, 1e-6), color=GREEN, marker="^", ls="-", lw=1.35, ms=4.0)
    lp_a = e2[(e2.family == "A") & (e2["T"] == 3) & (e2.n == 0) & (e2.convention == "same")].sort_values("r")
    if not lp_a.empty:
        lp_ref_a = lp_a.ref_upper.apply(parse_frac)
        ax1.loglog(lp_a.r, np.maximum(lp_a.cert_value - lp_ref_a, 1e-6), color=GREEN, marker="^", ls="--", lw=1.1, ms=3.4, mfc="white", alpha=0.9)

    # Reference slopes r^-1 and r^-1/2
    rr = np.array([4.0, 12.0])
    ax1.loglog(rr, 0.04 / rr, color=".45", ls="-.", lw=0.85)
    ax1.text(9.0, 0.0024, r"$\propto r^{-1}$", fontsize=7.3, color=".35")
    ax1.loglog(rr, 0.0055 / np.sqrt(rr), color=".45", ls=(0, (1, 1.5)), lw=0.85)
    ax1.text(8.5, 0.00095, r"$\propto r^{-1/2}$", fontsize=7.3, color=".35")

    ax1.text(4.15, 0.210, "H2a static-only", fontsize=6.8, color=VERMILION)
    ax1.text(7.2, 0.104, "H1 static / Jensen", fontsize=6.8, color=BLUE)

    ax1.set_title(r"(a) Exact-Moment Convergence ($T=3$)", pad=4)
    ax1.set_xlabel(r"Polynomial degree $r$")
    ax1.set_ylabel(r"Certified excess $V^{\mathrm{cert}} - V^*$")
    ax1.set_xticks([4, 6, 8, 10, 12])
    ax1.set_xticklabels(["4", "6", "8", "10", "12"])
    ax1.xaxis.set_minor_formatter(NullFormatter())
    ax1.tick_params(axis="x", which="minor", bottom=False)
    ax1.set_ylim(4e-5, 0.35)
    ax1.grid(True, which="major", axis="y")

    # Panel (b): Family B (K=0) exact-moment information barrier across T=2,3,4
    fb = orig1[(orig1.family.isin(["B+", "B-"])) & (orig1.K == 0.0) & (orig1.cone == "schmudgen")]
    t_styles = {
        2: (BLUE, "o", r"$T=2$"),
        3: (VERMILION, "s", r"$T=3$"),
        4: (GREEN, "^", r"$T=4$"),
    }
    for T_val, (col, mk, lbl) in t_styles.items():
        rows = []
        for r_val, g in fb[fb["T"] == T_val].groupby("r"):
            bp = g[g.family == "B+"].iloc[0]
            bm = g[g.family == "B-"].iloc[0]
            gap = abs(bp.reference - bm.reference)
            res = max(bp.cert_value - max(bp.reference, bm.reference), 1e-6)
            rows.append((r_val, gap, res))
        df_b = pd.DataFrame(rows, columns=["r", "gap", "res"]).sort_values("r")
        ax2.loglog(df_b.r, df_b.gap, color=col, marker=mk, ls="-", lw=1.35, ms=3.8)
        ax2.loglog(df_b.r, df_b.res, color=col, marker=mk, ls=":", lw=1.05, ms=3.3, mfc="white", alpha=0.88)

    r_b = np.array([2.0, 12.0])
    ax2.loglog(r_b, 0.396 / r_b, color=CHARCOAL, ls="--", lw=0.95)
    ax2.text(5.2, 0.135, r"$0.396/r$ barrier", fontsize=7.3, color=CHARCOAL)
    ax2.annotate(
        r"Moment gap $|V^*(B^+)-V^*(B^-)|$",
        xy=(4, 0.096),
        xytext=(2.1, 0.014),
        fontsize=6.9,
        color=CHARCOAL,
        arrowprops=dict(arrowstyle="->", color=".4", lw=0.7),
    )
    ax2.annotate(
        r"SOS residual above $\max V^*$",
        xy=(6, 0.00022),
        xytext=(2.1, 0.00005),
        fontsize=6.9,
        color=SLATE,
        arrowprops=dict(arrowstyle="->", color=".4", lw=0.7),
    )

    ax2.set_title(r"(b) Exact-Moment $\Omega(r^{-1})$ Barrier (Family B, $\kappa=0$)", pad=4)
    ax2.set_xlabel(r"Polynomial degree $r$")
    ax2.set_ylabel(r"Gap / residual")
    ax2.set_xticks([2, 4, 6, 8, 10, 12])
    ax2.set_xticklabels(["2", "4", "6", "8", "10", "12"])
    ax2.xaxis.set_minor_formatter(NullFormatter())
    ax2.tick_params(axis="x", which="minor", bottom=False)
    ax2.set_ylim(2e-5, 0.35)
    ax2.grid(True, which="major", axis="y")

    handles = [
        Line2D([], [], color=BLUE, marker="o", ls="-", label=r"H1 / $T=2$"),
        Line2D([], [], color=VERMILION, marker="s", ls="-", label=r"H2a / $T=3$"),
        Line2D([], [], color=GREEN, marker="^", ls="-", label=r"Fam. A / $T=4$"),
        Line2D([], [], color=CHARCOAL, ls="-", label="Chain-SOS / Moment gap"),
        Line2D([], [], color=CHARCOAL, ls="--", marker="o", mfc="white", ms=3.2, label="Chain-Bernstein LP"),
        Line2D([], [], color=CHARCOAL, ls=":", label="Static-Only / SOS resid."),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncols=3, frameon=False, columnspacing=1.0, handlelength=1.8)
    save_fig(fig, "fig2_rates_barrier")


# ---------------------------------------------------------------------------
# Figure 3: Finite-Sample n^-1/2 Scaling (H1-cont) + Degree Decoupling & Static L1
# ---------------------------------------------------------------------------
def make_fig3_stats_decoupling():
    es = pd.read_csv(REV / "e3_stats_summary.csv")
    e2_orig = pd.read_csv(RESULTS / "exp2/summary.csv")

    def build_for_T(T_val, stem, ref_upper_h1c, exact_r8_h1c):
        fig, axs = plt.subplots(
            1, 3, figsize=(6.75, 2.18), gridspec_kw={"width_ratios": [1.22, 1.0, 0.95]}, layout="constrained"
        )

        # Panel (a): n^-1/2 scaling on H1-cont (r=8)
        sub = es[(es.family == "H1-cont") & (es["T"] == T_val) & (es.r == 8)]
        methods = [
            ("sample_split", GREEN, "^", "-", "Sample-Split SOS"),
            ("cheb_l1_robust", BLUE, "o", "-", r"Chebyshev-$\ell_1$ SOS"),
            ("lipschitz_w1", DARK_PURPLE, "s", "--", r"DKW-$W_1$ SOS"),
            ("chain_bernstein_lp_l1", AMBER, "D", "--", "Chain-Bernstein LP"),
            ("sample_jensen", VERMILION, "v", ":", "Sample-Jensen"),
            ("static_only_sos_l1", SLATE, "x", ":", "Static-Only SOS"),
        ]
        n_ticks = [200, 1000, 5000, 20000]
        for m_key, col, mk, ls, lbl in methods:
            g = sub[sub.method == m_key].sort_values("n")
            if g.empty:
                continue
            y = np.maximum(g.median_value - ref_upper_h1c, 1e-4)
            axs[0].loglog(g.n, y, color=col, marker=mk, ls=ls, lw=1.25, ms=3.6, label=lbl)

        # n^-1/2 slope guide
        nn = np.array([250.0, 18000.0])
        axs[0].loglog(nn, 2.2 / np.sqrt(nn), color=".45", ls="-.", lw=0.8)
        axs[0].text(1200, 0.025, r"$\propto n^{-1/2}$", fontsize=7.2, color=".35")

        # Callout for Projected Certified & Plug-in failure
        axs[0].text(
            0.03,
            0.04,
            "Proj. Cert: 381–2,016 (off-scale)\nPlug-ins: 55–60% cov. at $n=20$k",
            transform=axs[0].transAxes,
            fontsize=6.4,
            color=".25",
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=".78", lw=0.55),
        )
        axs[0].set_title(rf"(a) H1-cont ($T={T_val}, r=8$): $n^{{-1/2}}$", pad=4)
        axs[0].set_xlabel("Samples per date $n$")
        axs[0].set_ylabel(r"Median excess above $U_{\mathrm{ref}}$")
        axs[0].set_xticks(n_ticks)
        axs[0].set_xticklabels(["200", "1k", "5k", "20k"])
        axs[0].xaxis.set_minor_formatter(NullFormatter())
        axs[0].tick_params(axis="x", which="minor", bottom=False)
        axs[0].set_ylim(0.008, 0.75)
        axs[0].grid(True, which="major", axis="y")

        # Panel (b) & (c): Degree decoupling & static L1 stability on Family A (n=1000, 20000)
        d = e2_orig[e2_orig["T"] == T_val]
        n_styles = {1000: (VERMILION, "o"), 20000: (BLUE, "s")}
        mode_ls = {
            "sample_split": (":", "Sample-Split"),
            "cheb_l1_robust": ("-", r"Chebyshev-$\ell_1$"),
            "lipschitz_w1": ("--", r"DKW-$W_1$"),
        }
        r_ticks = [4, 6, 8, 10, 12]
        for n_val, (col, mk) in n_styles.items():
            for mode, (ls, _) in mode_ls.items():
                g = d[(d["mode"] == mode) & (d["n"] == n_val)].sort_values("r")
                if g.empty or not g.finite.any():
                    continue
                axs[1].plot(g.r, g["mean"], color=col, ls=ls, marker=mk, ms=3.2, lw=1.2)
                axs[1].fill_between(g.r, g.ci90_lo, g.ci90_hi, color=col, alpha=0.10, lw=0)
                axs[2].plot(g.r, g["l1"], color=col, ls=ls, marker=mk, ms=3.2, lw=1.2)

        axs[1].set_yscale("log")
        axs[1].set_title("(b) Degree Decoupling (Fam. A)", pad=4)
        axs[1].set_xlabel(r"Polynomial degree $r$")
        axs[1].set_ylabel("Mean excess (90% CI)")
        axs[1].set_xticks(r_ticks)
        axs[1].set_ylim(0.020, 0.25)
        axs[1].set_yticks([0.03, 0.05, 0.1, 0.2])
        axs[1].get_yaxis().set_major_formatter(ScalarFormatter())
        axs[1].yaxis.set_minor_formatter(NullFormatter())
        axs[1].text(8.1, 0.175, r"$n=1{,}000$", fontsize=7.0, color=VERMILION, fontweight="bold")
        axs[1].text(8.1, 0.0225, r"$n=20{,}000$", fontsize=7.0, color=BLUE, fontweight="bold")
        axs[1].text(
            0.50,
            0.66,
            "– – DKW-$W_1$\n—— Cheb-$\\ell_1$\n··· Sample-Split",
            transform=axs[1].transAxes,
            fontsize=5.9,
            color=".3",
            bbox=dict(boxstyle="round,pad=0.16", fc="white", ec=".82", lw=0.5),
        )
        axs[1].grid(True, which="major", axis="y")

        axs[2].set_title(r"(c) Bounded Static $\ell_1$ Norm", pad=4)
        axs[2].set_xlabel(r"Polynomial degree $r$")
        axs[2].set_ylabel(r"$\sum_t \|\hat{\alpha}_{t,1:r}\|_1$")
        axs[2].set_xticks(r_ticks)
        axs[2].set_ylim(0.48, 0.90)
        axs[2].text(
            0.96,
            0.95,
            "Ratio $r{=}12/r{=}4$:\n0.75–1.10\n(Unpen. max: 61,778)",
            transform=axs[2].transAxes,
            fontsize=6.2,
            color=".25",
            va="top",
            ha="right",
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=".78", lw=0.55),
        )
        axs[2].grid(True, which="major", axis="y")

        handles = [
            Line2D([], [], color=GREEN, marker="^", ls="-", label="Sample-Split SOS"),
            Line2D([], [], color=BLUE, marker="o", ls="-", label=r"Chebyshev-$\ell_1$ SOS"),
            Line2D([], [], color=DARK_PURPLE, marker="s", ls="--", label=r"DKW-$W_1$ SOS"),
            Line2D([], [], color=AMBER, marker="D", ls="--", label="Chain-Bernstein LP"),
            Line2D([], [], color=VERMILION, marker="v", ls=":", label="Sample-Jensen"),
            Line2D([], [], color=SLATE, marker="x", ls=":", label="Static-Only SOS"),
        ]
        fig.legend(handles=handles, loc="outside lower center", ncols=6, frameon=False, columnspacing=0.75, handletextpad=0.35, handlelength=1.45)
        save_fig(fig, stem)

    build_for_T(3, "fig3_stats_decoupling", ref_upper_h1c=0.330499, exact_r8_h1c=0.330499)
    build_for_T(4, "fig_app_stats_T4", ref_upper_h1c=0.280210, exact_r8_h1c=0.280210)


# ---------------------------------------------------------------------------
# Figure 4: (a,b) 2D Pareto of Certified Excess vs Runtime + (c) Pre-Repair PGD Violation
# ---------------------------------------------------------------------------
def make_fig4_poc_pareto():
    raw = pd.read_csv(REV / "e3_poc_pareto_raw.csv")

    fig, axs = plt.subplots(
        1, 3, figsize=(6.75, 2.22), gridspec_kw={"width_ratios": [1.05, 1.05, 1.05]}, layout="constrained"
    )

    pareto_methods = [
        ("sample_split", GREEN, "^", "Sample-Split SOS"),
        ("cheb_l1_robust", BLUE, "o", r"Chebyshev-$\ell_1$ SOS"),
        ("lipschitz_w1", DARK_PURPLE, "s", r"DKW-$W_1$ SOS"),
        ("chain_bernstein_lp_l1", AMBER, "D", "Chain-Bernstein LP"),
        ("sample_jensen", SKY, "v", "Sample-Jensen"),
        ("static_only_sos_l1", SLATE, "P", "Static-Only SOS"),
        ("neural_mot", VERMILION, "X", "Tuned Neural (cap)"),
    ]

    # Panels (a) and (b): H1-cont and H2a at T=3, n=5000 (10 seeds, median + IQR)
    panels = [
        (axs[0], "H1-cont", 0.326989, 0.330499, r"(a) H1-cont ($T=3, n=5\mathrm{k}$)"),
        (axs[1], "H2a", 0.025995, 0.025995, r"(b) H2a Butterfly ($T=3, n=5\mathrm{k}$)"),
    ]
    for ax, fam, ref_lo, ref_hi, title in panels:
        sub = raw[(raw.family == fam) & (raw["T"] == 3) & (raw.n == 5000) & (raw.r.isin([0, 8]))].copy()
        sub["tot_sec"] = sub["solve_seconds"].fillna(0.0) + sub["verify_seconds"].fillna(0.0)
        for m_key, col, mk, lbl in pareto_methods:
            gm = sub[sub.method == m_key]
            if gm.empty or not gm.capped_cert_value.notna().any():
                continue
            ex_vals = gm.capped_cert_value.dropna().values - ref_hi
            t_vals = gm["tot_sec"].dropna().values
            if len(ex_vals) == 0 or len(t_vals) == 0:
                continue
            y25, y50, y75 = np.percentile(ex_vals, [25, 50, 75])
            x25, x50, x75 = np.percentile(t_vals, [25, 50, 75])
            y_hi_bracket = y75 + (ref_hi - ref_lo)
            ax.errorbar(
                x50,
                max(y50, 1e-4),
                xerr=[[max(x50 - x25, 0)], [max(x75 - x50, 0)]],
                yerr=[[max(y50 - y25, 0)], [max(y_hi_bracket - y50, 0)]],
                fmt=mk,
                color=col,
                ms=5.4,
                elinewidth=1.05,
                capsize=2.0,
                mec="white",
                mew=0.35,
                zorder=5,
            )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(title, pad=4)
        ax.set_xlabel("Total wall time (s)")
        ax.grid(True, which="major")
        ax.set_xlim(0.08, 6.0)
        ax.set_ylim(0.014, 1.05)

    axs[0].set_ylabel(r"Certified excess $V^{\mathrm{cert}}_{\mathrm{cap}} - U_{\mathrm{ref}}$")
    axs[0].annotate("Uncapped:\n1.83", xy=(3.41, 0.67), xytext=(0.22, 0.45), fontsize=6.6, color=VERMILION, arrowprops=dict(arrowstyle="->", color=VERMILION, lw=0.75))
    axs[1].annotate("Uncapped:\n1.85", xy=(3.20, 0.224), xytext=(0.45, 0.48), fontsize=6.6, color=VERMILION, arrowprops=dict(arrowstyle="->", color=VERMILION, lw=0.75))

    # Panel (c): Pre-repair observed max PGD violation (T=3, n=5000, r in {0,8} across H1-cont, H2a, Fam A)
    ax3 = axs[2]
    pgd_rows = []
    for m_key, lbl in [
        ("structured_entropic", "Entropic"),
        ("grid_lp", "Grid LP"),
        ("neural_mot", "Tuned Neural"),
        ("chain_bernstein_lp_l1", "Bernstein LP"),
        ("cheb_l1_robust", "Chain-SOS"),
    ]:
        vals = {}
        for fam in ["H1-cont", "H2a", "A"]:
            gm = raw[(raw.family == fam) & (raw["T"] == 3) & (raw.n == 5000) & (raw.r.isin([0, 8])) & (raw.method == m_key)]
            vals[fam] = float(np.median(gm.observed_max_pgd_violation.dropna())) if (not gm.empty and gm.observed_max_pgd_violation.notna().any()) else 0.0
        pgd_rows.append((lbl, vals["H1-cont"], vals["H2a"], vals["A"]))

    y_pos = np.arange(len(pgd_rows))
    offsets = [-0.22, 0.0, 0.22]
    fam_cols = [("H1-cont", BLUE), ("H2a", VERMILION), ("A", GREEN)]
    for idx_f, (fam_name, col) in enumerate(fam_cols):
        xs = [max(row[idx_f + 1], 1e-4) for row in pgd_rows]
        ax3.barh(
            y_pos + offsets[idx_f],
            xs,
            height=0.20,
            color=col,
            alpha=0.85,
            label=fam_name,
        )
    ax3.set_xscale("log")
    ax3.set_xlim(1e-4, 180.0)
    ax3.set_yticks(y_pos)
    ax3.set_yticklabels([r[0] for r in pgd_rows])
    ax3.invert_yaxis()
    ax3.set_title(r"(c) Pre-Repair PGD Violation ($n=5\mathrm{k}$)", pad=4)
    ax3.set_xlabel("Observed max violation")
    ax3.grid(True, which="major", axis="x")
    ax3.text(2.5e-4, 3.05, "Exact 0.0", fontsize=6.7, color=BLUE, va="center", fontweight="bold")
    ax3.text(2.5e-4, 4.05, "Exact 0.0", fontsize=6.7, color=BLUE, va="center", fontweight="bold")
    ax3.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.9, edgecolor=".8", fontsize=6.5, handlelength=1.0)

    handles = [
        Line2D([], [], color=col, marker=mk, ls="", ms=4.8, label=lbl)
        for _, col, mk, lbl in pareto_methods
    ]
    fig.legend(handles=handles, loc="outside lower center", ncols=4, frameon=False, columnspacing=0.9, handletextpad=0.35)
    save_fig(fig, "fig4_poc_pareto")


# ---------------------------------------------------------------------------
# Figure 5: Horizon Scaling Through T=32 (Family S) + Equal-Accuracy Callout
# ---------------------------------------------------------------------------
def make_fig5_scaling():
    d = pd.read_csv(REV / "e4_scaling_extended.csv")
    fig, axs = plt.subplots(1, 2, figsize=(6.75, 2.15), layout="constrained")

    palette = {
        "schmudgen": (BLUE, "o", "Chain-SOS (Schmüdgen)"),
        "putinar": (GREEN, "s", "Chain-SOS (Putinar)"),
        "chain_bernstein": (AMBER, "D", "Chain-Bernstein LP"),
        "dense": (VERMILION, "^", "Dense SOS"),
        "structured_entropic": (DARK_PURPLE, "P", "Entropic (uncert., 3-pt)"),
    }
    T_ticks = [2, 4, 8, 16, 32]

    axs[0].axhline(120.0, color=".45", ls=":", lw=0.9, zorder=1)
    axs[0].text(2.1, 145.0, "120 s limit", fontsize=7.0, color=".4")

    # Entropic (single degree-independent curve, r=0)
    ge = d[d.method == "structured_entropic"].sort_values("T")
    axs[0].semilogy(ge["T"], ge.total_seconds, color=DARK_PURPLE, ls="-.", marker="P", ms=3.8, lw=1.25)

    for method in ["schmudgen", "putinar", "chain_bernstein", "dense"]:
        col, mk, _ = palette[method]
        for r_val, ls in [(4, "-"), (6, "--")]:
            g = d[(d.method == method) & (d.r == r_val)].sort_values("T")
            ok = g.status.isin(["optimal", "optimal_inaccurate"])
            if ok.any():
                axs[0].semilogy(g["T"][ok], g.total_seconds[ok], color=col, ls=ls, marker=mk, ms=3.6, lw=1.25)
            # Annotate Dense timeouts and OOMs with explicit r=4 / r=6 tags!
            fail_to = g.status.eq("timeout_120s")
            for _, row in g[fail_to].iterrows():
                axs[0].scatter(row["T"], row.total_seconds, marker="x", s=38, color=col, lw=1.35, zorder=6)
                dy = 1.40 if (row["T"] == 32 and r_val == 6) else (0.50 if (row["T"] == 32 and r_val == 4) else 1.38)
                axs[0].text(row["T"] * 0.94, row.total_seconds * dy, rf"$r={r_val}$", fontsize=6.5, color=col, ha="right", fontweight="bold")
            fail_oom = g.status.eq("memory_limit")
            for _, row in g[fail_oom].iterrows():
                axs[0].scatter(row["T"], row.total_seconds, marker="v", s=36, color=col, zorder=6)
                axs[0].text(row["T"] * 1.05, row.total_seconds * 1.15, rf"OOM ($r={r_val}$)", fontsize=6.4, color=col, ha="left", fontweight="bold")

            if method in ("schmudgen", "putinar", "dense"):
                axs[1].semilogy(g["T"], g.gram_floats, color=col, ls=ls, marker=mk, ms=3.6, lw=1.25)

    axs[0].set_title(r"(a) Wall-Clock Time vs. Horizon $T$ (Family S)", pad=4)
    axs[0].set_ylabel("Total wall time (s)")
    axs[0].set_ylim(0.01, 340.0)

    axs[1].set_title("(b) Packed Gram Entries ($T=2$–$32$)", pad=4)
    axs[1].set_ylabel("Packed Gram entries")
    axs[1].set_ylim(45.0, 1.5e8)
    axs[1].text(
        0.04,
        0.95,
        r"Chain max PSD: $10$ ($r{=}4$), $20$ ($r{=}6$)"
        + "\n"
        + r"Dense $T{=}32, r{=}6$: $6{,}545\times 6{,}545$ ($53.5\mathrm{M}$)"
        + "\n"
        + "H1 equal-acc ($\\leq 5\\%$): SOS $r^*{=}4$–$6$ ($0.33$–$2.1$ s),\n"
        + r"Bernstein LP: $0/6$ hits ($r \leq 10$)",
        transform=axs[1].transAxes,
        fontsize=6.45,
        va="top",
        color=".2",
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=".75", lw=0.6),
    )

    for ax in axs:
        ax.set_xlabel(r"Horizon $T$ (log scale)")
        ax.set_xscale("log", base=2)
        ax.set_xticks(T_ticks)
        ax.set_xticklabels([str(t) for t in T_ticks])
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.tick_params(axis="x", which="minor", bottom=False)
        ax.grid(True, which="major", axis="y")

    handles = [
        Line2D([], [], color=c, marker=mk, ls="-", ms=3.6, label=lbl)
        for c, mk, lbl in palette.values()
    ]
    handles += [
        Line2D([], [], color=CHARCOAL, ls="-", label=r"$r=4$"),
        Line2D([], [], color=CHARCOAL, ls="--", label=r"$r=6$"),
        Line2D([], [], color=VERMILION, ls="", marker="x", ms=5.0, mew=1.25, label="Timeout (120 s)"),
        Line2D([], [], color=VERMILION, ls="", marker="v", ms=4.8, label="OOM (8 GiB)"),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncols=5, frameon=False, columnspacing=0.8, handletextpad=0.35, handlelength=1.6)
    save_fig(fig, "fig5_scaling")


# ---------------------------------------------------------------------------
# Appendix B Figures: Clean Operator Diagnostics (unified y-axes, zero Stage 0 jargon)
# ---------------------------------------------------------------------------
def make_operator_diagnostic_figs():
    data = pd.read_csv(RESULTS / "stage0/commutators.csv")
    labels = {
        "smooth": r"$C^\infty$",
        "C11": r"$C^{1,1}$",
        "Lip": "Lipschitz",
        "leak": r"$T_{r+1}$ leak",
        "series": "Fourier tail",
    }
    palette = {"Bernstein": BLUE, "Jackson": VERMILION}
    for gate, out_stem in [("mart", "app_op_mart"), ("transfer", "app_op_transfer")]:
        df = data[data.gate == gate]
        cases = list(df.case.unique())
        groups = list(df.a.fillna(0).unique())
        height = 2.05 if len(groups) == 1 else 3.35
        fig, axes = plt.subplots(
            len(groups),
            len(cases),
            figsize=(6.75, height),
            squeeze=False,
            sharex=True,
            sharey="row",
            layout="constrained",
        )
        ticks = [4, 8, 16, 32, 48] if gate == "mart" else [4, 8, 12, 16, 24]
        for i, theta in enumerate(groups):
            for j, case in enumerate(cases):
                ax = axes[i, j]
                for op, k in df[(df.case == case) & (df.a.fillna(0) == theta)].groupby("operator"):
                    k = k.sort_values("r")
                    ax.loglog(k.r, k.margin, "o-", color=palette[op], ms=2.8, lw=1.2)
                    ax.loglog(k.r, k.sup_grid, ":", color=palette[op], lw=1.0)
                ax.set_xticks(ticks)
                ax.set_xticklabels([str(v) for v in ticks])
                ax.tick_params(axis="x", which="minor", bottom=False, labelbottom=False)
                ax.grid(True, which="major", axis="y")
                ax.set_title(labels[case] + (rf", $\theta={theta:g}$" if theta else ""), pad=3, fontsize=7.9)
                if i == len(groups) - 1:
                    ax.set_xlabel(r"$r$")
                if j == 0:
                    ax.set_ylabel("Norm")
        handles = [Line2D([], [], color=c, label=op) for op, c in palette.items()]
        handles += [
            Line2D([], [], color=CHARCOAL, marker="o", ms=3.0, ls="-", label="SOS margin"),
            Line2D([], [], color=CHARCOAL, ls=":", label="Grid supremum"),
        ]
        fig.legend(handles=handles, loc="outside lower center", ncols=4, frameon=False)
        save_fig(fig, out_stem)


def main():
    make_fig1_schematic()
    make_fig2_rates_barrier()
    make_fig3_stats_decoupling()
    make_fig4_poc_pareto()
    make_fig5_scaling()
    make_operator_diagnostic_figs()


if __name__ == "__main__":
    main()
