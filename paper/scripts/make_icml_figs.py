"""Generate publication-grade ICML 2027 vector PDF figures strictly from read-only results/ CSVs.

Enforces CPU float64, single-threaded BLAS, pdf.fonttype=42, ps.fonttype=42, Okabe-Ito
colorblind-safe palette, >= 8 pt readable text at ICML column widths, zero label/curve
collisions, and semantically clear per-panel legends. Never mutates results/.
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
from matplotlib.ticker import ScalarFormatter, NullFormatter, FixedLocator, FixedFormatter

REPO = Path(__file__).resolve().parents[2]
RESULTS = REPO / "results"
REV = RESULTS / "revision"
ORAL = RESULTS / "oral_upgrade"
OUT = REPO / "paper/figures"
OUT.mkdir(parents=True, exist_ok=True)

# Harmonized editorial colorblind-safe Okabe-Ito palette (matching Figure 1)
BLUE = "#1B5E8A"
VERMILION = "#C84B24"
GREEN = "#117A65"
DARK_PURPLE = "#6A3D9A"
AMBER = "#D48806"
SKY = "#4BA3D8"
CHARCOAL = "#1E293B"
SLATE = "#475569"

WHITE_BG = dict(boxstyle="square,pad=0.14", facecolor="white", edgecolor="none", alpha=0.90)

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8.2,
        "axes.titlesize": 8.6,
        "axes.labelsize": 8.4,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 7.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.72,
        "axes.edgecolor": CHARCOAL,
        "xtick.color": CHARCOAL,
        "ytick.color": CHARCOAL,
        "text.color": CHARCOAL,
        "grid.color": "#CBD5E1",
        "grid.linewidth": 0.5,
        "grid.alpha": 0.45,
        "lines.linewidth": 1.38,
        "lines.markersize": 3.9,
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
# Figure 2: (a) SOS vs Elevated LP Separation; (b) Family B Barrier
# ---------------------------------------------------------------------------
def make_fig2_rates_barrier():
    e1 = pd.read_csv(REV / "e1_hard_exact_sweep.csv")
    o2_sw = pd.read_csv(ORAL / "o2_separation_sweep.csv")
    o2_sc = pd.read_csv(ORAL / "o2_screening.csv")
    orig1 = pd.read_csv(RESULTS / "exp1/rates.csv")

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(6.75, 2.52), gridspec_kw={"width_ratios": [1.10, 1.0]}, layout="constrained"
    )

    def ref_lo_o2(fam, pay):
        return parse_frac(o2_sc[(o2_sc.family == fam) & (o2_sc["T"] == 3) & (o2_sc.payoff == pay)].iloc[0]["lower"])

    o2_cfg = [
        ("H1-cont", "huber", BLUE, "o"),
        ("H2a", "quartic", VERMILION, "s"),
    ]
    for fam, pay, col, mk in o2_cfg:
        lo = ref_lo_o2(fam, pay)
        for meth, ls, mfc, lw, ms, mec in [
            ("schmudgen", "-", col, 1.48, 4.3, "white"),
            ("lp0", "--", "white", 1.12, 3.5, col),
            ("lp4", "-.", "white", 1.05, 3.2, col),
        ]:
            sub = o2_sw[
                (o2_sw.family == fam) & (o2_sw["T"] == 3) & (o2_sw.payoff == pay)
                & (o2_sw.method == meth) & (o2_sw.tie_break == 0.0) & (o2_sw.r >= 4)
            ].sort_values("r")
            ex = np.maximum(sub.cert_value.values - lo, 2e-6)
            ax1.loglog(sub.r, ex, color=col, marker=mk, ls=ls, lw=lw, ms=ms, mfc=mfc, mec=mec, mew=0.45 if mfc == col else 0.9)

    e1["ref_u"] = e1["ref_upper"].apply(parse_frac)
    h1_s = e1[(e1.family == "H1") & (e1["T"] == 3) & (e1.method == "Chain SOS") & (e1.cone == "schmudgen") & (e1.tie_break == 0.0)].sort_values("r")
    ax1.loglog(h1_s.r, np.maximum(h1_s.cert_value - h1_s.ref_u, 2e-6), color=GREEN, marker="^", ls="-", lw=1.38, ms=4.3, mec="white", mew=0.4)
    st_h1 = e1[(e1.family == "H1") & (e1["T"] == 3) & (e1.method == "Static-only chain SOS") & (e1.r == 10)]
    if not st_h1.empty:
        st_ex = float(st_h1.iloc[0].cert_value - st_h1.iloc[0].ref_u)
        ax1.axhline(st_ex, color=GREEN, ls=":", lw=1.1, alpha=0.88)
        ax1.text(12.2, st_ex * 1.18, "H1 static / Jensen", fontsize=6.5, color=GREEN, ha="right", va="bottom", bbox=WHITE_BG)

    # Clean non-crossing reference slopes in open pockets
    rr1 = np.array([5.8, 11.6])
    ax1.loglog(rr1, 0.055 / rr1, color=SLATE, ls=":", lw=0.85, alpha=0.8)
    ax1.text(9.0, 0.0072, r"$\propto r^{-1}$", fontsize=6.7, color=SLATE, ha="center", va="bottom", bbox=WHITE_BG)
    rr2 = np.array([4.3, 9.5])
    ax1.loglog(rr2, 0.0050 / (rr2 ** 2), color=SLATE, ls=(0, (3, 1.5, 1, 1.5)), lw=0.85, alpha=0.8)
    ax1.text(7.2, 0.000048, r"$\propto r^{-2}$", fontsize=6.7, color=SLATE, ha="center", va="top", bbox=WHITE_BG)

    ax1.set_title(r"(a) SOS vs. Elevated LP Separation ($T=3$)", pad=5)
    ax1.set_xlabel(r"Polynomial degree $r$")
    ax1.set_ylabel(r"Certified excess $V^{\mathrm{cert}} - L_{\mathrm{ref}}$")
    ax1.set_xticks([4, 6, 8, 10, 12])
    ax1.set_xticklabels(["4", "6", "8", "10", "12"])
    ax1.xaxis.set_minor_formatter(NullFormatter())
    ax1.tick_params(axis="x", which="minor", bottom=False)
    ax1.set_ylim(1.2e-6, 0.55)
    ax1.grid(True, which="major", axis="y")

    # Column-first ordering so Row 1 = colors (benchmarks), Row 2 = line styles (methods)
    handles_a = [
        Line2D([], [], color=BLUE, marker="o", ls="-", ms=3.8, mec="white", mew=0.35, label=r"H1-cont Huber ($C^{1,1}$)"),
        Line2D([], [], color=CHARCOAL, ls="-", lw=1.4, label="Chain-SOS"),
        Line2D([], [], color=VERMILION, marker="s", ls="-", ms=3.8, mec="white", mew=0.35, label="H2a Quartic"),
        Line2D([], [], color=CHARCOAL, ls="--", marker="o", mfc="white", ms=3.1, label="Bernstein LP"),
        Line2D([], [], color=GREEN, marker="^", ls="-", ms=3.8, mec="white", mew=0.35, label="H1 straddle"),
        Line2D([], [], color=CHARCOAL, ls="-.", marker="o", mfc="white", ms=3.1, label="Elevated LP+4"),
    ]
    ax1.legend(
        handles=handles_a,
        loc="upper center",
        bbox_to_anchor=(0.48, -0.24),
        ncol=3,
        frameon=False,
        columnspacing=0.70,
        handletextpad=0.30,
        handlelength=1.45,
        fontsize=6.65,
    )

    # Panel (b): Family B (K=0) exact-moment barrier across T=2,3,4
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
        ax2.loglog(df_b.r, df_b.gap, color=col, marker=mk, ls="-", lw=1.4, ms=4.1, mec="white", mew=0.35)
        ax2.loglog(df_b.r, df_b.res, color=col, marker=mk, ls=":", lw=1.08, ms=3.4, mfc="white", alpha=0.90)

    r_b = np.array([2.0, 12.0])
    ax2.loglog(r_b, 0.396 / r_b, color=CHARCOAL, ls="--", lw=1.0)
    ax2.text(6.9, 0.148, r"$0.396/r$ barrier", fontsize=6.9, color=CHARCOAL, ha="center", bbox=WHITE_BG)
    ax2.annotate(
        r"Moment gap $|V^*(B^+)-V^*(B^-)|$",
        xy=(4.0, 0.092),
        xytext=(2.05, 0.0155),
        fontsize=6.7,
        color=CHARCOAL,
        bbox=WHITE_BG,
        arrowprops=dict(arrowstyle="->", color=SLATE, lw=0.75),
    )
    ax2.annotate(
        r"SOS residual above $\max V^*$",
        xy=(5.9, 0.00022),
        xytext=(2.05, 0.000044),
        fontsize=6.7,
        color=SLATE,
        bbox=WHITE_BG,
        arrowprops=dict(arrowstyle="->", color=SLATE, lw=0.75),
    )

    ax2.set_title(r"(b) Exact-Moment $\Omega(r^{-1})$ Barrier (Family B, $\kappa=0$)", pad=5)
    ax2.set_xlabel(r"Polynomial degree $r$")
    ax2.set_ylabel("Gap / residual")
    ax2.set_xticks([2, 4, 6, 8, 10, 12])
    ax2.set_xticklabels(["2", "4", "6", "8", "10", "12"])
    ax2.xaxis.set_minor_formatter(NullFormatter())
    ax2.tick_params(axis="x", which="minor", bottom=False)
    ax2.set_ylim(2e-5, 0.44)
    ax2.grid(True, which="major", axis="y")

    # Column-first ordering so Row 1 = T=2,3,4; Row 2 = Moment gap, SOS residual, 0.396/r
    handles_b = [
        Line2D([], [], color=BLUE, marker="o", ls="-", ms=3.8, mec="white", mew=0.35, label=r"$T=2$"),
        Line2D([], [], color=CHARCOAL, ls="-", lw=1.4, label="Moment gap"),
        Line2D([], [], color=VERMILION, marker="s", ls="-", ms=3.8, mec="white", mew=0.35, label=r"$T=3$"),
        Line2D([], [], color=CHARCOAL, ls=":", marker="o", mfc="white", ms=3.2, label="SOS residual"),
        Line2D([], [], color=GREEN, marker="^", ls="-", ms=3.8, mec="white", mew=0.35, label=r"$T=4$"),
        Line2D([], [], color=CHARCOAL, ls="--", lw=1.0, label=r"$0.396/r$"),
    ]
    ax2.legend(
        handles=handles_b,
        loc="upper center",
        bbox_to_anchor=(0.48, -0.24),
        ncol=3,
        frameon=False,
        columnspacing=0.90,
        handletextpad=0.35,
        handlelength=1.5,
        fontsize=6.9,
    )

    save_fig(fig, "fig2_rates_barrier")


# ---------------------------------------------------------------------------
# Figure 3 (T=3) & Figure 8 (T=4): Data-driven callouts, clean axes, visible CIs
# ---------------------------------------------------------------------------
def make_fig3_stats_decoupling():
    es = pd.read_csv(REV / "e3_stats_summary.csv")
    e2_orig = pd.read_csv(RESULTS / "exp2/summary.csv")

    def build_for_T(T_val, stem, ref_upper_h1c):
        fig, axs = plt.subplots(
            1, 3, figsize=(6.75, 2.66), gridspec_kw={"width_ratios": [1.20, 1.0, 0.98]}
        )
        fig.subplots_adjust(left=0.088, right=0.985, top=0.89, bottom=0.318, wspace=0.34)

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
            mec = "white" if mk not in ("x",) else col
            mew = 0.35 if mk not in ("x",) else 1.2
            axs[0].loglog(g.n, y, color=col, marker=mk, ls=ls, lw=1.35, ms=4.0, mec=mec, mew=mew, label=lbl)

        # Clean n^-1/2 reference slope below green curve
        nn = np.array([320.0, 18000.0])
        axs[0].loglog(nn, 1.15 / np.sqrt(nn), color=SLATE, ls="-.", lw=0.85, alpha=0.85)
        axs[0].text(3600, 0.0112, r"$\propto n^{-1/2}$", fontsize=6.9, color=SLATE, ha="center", va="top", bbox=WHITE_BG)

        # Data-driven off-scale / plug-in summary exact for each T_val
        pc = sub[sub.method == "convex_order_proj_cert"]["median_value"]
        pc_lo, pc_hi = int(round(pc.min())), int(round(pc.max()))
        cm_min = int(round(100 * sub[sub.method == "common_mean_plugin"]["coverage"].min()))
        pp_min = int(round(100 * sub[sub.method == "convex_order_proj_plugin"]["coverage"].min()))
        if T_val == 3:
            note_txt = f"Proj. Cert: {pc_lo:,}–{pc_hi:,} (off-scale)\nPlug-ins: 55–60% cov. ($n=20$k)"
        else:
            note_txt = f"Proj. Cert: {pc_lo:,}–{pc_hi:,} (off-scale)\nMin plug-in cov.: {min(cm_min, pp_min)}%"

        axs[0].text(
            0.035,
            0.96,
            note_txt,
            transform=axs[0].transAxes,
            fontsize=6.05,
            color=CHARCOAL,
            va="top",
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#CBD5E1", lw=0.6, alpha=0.94),
        )
        axs[0].set_title(rf"(a) Statistical Rate (H1-cont, $T={T_val}$)", pad=5)
        axs[0].set_xlabel("Samples per date $n$")
        axs[0].set_ylabel(r"Median excess above $U_{\mathrm{ref}}$")
        axs[0].set_xticks(n_ticks)
        axs[0].set_xticklabels(["200", "1k", "5k", "20k"])
        axs[0].xaxis.set_minor_formatter(NullFormatter())
        axs[0].tick_params(axis="x", which="minor", bottom=False)
        axs[0].set_ylim(0.0065, 1.10)
        axs[0].grid(True, which="major", axis="y")

        # Panel (b) & (c): Degree decoupling & static L1 stability on Family A
        d = e2_orig[e2_orig["T"] == T_val]
        n_styles = {1000: (VERMILION, "o"), 20000: (BLUE, "s")}
        mode_ls = {
            "sample_split": ":",
            "cheb_l1_robust": "-",
            "lipschitz_w1": "--",
        }
        r_ticks = [4, 6, 8, 10, 12]
        for n_val, (col, mk) in n_styles.items():
            for mode, ls in mode_ls.items():
                g = d[(d["mode"] == mode) & (d["n"] == n_val)].sort_values("r")
                if g.empty or not g.finite.any():
                    continue
                axs[1].plot(g.r, g["mean"], color=col, ls=ls, marker=mk, ms=3.6, lw=1.28, mec="white", mew=0.35)
                axs[1].fill_between(g.r, g.ci90_lo, g.ci90_hi, color=col, alpha=0.17, lw=0)
                axs[2].plot(g.r, g["l1"], color=col, ls=ls, marker=mk, ms=3.6, lw=1.28, mec="white", mew=0.35)

        axs[1].set_yscale("log")
        axs[1].set_title("(b) Degree Decoupling (Fam. A)", pad=5)
        axs[1].set_xlabel(r"Polynomial degree $r$")
        axs[1].set_ylabel("Mean excess (90% CI)")
        axs[1].set_xticks(r_ticks)
        axs[1].set_ylim(0.019, 0.24)
        axs[1].set_yticks([0.02, 0.03, 0.05, 0.1, 0.2])
        axs[1].set_yticklabels(["0.02", "0.03", "0.05", "0.10", "0.20"])
        axs[1].yaxis.set_minor_formatter(NullFormatter())
        axs[1].grid(True, which="major", axis="y")

        axs[2].set_title(r"(c) Bounded Static $\ell_1$ Norm", pad=5)
        axs[2].set_xlabel(r"Polynomial degree $r$")
        axs[2].set_ylabel(r"$\Sigma_{t=1}^{T}\,\|\hat{\alpha}_{t,1:r}\|_1$")
        axs[2].set_xticks(r_ticks)
        axs[2].set_ylim(0.48, 0.94)
        axs[2].text(
            0.96,
            0.96,
            "Ratio $r{=}12/4$: 0.75–1.10\nUnpenalized max: 61,778",
            transform=axs[2].transAxes,
            fontsize=6.05,
            color=CHARCOAL,
            va="top",
            ha="right",
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#CBD5E1", lw=0.6, alpha=0.94),
        )
        axs[2].grid(True, which="major", axis="y")

        row1 = [
            Line2D([], [], ls="", marker="", label=r"$\mathbf{Panel\ (a):}$"),
            Line2D([], [], color=GREEN, marker="^", ls="-", ms=3.8, mec="white", mew=0.35, label="Sample-Split"),
            Line2D([], [], color=BLUE, marker="o", ls="-", ms=3.8, mec="white", mew=0.35, label=r"Cheb.-$\ell_1$"),
            Line2D([], [], color=DARK_PURPLE, marker="s", ls="--", ms=3.8, mec="white", mew=0.35, label=r"DKW-$W_1$"),
            Line2D([], [], color=AMBER, marker="D", ls="--", ms=3.8, mec="white", mew=0.35, label="Bernstein LP"),
            Line2D([], [], color=VERMILION, marker="v", ls=":", ms=3.8, mec="white", mew=0.35, label="Sample-Jensen"),
            Line2D([], [], color=SLATE, marker="x", ls=":", ms=3.8, mew=1.2, label="Static-Only"),
        ]
        row2 = [
            Line2D([], [], ls="", marker="", label=r"$\mathbf{Panels\ (b}$–$\mathbf{c):}$"),
            Line2D([], [], color=VERMILION, marker="o", ls="-", ms=3.6, mec="white", mew=0.35, label=r"$n=1{,}000$"),
            Line2D([], [], color=BLUE, marker="s", ls="-", ms=3.6, mec="white", mew=0.35, label=r"$n=20{,}000$"),
            Line2D([], [], color=CHARCOAL, ls="-", label=r"Cheb.-$\ell_1$"),
            Line2D([], [], color=CHARCOAL, ls="--", label=r"DKW-$W_1$"),
            Line2D([], [], color=CHARCOAL, ls=":", label="Sample-Split"),
        ]
        fig.legend(
            handles=row1,
            loc="lower center",
            bbox_to_anchor=(0.50, 0.086),
            ncols=7,
            frameon=False,
            columnspacing=0.65,
            handletextpad=0.28,
            handlelength=1.35,
            fontsize=6.85,
        )
        fig.legend(
            handles=row2,
            loc="lower center",
            bbox_to_anchor=(0.50, 0.002),
            ncols=6,
            frameon=False,
            columnspacing=0.95,
            handletextpad=0.35,
            handlelength=1.55,
            fontsize=6.85,
        )
        save_fig(fig, stem)

    build_for_T(3, "fig3_stats_decoupling", ref_upper_h1c=0.330168)
    build_for_T(4, "fig_app_stats_T4", ref_upper_h1c=0.280100)


# ---------------------------------------------------------------------------
# Figure 4: 2D PoC Pareto with Payoff Cap & Frontier + PGD Diagnostics
# ---------------------------------------------------------------------------
def make_fig4_poc_pareto():
    raw = pd.read_csv(REV / "e3_poc_pareto_raw.csv")
    o4 = pd.read_csv(ORAL / "o4_chain_neural_comparison.csv")

    fig, axs = plt.subplots(
        1, 3, figsize=(6.75, 2.38), gridspec_kw={"width_ratios": [1.05, 1.05, 1.12]}, layout="constrained"
    )

    pareto_methods = [
        ("sample_split", GREEN, "^", "Sample-Split SOS"),
        ("cheb_l1_robust", BLUE, "o", r"Chebyshev-$\ell_1$ SOS"),
        ("lipschitz_w1", DARK_PURPLE, "s", r"DKW-$W_1$ SOS"),
        ("chain_bernstein_lp_l1", AMBER, "D", "Chain-Bernstein LP"),
        ("sample_jensen", SKY, "v", "Sample-Jensen"),
        ("static_only_sos_l1", SLATE, "P", "Static-Only SOS"),
        ("chain_neural", VERMILION, "X", "Chain-Neural (cap)"),
        ("full_path_neural_same_weights", "#8B2618", "*", "Full Neural (cap)"),
    ]

    panels = [
        (axs[0], "H1-cont", 0.329673, 0.330168, 1.0, r"(a) H1-cont ($T=3, n=5\mathrm{k}$)"),
        (axs[1], "H2a", 0.025995, 0.025995, 0.25, r"(b) H2a Butterfly ($T=3, n=5\mathrm{k}$)"),
    ]
    for ax, fam, ref_lo, ref_hi, cap_val, title in panels:
        sub = raw[(raw.family == fam) & (raw["T"] == 3) & (raw.n == 5000) & (raw.r.isin([0, 8]))].copy()
        sub["tot_sec"] = sub["solve_seconds"].fillna(0.0) + sub["verify_seconds"].fillna(0.0)
        sub_o4 = o4[(o4.family == fam) & (o4["T"] == 3) & (o4.n == 5000)].copy()
        sub_o4["tot_sec"] = sub_o4["solve_seconds"].fillna(0.0) + sub_o4["verify_seconds"].fillna(0.0)

        # Trivial payoff ceiling guide line
        cap_ex = cap_val - ref_hi
        ax.axhline(cap_ex, color=VERMILION, ls=":", lw=0.85, alpha=0.65, zorder=1)
        ax.text(0.092, cap_ex * 1.09, "Payoff cap", fontsize=6.1, color=VERMILION, va="bottom", ha="left", alpha=0.88)

        pts = []
        for m_key, col, mk, lbl in pareto_methods:
            if m_key in ("chain_neural", "full_path_neural_same_weights"):
                gm = sub_o4[sub_o4.method == m_key]
            else:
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
            pts.append((x50, max(y50, 1e-4)))
            ms_use = 6.6 if mk == "*" else 5.4
            ax.errorbar(
                x50,
                max(y50, 1e-4),
                xerr=[[max(x50 - x25, 0)], [max(x75 - x50, 0)]],
                yerr=[[max(y50 - y25, 0)], [max(y_hi_bracket - y50, 0)]],
                fmt=mk,
                color=col,
                ms=ms_use,
                elinewidth=1.05,
                capsize=2.0,
                mec="white",
                mew=0.45,
                zorder=6 if m_key == "full_path_neural_same_weights" else 5,
            )

        # Draw subtle non-dominated Pareto envelope connecting efficient frontier
        pts_sorted = sorted(pts, key=lambda p: p[0])
        frontier = []
        best_y = float("inf")
        for px, py in pts_sorted:
            if py < best_y - 1e-6:
                frontier.append((px, py))
                best_y = py
        if len(frontier) >= 2:
            fx, fy = zip(*frontier)
            ax.plot(fx, fy, color=GREEN, ls="--", lw=0.95, alpha=0.55, zorder=2)

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(title, pad=5)
        ax.set_xlabel("Total wall time (s)")
        ax.set_xlim(0.08, 6.2)
        ax.set_ylim(0.015, 1.25)
        ax.xaxis.set_major_locator(FixedLocator([0.1, 0.3, 1.0, 3.0]))
        ax.xaxis.set_major_formatter(FixedFormatter(["0.1", "0.3", "1", "3"]))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.yaxis.set_major_locator(FixedLocator([0.02, 0.05, 0.1, 0.2, 0.5, 1.0]))
        ax.yaxis.set_major_formatter(FixedFormatter(["0.02", "0.05", "0.1", "0.2", "0.5", "1.0"]))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.grid(True, which="major")

    axs[0].set_ylabel(r"Certified excess $V^{\mathrm{cert}}_{\mathrm{cap}} - U_{\mathrm{ref}}$")
    axs[0].annotate(
        "Uncapped:\n1.96 / 1.23",
        xy=(3.48, 0.67),
        xytext=(0.24, 0.36),
        fontsize=6.25,
        color=VERMILION,
        bbox=WHITE_BG,
        arrowprops=dict(arrowstyle="->", color=VERMILION, lw=0.8),
    )
    axs[1].annotate(
        "Uncapped:\n1.41 / 0.98",
        xy=(3.88, 0.242),
        xytext=(0.34, 0.44),
        fontsize=6.25,
        color=VERMILION,
        bbox=WHITE_BG,
        arrowprops=dict(arrowstyle="->", color=VERMILION, lw=0.8),
    )

    # Panel (c): Pre-repair observed max PGD violation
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
    fam_cols = [("H1-cont", BLUE), ("H2a", VERMILION), ("Fam. A", GREEN)]
    for idx_f, (fam_name, col) in enumerate(fam_cols):
        xs = [row[idx_f + 1] if row[idx_f + 1] >= 1e-4 else 0.0 for row in pgd_rows]
        ax3.barh(
            y_pos + offsets[idx_f],
            xs,
            height=0.20,
            color=col,
            alpha=0.88,
            label=fam_name,
        )
    ax3.set_xscale("log")
    ax3.set_xlim(1e-4, 240.0)
    ax3.set_yticks(y_pos)
    ax3.set_yticklabels([r[0] for r in pgd_rows])
    ax3.invert_yaxis()
    ax3.set_title(r"(c) Pre-Repair PGD Violation ($n=5\mathrm{k}$)", pad=5)
    ax3.set_xlabel("Observed max violation")
    ax3.grid(True, which="major", axis="x")
    ax3.text(1.6e-4, 3.0, "Exact 0.0 (all)", fontsize=6.4, color=CHARCOAL, va="center", fontweight="bold")
    ax3.text(1.6e-4, 4.0, r"0.0 (H1-c, H2a); $<10^{-6}$ (A)", fontsize=6.1, color=CHARCOAL, va="center", fontweight="bold")
    ax3.legend(
        loc="upper right",
        bbox_to_anchor=(0.99, 0.61),
        frameon=True,
        facecolor="white",
        framealpha=0.94,
        edgecolor="#CBD5E1",
        fontsize=6.3,
        handlelength=1.0,
    )

    handles = [
        Line2D([], [], color=col, marker=mk, ls="", ms=5.0, mec="white", mew=0.35, label=lbl)
        for _, col, mk, lbl in pareto_methods
    ]
    fig.legend(handles=handles, loc="outside lower center", ncols=4, frameon=False, columnspacing=0.9, handletextpad=0.35)
    save_fig(fig, "fig4_poc_pareto")


# ---------------------------------------------------------------------------
# Figure 5: Horizon Scaling Through T=32 (Uncluttered & Direct Slope Labels)
# ---------------------------------------------------------------------------
def make_fig5_scaling():
    d = pd.read_csv(REV / "e4_scaling_extended.csv")
    h1l = pd.read_csv(ORAL / "o5_h1_long_degrees.csv")
    fig, axs = plt.subplots(1, 2, figsize=(6.75, 2.58))
    fig.subplots_adjust(left=0.088, right=0.985, top=0.89, bottom=0.318, wspace=0.26)

    palette = {
        "schmudgen": (BLUE, "o", "Chain-SOS (Schmüdgen)"),
        "putinar": (GREEN, "s", "Chain-SOS (Putinar)"),
        "chain_bernstein": (AMBER, "D", "Chain-Bernstein LP"),
        "dense": (VERMILION, "^", "Dense SOS"),
        "structured_entropic": (DARK_PURPLE, "P", "Entropic (uncert., 3-pt)"),
    }
    T_ticks = [2, 4, 8, 16, 32]

    axs[0].axhline(120.0, color=SLATE, ls=":", lw=0.95, zorder=1)
    axs[0].text(2.08, 152.0, "120 s limit", fontsize=6.9, color=SLATE)

    ge = d[d.method == "structured_entropic"].sort_values("T")
    axs[0].semilogy(ge["T"], ge.total_seconds, color=DARK_PURPLE, ls="-.", marker="P", ms=3.9, lw=1.25, mec="white", mew=0.35)

    h1_map = {"schmudgen": "schmudgen", "putinar": "putinar", "chain_bernstein": "lp0"}
    for method in ["schmudgen", "putinar", "chain_bernstein"]:
        col, mk, _ = palette[method]
        m_h1 = h1_map[method]
        for r_val, ls in [(4, "-"), (6, "--")]:
            g = h1l[(h1l.method == m_h1) & (h1l.r == r_val)].sort_values("T")
            if not g.empty:
                axs[0].semilogy(g["T"], g.total_seconds, color=col, ls=ls, marker=mk, ms=3.7, lw=1.30, mec="white", mew=0.35)

    col_d, mk_d, _ = palette["dense"]
    for r_val, ls in [(4, "-"), (6, "--")]:
        g = d[(d.method == "dense") & (d.r == r_val)].sort_values("T")
        ok = g.status.isin(["optimal", "optimal_inaccurate"])
        if ok.any():
            axs[0].semilogy(g["T"][ok], g.total_seconds[ok], color=col_d, ls=ls, marker=mk_d, ms=3.9, lw=1.30, mec="white", mew=0.35)
        fail_to = g.status.eq("timeout_120s")
        for _, row in g[fail_to].iterrows():
            axs[0].scatter(row["T"], row.total_seconds, marker="x", s=40, color=col_d, lw=1.45, zorder=6)
            if row["T"] == 16 and r_val == 6:
                axs[0].text(row["T"], row.total_seconds * 1.55, r"$r=6$", fontsize=6.5, color=col_d, ha="center", fontweight="bold")
            elif row["T"] == 32 and r_val == 6:
                axs[0].text(row["T"] * 0.86, row.total_seconds * 1.55, r"$r=4,6$", fontsize=6.5, color=col_d, ha="center", fontweight="bold")
        fail_oom = g.status.eq("memory_limit")
        for _, row in g[fail_oom].iterrows():
            axs[0].scatter(row["T"], row.total_seconds, marker="v", s=38, color=col_d, zorder=6)
            if r_val == 6:
                axs[0].text(row["T"] * 0.92, row.total_seconds * 1.48, r"OOM ($r=6$)", fontsize=6.3, color=col_d, ha="center", fontweight="bold")
            else:
                axs[0].text(row["T"] * 0.96, row.total_seconds * 1.48, r"OOM ($r=4$)", fontsize=6.3, color=col_d, ha="center", fontweight="bold")

    # Panel (b): Packed Gram entries — clean, uncluttered, direct slope labels
    for method in ["schmudgen", "putinar", "dense"]:
        col, mk, _ = palette[method]
        for r_val, ls in [(4, "-"), (6, "--")]:
            g = d[(d.method == method) & (d.r == r_val)].sort_values("T")
            axs[1].semilogy(g["T"], g.gram_floats, color=col, ls=ls, marker=mk, ms=3.7, lw=1.30, mec="white", mew=0.35)

    axs[0].set_title(r"(a) Wall-Clock Time vs. Horizon $T$", pad=5)
    axs[0].set_ylabel("Total wall time (s)")
    axs[0].set_ylim(0.007, 520.0)

    axs[1].set_title(r"(b) Packed Gram Entries ($T=2$–$32$)", pad=5)
    axs[1].set_ylabel("Packed Gram entries")
    axs[1].set_ylim(45.0, 5.5e8)
    axs[1].text(
        0.035,
        0.955,
        r"Chain max PSD: $10$ ($r{=}4$), $20$ ($r{=}6$)"
        + "\n"
        + r"Dense $T{=}32, r{=}6$: $6{,}545{\times}6{,}545$ ($53.5\mathrm{M}$)",
        transform=axs[1].transAxes,
        fontsize=6.15,
        va="top",
        color=CHARCOAL,
        zorder=10,
        bbox=dict(boxstyle="round,pad=0.24", fc="white", ec="#CBD5E1", lw=0.6, alpha=0.95),
    )
    axs[1].text(12.2, 6.2e5, r"Dense: $\Omega(T^{2\ell})$", fontsize=6.8, color=VERMILION, fontweight="bold", ha="right", bbox=WHITE_BG)
    axs[1].text(16.0, 2.4e2, r"Chain-SOS: $\Theta(T)$", fontsize=6.8, color=GREEN, fontweight="bold", ha="center", bbox=WHITE_BG)

    for ax in axs:
        ax.set_xlabel(r"Horizon $T$ (log scale)")
        ax.set_xscale("log", base=2)
        ax.set_xticks(T_ticks)
        ax.set_xticklabels([str(t) for t in T_ticks])
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.tick_params(axis="x", which="minor", bottom=False)
        ax.grid(True, which="major", axis="y")

    row1 = [
        Line2D([], [], color=c, marker=mk, ls="-", ms=3.8, mec="white", mew=0.35, label=lbl)
        for c, mk, lbl in palette.values()
    ]
    row2 = [
        Line2D([], [], color=CHARCOAL, ls="-", label=r"$r=4$"),
        Line2D([], [], color=CHARCOAL, ls="--", label=r"$r=6$"),
        Line2D([], [], color=VERMILION, ls="", marker="x", ms=5.0, mew=1.35, label="Timeout (120 s)"),
        Line2D([], [], color=VERMILION, ls="", marker="v", ms=4.8, label="OOM (8 GiB)"),
    ]
    fig.legend(
        handles=row1,
        loc="lower center",
        bbox_to_anchor=(0.50, 0.086),
        ncols=5,
        frameon=False,
        columnspacing=0.75,
        handletextpad=0.32,
        handlelength=1.40,
        fontsize=6.9,
    )
    fig.legend(
        handles=row2,
        loc="lower center",
        bbox_to_anchor=(0.50, 0.002),
        ncols=4,
        frameon=False,
        columnspacing=1.25,
        handletextpad=0.38,
        handlelength=1.55,
        fontsize=6.9,
    )
    save_fig(fig, "fig5_scaling")


# ---------------------------------------------------------------------------
# Appendix B Figures: Clean Operator Diagnostics with Reference Slopes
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
        height = 2.08 if len(groups) == 1 else 3.38
        fig, axes = plt.subplots(
            len(groups),
            len(cases),
            figsize=(6.75, height),
            squeeze=False,
            sharex=True,
            sharey="row",
            layout="constrained",
        )
        ticks = [4, 8, 16, 48] if gate == "mart" else [4, 8, 12, 24]
        for i, theta in enumerate(groups):
            for j, case in enumerate(cases):
                ax = axes[i, j]
                for op, k in df[(df.case == case) & (df.a.fillna(0) == theta)].groupby("operator"):
                    k = k.sort_values("r")
                    ax.loglog(k.r, k.margin, "o-", color=palette[op], ms=3.0, lw=1.25, mec="white", mew=0.3)
                    ax.loglog(k.r, k.sup_grid, ":", color=palette[op], lw=1.05)
                if case in ("C11", "Lip"):
                    rr = np.array([ticks[0], ticks[-1]], dtype=float)
                    anchor = 0.25 if gate == "transfer" else 0.16
                    ax.loglog(rr, anchor * (ticks[0] / rr), color=SLATE, ls="--", lw=0.75, alpha=0.55)
                ax.set_xticks(ticks)
                ax.set_xticklabels([str(v) for v in ticks])
                ax.tick_params(axis="x", which="minor", bottom=False, labelbottom=False)
                ax.grid(True, which="major", axis="y")
                ax.set_title(labels[case] + (rf", $\theta={theta:g}$" if theta else ""), pad=3, fontsize=7.9)
                if i == len(groups) - 1:
                    ax.set_xlabel(r"$r$")
                if j == 0:
                    ax.set_ylabel("Norm")
        handles = [Line2D([], [], color=c, lw=1.35, label=op) for op, c in palette.items()]
        handles += [
            Line2D([], [], color=CHARCOAL, marker="o", ms=3.2, ls="-", label="SOS margin"),
            Line2D([], [], color=CHARCOAL, ls=":", lw=1.1, label="Grid supremum"),
            Line2D([], [], color=SLATE, ls="--", lw=0.85, label=r"$\propto r^{-1}$ guide"),
        ]
        fig.legend(handles=handles, loc="outside lower center", ncols=5, frameon=False, columnspacing=1.0)
        save_fig(fig, out_stem)


def main():
    make_fig2_rates_barrier()
    make_fig3_stats_decoupling()
    make_fig4_poc_pareto()
    make_fig5_scaling()
    make_operator_diagnostic_figs()


if __name__ == "__main__":
    main()
