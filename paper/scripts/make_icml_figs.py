"""Generate publication-grade ICML 2027 vector PDF figures strictly from results/ CSVs.

Read-only with respect to results/. Writes outputs exclusively to paper/figures/.
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import ScalarFormatter, NullFormatter

REPO = Path(__file__).resolve().parents[2]
RESULTS = REPO / "results"
OUT = REPO / "paper/figures"
OUT.mkdir(parents=True, exist_ok=True)

# Okabe-Ito colorblind-safe academic palette
BLUE = "#0072B2"
VERMILION = "#D55E00"
GREEN = "#009E73"
PURPLE = "#6A3D9A"
AMBER = "#E69F00"
CHARCOAL = "#2B2B2B"

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8.5,
        "axes.titlesize": 9.0,
        "axes.labelsize": 9.0,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "legend.fontsize": 7.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.7,
        "grid.linewidth": 0.5,
        "grid.alpha": 0.25,
        "lines.linewidth": 1.35,
        "lines.markersize": 3.8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def save_fig(fig, stem):
    pdf_path = OUT / f"{stem}.pdf"
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"Saved {pdf_path}")


def make_fig1_rates():
    d = pd.read_csv(RESULTS / "exp1/rates.csv")
    gaps = pd.read_csv(RESULTS / "stage0/moment_gaps.csv")
    fam_style = {
        "A": (BLUE, "o", "Family A"),
        "B+": (VERMILION, "^", r"Family B$^+$"),
        "B-": (GREEN, "s", r"Family B$^-$"),
    }
    fig, axes = plt.subplots(
        2, 3, figsize=(6.75, 3.05), sharex=True, sharey="row", layout="constrained"
    )
    r_vals = np.array(sorted(d.r.unique()))
    for i, K in enumerate(sorted(d.K.unique())):
        for j, T in enumerate(sorted(d["T"].unique())):
            ax = axes[i, j]
            sub = d[(d.K == K) & (d["T"] == T)]
            for fam in ["A", "B+", "B-"]:
                color, marker, _ = fam_style[fam]
                for cone, ls in [("schmudgen", "-"), ("putinar", "--")]:
                    g = sub[(sub.family == fam) & (sub.cone == cone)].sort_values("r")
                    y = g.excess.where(g.excess > 0)
                    ax.loglog(
                        g.r,
                        y,
                        color=color,
                        ls=ls,
                        marker=marker if cone == "schmudgen" else None,
                        markersize=3.6,
                        alpha=0.95 if cone == "schmudgen" else 0.72,
                        lw=1.3 if cone == "schmudgen" else 1.0,
                    )
            ax.loglog(r_vals, 0.15 / r_vals, ":", color=".4", lw=1.0)
            if T <= 3 and K == 0:
                gg = gaps[gaps["T"] == T].sort_values("r")
                ax.loglog(
                    gg.r, gg.gap, color="black", ls="-", marker="+", ms=5.0, lw=1.0
                )
            ax.set_title(rf"$T={T},\; K={K:g}$", pad=4)
            ax.set_xticks(r_vals)
            ax.set_xticklabels([str(v) for v in r_vals])
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.tick_params(axis="x", which="minor", bottom=False)
            ax.grid(True, which="major", axis="y")
            if i == 1:
                ax.set_xlabel(r"Polynomial degree $r$")
    fig.supylabel(r"Certified excess $V^{\mathrm{cert}} - V^*$", fontsize=9.0)
    handles = [
        Line2D([], [], color=c, marker=m, ls="-", label=lbl)
        for c, m, lbl in fam_style.values()
    ]
    handles += [
        Line2D([], [], color=CHARCOAL, ls="-", label=r"Schm\"udgen" if False else "Schmüdgen"),
        Line2D([], [], color=CHARCOAL, ls="--", label="Putinar"),
        Line2D([], [], color=".4", ls=":", label=r"$0.15/r$ ref."),
        Line2D([], [], color="black", ls="-", marker="+", ms=5.0, label="Moment gap"),
    ]
    fig.legend(
        handles=handles,
        loc="outside lower center",
        ncols=7,
        frameon=False,
        columnspacing=0.9,
        handletextpad=0.4,
        handlelength=1.7,
    )
    save_fig(fig, "fig1_rates")


def make_fig2_stats():
    data = pd.read_csv(RESULTS / "exp2/summary.csv")
    n_colors = {200: BLUE, 1000: VERMILION, 5000: GREEN, 20000: PURPLE}
    mode_styles = {
        "sample_split": (":", "^", r"\texttt{sample\_split}" if False else "Sample split"),
        "cheb_l1_robust": ("-", "o", r"Chebyshev $\ell_1$"),
        "lipschitz_w1": ("--", "s", r"Lipschitz $W_1$"),
    }
    r_ticks = sorted(data.r.unique())
    for T, d in data.groupby("T"):
        fig, axs = plt.subplots(1, 2, figsize=(6.75, 2.30), layout="constrained")
        for n in sorted(n_colors):
            for mode in ["sample_split", "cheb_l1_robust", "lipschitz_w1"]:
                g = d[(d["mode"] == mode) & (d["n"] == n)].sort_values("r")
                if g.empty or not g.finite.any():
                    continue
                ls, mk, _ = mode_styles[mode]
                col = n_colors[n]
                axs[0].plot(g.r, g["mean"], ls=ls, marker=mk, color=col, ms=3.4)
                axs[0].fill_between(g.r, g.ci90_lo, g.ci90_hi, color=col, alpha=0.10, lw=0)
                axs[1].plot(g.r, g["l1"], ls=ls, marker=mk, color=col, ms=3.4)

        axs[0].set_yscale("log")
        axs[0].set_ylabel("Mean excess (90% CI)")
        axs[0].set_ylim(0.018, 0.45)
        axs[0].set_yticks([0.02, 0.05, 0.1, 0.2, 0.4])
        axs[0].get_yaxis().set_major_formatter(ScalarFormatter())
        axs[0].yaxis.set_minor_formatter(NullFormatter())

        axs[1].set_ylabel(r"Static norm $\sum_t \|\alpha_{t,1:r}\|_1$")
        axs[1].set_ylim(0.45, 0.90)
        axs[1].annotate(
            "Unpenalized exact max:\n61,778 (off-scale)",
            xy=(10.0, 0.86),
            xytext=(7.3, 0.83),
            fontsize=7.3,
            color=".35",
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=".75", lw=0.6),
        )

        for ax in axs:
            ax.set_xlabel(r"Polynomial degree $r$")
            ax.set_xticks(r_ticks)
            ax.grid(True, which="major", axis="y")

        handles = [
            Line2D([], [], color=c, ls="-", lw=1.6, label=rf"$n={n:,}$")
            for n, c in n_colors.items()
        ]
        handles += [
            Line2D([], [], color=CHARCOAL, ls=ls, marker=mk, ms=3.6, label=lbl)
            for ls, mk, lbl in mode_styles.values()
        ]
        fig.legend(
            handles=handles,
            loc="outside lower center",
            ncols=7,
            frameon=False,
            columnspacing=0.85,
            handletextpad=0.4,
            handlelength=1.8,
        )
        save_fig(fig, "fig2_stats_decoupling" + ("" if T == 3 else "_T4"))


def make_fig3_poc():
    data = pd.read_csv(RESULTS / "exp3/poc_table.csv")
    order_exact = [
        ("SOS exact", 8),
        ("SOS exact", 6),
        ("Neural MOT", 0),
        ("Grid LP", 0),
        ("Structured entropic", 0),
    ]
    order_finite = [
        ("SOS Chebyshev L1", 8),
        ("SOS Chebyshev L1", 6),
        ("SOS Lipschitz W1", 8),
        ("SOS Lipschitz W1", 6),
        ("Neural MOT", 0),
        ("Grid LP", 0),
        ("Structured entropic", 0),
    ]

    def fmt_label(method, r):
        m = (
            method.replace("Structured entropic", "Entropic")
            .replace("SOS Chebyshev L1", r"SOS $\ell_1$")
            .replace("SOS Lipschitz W1", r"SOS $W_1$")
            .replace("SOS exact", "SOS exact")
        )
        return rf"{m} ($r={r}$)" if r else m

    fig, axes = plt.subplots(2, 2, figsize=(6.75, 2.65), layout="constrained")
    prices = data[["raw_value", "pgd_repaired", "cert_value"]].sub(data.reference, axis=0)
    xmin, xmax = prices.min().min(), prices.max().max()

    for i, T in enumerate([3, 4]):
        for j, n in enumerate([0, 5000]):
            ax = axes[i, j]
            ord_list = order_exact if n == 0 else order_finite
            sub = data[(data["T"] == T) & (data.n == n)]
            rows = []
            for m_name, r_val in ord_list:
                hit = sub[(sub.method == m_name) & (sub.r == r_val)]
                if not hit.empty:
                    rows.append(hit.iloc[0])
            rows = pd.DataFrame(rows)
            y = np.arange(len(rows))

            ax.axvspan(-1.0, 0.0, color="#F4E4E1", alpha=0.45, zorder=0)
            ax.axvline(0.0, ls=":", lw=0.9, color=".35", zorder=1)

            for idx_row, (_, rrow) in enumerate(rows.iterrows()):
                x_raw = rrow.raw_value - rrow.reference
                x_pgd = rrow.pgd_repaired - rrow.reference
                x_cert = rrow.cert_value - rrow.reference if pd.notna(rrow.cert_value) else np.nan
                # Subtle horizontal connector showing gap from raw to certified/PGD
                x_end = x_cert if np.isfinite(x_cert) else x_pgd
                ax.plot(
                    [x_raw, x_end],
                    [idx_row, idx_row],
                    color=".78",
                    lw=0.9,
                    zorder=2,
                )

            ax.scatter(
                rows.raw_value - rows.reference,
                y,
                s=22,
                marker="o",
                color=BLUE,
                zorder=4,
            )
            ax.scatter(
                rows.pgd_repaired - rows.reference,
                y,
                s=24,
                marker="x",
                color=VERMILION,
                lw=1.1,
                zorder=4,
            )
            mask_c = rows.cert_value.notna()
            ax.scatter(
                rows.loc[mask_c, "cert_value"] - rows.loc[mask_c, "reference"],
                y[mask_c],
                s=24,
                marker="D",
                color=GREEN,
                edgecolor="white",
                linewidths=0.35,
                zorder=5,
            )

            ax.set_xscale("symlog", linthresh=0.01)
            tf = ax.xaxis.get_transform()
            lo, hi = tf.transform([xmin, xmax])
            pad = 0.06 * (hi - lo)
            ax.set_xlim(tf.inverted().transform([lo - pad, hi + pad]))
            ax.set_yticks(y)
            ax.set_yticklabels([fmt_label(m, r) for m, r in zip(rows.method, rows.r)])
            ax.invert_yaxis()
            ax.grid(True, axis="x")
            title_rhs = "Exact marginals" if n == 0 else r"$n=5{,}000$"
            ax.set_title(rf"$T={T}$, {title_rhs}", pad=4)
            if i == 1:
                ax.set_xlabel(r"Price minus reference $V - V^*$ (symlog)")

    handles = [
        Line2D([], [], ls="", marker="o", ms=4.5, color=BLUE, label="Raw price"),
        Line2D(
            [], [], ls="", marker="x", ms=5.0, color=VERMILION, mew=1.2, label="PGD lower bound (uncertified)"
        ),
        Line2D([], [], ls="", marker="D", ms=4.5, color=GREEN, label=r"Certified upper bound ($\mathrm{PoC}$)"),
    ]
    fig.legend(
        handles=handles,
        loc="outside lower center",
        ncols=3,
        frameon=False,
        columnspacing=1.2,
        handletextpad=0.35,
    )
    save_fig(fig, "fig3_poc")


def make_fig4_scaling():
    d = pd.read_csv(RESULTS / "exp4/scaling.csv")
    fig, axs = plt.subplots(1, 2, figsize=(6.75, 2.20), layout="constrained")
    palette = {
        "Chain SOS (Schmudgen)": (BLUE, "o", "Chain SOS (Schmüdgen)"),
        "Chain SOS (Putinar)": (GREEN, "s", "Chain SOS (Putinar)"),
        "Dense SOS": (VERMILION, "^", "Dense SOS"),
        "Structured entropic": (PURPLE, "D", "Entropic (uncert.)"),
    }
    T_ticks = [2, 3, 4, 6, 8, 12, 16]

    axs[0].axhline(120.0, color=".45", ls=":", lw=0.9, zorder=1)
    axs[0].text(2.15, 142.0, "120 s deadline", fontsize=7.2, color=".4")

    for method, (color, marker, _) in palette.items():
        for r, ls in [(4, "-"), (6, "--")]:
            g = d[(d.method == method) & (d.r == r)].sort_values("T")
            if method == "Structured entropic" and r == 6:
                continue  # identical grid baseline across r
            ok = g.status.isin(
                ["optimal", "optimal_inaccurate", "converged", "residual_above_tolerance"]
            )
            axs[0].semilogy(
                g["T"][ok],
                g.wall_seconds[ok],
                color=color,
                ls=ls,
                marker=marker,
                ms=3.6,
            )
            fail_to = g.status.eq("timeout_120s")
            if fail_to.any():
                axs[0].scatter(
                    g["T"][fail_to],
                    g.wall_seconds[fail_to],
                    marker="x",
                    s=34,
                    color=color,
                    lw=1.3,
                    zorder=5,
                )
            fail_oom = g.status.eq("memory_limit")
            if fail_oom.any():
                axs[0].scatter(
                    g["T"][fail_oom],
                    g.wall_seconds[fail_oom],
                    marker="v",
                    s=32,
                    color=color,
                    zorder=5,
                )
            if method != "Structured entropic":
                axs[1].semilogy(
                    g["T"],
                    g.gram_floats,
                    color=color,
                    ls=ls,
                    marker=marker,
                    ms=3.6,
                )

    axs[0].set_ylabel("Wall time (seconds)")
    axs[0].set_ylim(0.035, 320.0)
    axs[1].set_ylabel("Packed Gram entries")
    axs[1].set_ylim(45.0, 2.8e6)
    axs[1].annotate(
        r"Chain max PSD: $10$ ($r=4$), $20$ ($r=6$)" + "\n" + r"Dense $T=16, r=6$: $969\times 969$",
        xy=(16, 5541),
        xytext=(2.15, 2.0e5),
        fontsize=7.2,
        color=".25",
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=".75", lw=0.6),
    )

    for ax in axs:
        ax.set_xlabel(r"Horizon $T$")
        ax.set_xticks(T_ticks)
        ax.grid(True, which="major", axis="y")

    handles = [
        Line2D([], [], color=c, marker=mk, ls="-", ms=3.8, label=lbl)
        for c, mk, lbl in palette.values()
    ]
    handles += [
        Line2D([], [], color=CHARCOAL, ls="-", label=r"$r=4$"),
        Line2D([], [], color=CHARCOAL, ls="--", label=r"$r=6$"),
        Line2D([], [], color=VERMILION, ls="", marker="x", ms=5.0, mew=1.2, label="Timeout (120 s)"),
        Line2D([], [], color=VERMILION, ls="", marker="v", ms=4.8, label="OOM (8 GiB)"),
    ]
    fig.legend(
        handles=handles,
        loc="outside lower center",
        ncols=4,
        frameon=False,
        columnspacing=1.0,
        handletextpad=0.4,
        handlelength=1.8,
    )
    save_fig(fig, "fig4_scaling")


def make_stage0_figs():
    data = pd.read_csv(RESULTS / "stage0/commutators.csv")
    labels = {
        "smooth": r"$C^\infty$",
        "C11": r"$C^{1,1}$",
        "Lip": "Lipschitz",
        "leak": r"$T_{r+1}$",
        "series": "Fourier tail",
    }
    palette = {"Bernstein": BLUE, "Jackson": VERMILION}
    for gate in ["mart", "transfer"]:
        df = data[data.gate == gate]
        cases = list(df.case.unique())
        groups = list(df.a.fillna(0).unique())
        height = 2.05 if len(groups) == 1 else 3.45
        fig, axes = plt.subplots(
            len(groups),
            len(cases),
            figsize=(6.75, height),
            squeeze=False,
            sharex=True,
            layout="constrained",
        )
        ticks = [4, 8, 16, 32, 48] if gate == "mart" else [4, 8, 12, 16, 24]
        for i, a in enumerate(groups):
            for j, case in enumerate(cases):
                ax = axes[i, j]
                for op, k in df[(df.case == case) & (df.a.fillna(0) == a)].groupby("operator"):
                    k = k.sort_values("r")
                    ax.loglog(k.r, k.margin, "o-", color=palette[op], ms=3.0, lw=1.2)
                    ax.loglog(k.r, k.sup_grid, ":", color=palette[op], lw=1.0)
                ax.set_xticks(ticks)
                ax.set_xticklabels([str(v) for v in ticks])
                ax.tick_params(axis="x", which="minor", bottom=False, labelbottom=False)
                ax.grid(True, which="major", axis="y")
                ax.set_title(labels[case] + (rf", $a={a:g}$" if a else ""), pad=3, fontsize=8.0)
                if i == len(groups) - 1:
                    ax.set_xlabel(r"$r$")
                if j == 0:
                    ax.set_ylabel("Norm")
        handles = [Line2D([], [], color=c, label=op) for op, c in palette.items()]
        handles += [
            Line2D([], [], color=CHARCOAL, marker="o", ms=3.2, ls="-", label="SOS margin"),
            Line2D([], [], color=CHARCOAL, ls=":", label="Grid supremum"),
        ]
        fig.legend(handles=handles, loc="outside lower center", ncols=4, frameon=False)
        save_fig(fig, f"stage0_{gate}")


def main():
    make_fig1_rates()
    make_fig2_stats()
    make_fig3_poc()
    make_fig4_scaling()
    make_stage0_figs()


if __name__ == "__main__":
    main()
