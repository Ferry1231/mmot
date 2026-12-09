"""Draw the figures from saved metrics without importing optimization software."""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from plot_stage0 import plot

root = Path(__file__).resolve().parents[1] / "results"
colors = ["#176795", "#b95226", "#24805e", "#765599"]
plt.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 9,
        "pdf.fonttype": 42,
        "lines.linewidth": 1.45,
        "lines.markersize": 4,
    }
)


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(root / f"figures/{name}.{ext}", dpi=240, bbox_inches="tight")
    plt.close(fig)


def rate_figure():
    d = pd.read_csv(root / "exp1/rates.csv")
    gaps = pd.read_csv(root / "stage0/moment_gaps.csv")
    family_colors = dict(zip(["A", "B+", "B-"], colors))
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.8), sharex=True, layout="constrained")
    for i, K in enumerate(sorted(d.K.unique())):
        for j, T in enumerate(sorted(d["T"].unique())):
            ax = axes[i, j]
            for (family, cone), g in d[(d.K == K) & (d["T"] == T)].groupby(
                ["family", "cone"]
            ):
                g = g.sort_values("r")
                ax.loglog(
                    g.r,
                    g.excess.where(g.excess > 0),
                    marker="o",
                    color=family_colors[family],
                    ls="-" if cone == "schmudgen" else "--",
                )
            r = np.array(sorted(d.r.unique()))
            ax.loglog(r, 0.15 / r, ":", color=".4")
            if T <= 3 and K == 0:
                g = gaps[gaps["T"] == T]
                ax.loglog(g.r, g.gap, "k+-")
            ax.set_title(f"T = {T}     K = {K:g}")
            ax.set_xticks(r, labels=r)
            ax.tick_params(axis="x", which="minor", bottom=False, labelbottom=False)
            ax.grid(axis="y", alpha=0.15)
            if i == 1:
                ax.set_xlabel("Polynomial degree")
            if j == 0:
                ax.set_ylabel("Certified excess")
    handles = [
        Line2D([], [], color=c, label="Family " + f) for f, c in family_colors.items()
    ]
    handles += [
        Line2D([], [], color=".25", ls=ls, label=name)
        for ls, name in [("-", "Schmüdgen"), ("--", "Putinar"), (":", "0.15/r")]
    ]
    handles.append(Line2D([], [], color="black", marker="+", label="Moment gap"))
    fig.legend(handles=handles, loc="outside lower center", ncols=7, frameon=False)
    save(fig, "fig1_rates")


def statistical_figure():
    data = pd.read_csv(root / "exp2/summary.csv")
    samples = dict(zip(sorted(data.n.unique()), colors))
    styles = {
        "cheb_l1_robust": ("-", "o", "Chebyshev ℓ₁"),
        "lipschitz_w1": ("--", "s", "Lipschitz W₁"),
        "sample_split": (":", "^", "Sample split"),
    }
    for T, d in data.groupby("T"):
        fig, axs = plt.subplots(1, 2, figsize=(8.8, 3.7), layout="constrained")
        for (mode, n), g in d.groupby(["mode", "n"]):
            if not g.finite.any():
                continue
            ls, m, _ = styles[mode]
            g = g.sort_values("r")
            for ax, col in zip(axs, ["mean", "l1"]):
                ax.plot(g.r, g[col], ls=ls, marker=m, color=samples[n])
            axs[0].fill_between(g.r, g.ci90_lo, g.ci90_hi, color=samples[n], alpha=0.08)
        handles = [
            Line2D([], [], color=c, label=f"n = {n:,}") for n, c in samples.items()
        ]
        handles += [
            Line2D([], [], color=".25", ls=ls, marker=m, label=name)
            for ls, m, name in styles.values()
        ]
        fig.legend(handles=handles, loc="outside lower center", ncols=4, frameon=False)
        axs[0].set_ylabel("Mean certified excess (90% CI)")
        axs[1].set_ylabel("Nonconstant coefficient ℓ₁ norm")
        for ax in axs:
            ax.set(xlabel="Polynomial degree", xticks=sorted(data.r.unique()))
            ax.grid(axis="y", alpha=0.15)
        fig.suptitle(f"Asian payoff, T = {T}", fontsize=11)
        save(fig, "fig2_stats_decoupling" + ("" if T == 3 else "_T4"))


def poc_figure():
    data = pd.read_csv(root / "exp3/poc_table.csv")
    fig, axes = plt.subplots(2, 2, figsize=(10, 5.7), layout="constrained")
    for i, t in enumerate([3, 4]):
        for j, n in enumerate([0, 5000]):
            ax = axes[i, j]
            rows = data[(data["T"] == t) & (data.n == n)].sort_values(["method", "r"])
            labels = [
                m.replace("Structured entropic", "Entropic")
                .replace("Chebyshev L1", "ℓ₁")
                .replace("Lipschitz W1", "W₁")
                + (f"  r={r}" if r else "")
                for m, r in zip(rows.method, rows.r)
            ]
            y = np.arange(len(rows))
            for field, mark, c, offset in [
                ("raw_value", "o", colors[0], -0.18),
                ("pgd_repaired", "x", colors[1], 0),
                ("cert_value", "D", colors[2], 0.18),
            ]:
                ax.scatter(
                    rows[field] - rows.reference, y + offset, s=24, marker=mark, color=c
                )
            ax.axvline(0, ls=":", lw=1, color=".4")
            ax.set_xscale("symlog", linthresh=0.01)
            # Apply equal padding in display coordinates on all four panels.
            prices = data[["raw_value", "pgd_repaired", "cert_value"]].sub(
                data.reference, axis=0
            )
            transform = ax.xaxis.get_transform()
            lo, hi = transform.transform([prices.min().min(), prices.max().max()])
            pad = 0.06 * (hi - lo)
            ax.set_xlim(transform.inverted().transform([lo - pad, hi + pad]))
            ax.set_yticks(y, labels=labels)
            ax.invert_yaxis()
            ax.grid(axis="x", alpha=0.16)
            ax.set_title(f"T = {t}, " + ("exact marginals" if not n else "n = 5,000"))
            if i == 1:
                ax.set_xlabel("Price minus reference")
    fig.legend(
        handles=[
            Line2D([], [], ls="", marker=m, color=c, label=l)
            for m, c, l in [
                ("o", colors[0], "Raw"),
                ("x", colors[1], "PGD repair (heuristic)"),
                ("D", colors[2], "Certified"),
            ]
        ],
        loc="outside lower center",
        ncols=3,
        frameon=False,
    )
    save(fig, "fig3_poc")


def scaling_figure():
    d = pd.read_csv(root / "exp4/scaling.csv")
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.7), layout="constrained")
    palette = dict(
        zip(
            [
                "Chain SOS (Schmudgen)",
                "Dense SOS",
                "Structured entropic",
                "Chain SOS (Putinar)",
            ],
            colors,
        )
    )
    for (method, r), g in d.groupby(["method", "r"]):
        g = g.sort_values("T")
        ok = g.status.isin(
            ["optimal", "optimal_inaccurate", "converged", "residual_above_tolerance"]
        )
        style = dict(marker="o", color=palette[method], ls="-" if r == 4 else "--")
        axs[0].semilogy(g["T"][ok], g.wall_seconds[ok], **style)
        fail = g.status.eq("timeout_120s")
        if fail.any():
            axs[0].scatter(
                g["T"][fail], g.wall_seconds[fail], marker="x", color=palette[method]
            )
        other = ~(ok | fail)
        if other.any():
            axs[0].scatter(
                g["T"][other], g.wall_seconds[other], marker="v", color=palette[method]
            )
        if method != "Structured entropic":
            axs[1].semilogy(g["T"], g.certificate_floats, **style)
    handles = [Line2D([], [], color=c, label=m) for m, c in palette.items()]
    handles += [
        Line2D([], [], color=".25", ls=ls, label=f"r = {r}")
        for ls, r in [("-", 4), ("--", 6)]
    ]
    handles.append(Line2D([], [], color=".25", ls="", marker="x", label="Timeout"))
    handles.append(
        Line2D([], [], color=".25", ls="", marker="v", label="Resource / solver exit")
    )
    fig.legend(handles=handles, loc="outside lower center", ncols=4, frameon=False)
    axs[0].set_ylabel("Wall time (seconds)")
    axs[1].set_ylabel("Nominal packed certificate (floats)")
    for ax in axs:
        ax.set(xlabel="Horizon", xticks=[2, 3, 4, 6, 8, 12, 16])
        ax.grid(axis="y", alpha=0.15)
    save(fig, "fig4_scaling")


def main():
    plot(root)
    rate_figure()
    statistical_figure()
    poc_figure()
    scaling_figure()


if __name__ == "__main__":
    main()
