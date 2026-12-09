import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


def plot(root):
    data = pd.read_csv(root / "stage0/commutators.csv")
    labels = {
        "smooth": r"$C^\infty$",
        "C11": r"$C^{1,1}$",
        "Lip": "Lipschitz",
        "leak": r"$T_{r+1}$",
        "series": "Fourier tail",
    }
    palette = {"Bernstein": "#176795", "Jackson": "#b95226"}
    for gate in ["mart", "transfer"]:
        df = data[data.gate == gate]
        cases = list(df.case.unique())
        groups = list(df.a.fillna(0).unique())
        fig, axes = plt.subplots(
            len(groups),
            len(cases),
            figsize=(3 * len(cases), 2.7 * len(groups)),
            squeeze=False,
            layout="constrained",
        )
        for i, a in enumerate(groups):
            for j, case in enumerate(cases):
                ax = axes[i, j]
                for op, k in df[(df.case == case) & (df.a.fillna(0) == a)].groupby(
                    "operator"
                ):
                    (line,) = ax.loglog(
                        k.r, k.margin, "o-", color=palette[op], markersize=4
                    )
                    ax.loglog(k.r, k.sup_grid, ":", color=line.get_color())
                ticks = [4, 8, 16, 32, 48] if gate == "mart" else [4, 8, 12, 16, 24]
                ax.set_xticks(ticks, labels=ticks)
                ax.tick_params(axis="x", which="minor", labelbottom=False)
                ax.set(
                    title=labels[case] + (f", a = {a}" if a else ""), xlabel="Degree r"
                )
                if j == 0:
                    ax.set_ylabel("Commutator norm")
        handles = [Line2D([], [], color=c, label=op) for op, c in palette.items()]
        handles += [
            Line2D([], [], color=".2", marker="o", label="SOS margin"),
            Line2D([], [], color=".2", ls=":", label="Grid supremum"),
        ]
        fig.legend(handles=handles, loc="outside lower center", ncols=4, frameon=False)
        for ext in ["png", "pdf"]:
            fig.savefig(root / f"figures/stage0_{gate}.{ext}", dpi=180)
        plt.close(fig)
    df = pd.read_csv(root / "stage0/moment_gaps.csv")
    fig, ax = plt.subplots(layout="constrained")
    for T, k in df.groupby("T"):
        ax.loglog(k.r, k.gap, "o-", label=f"T={T}")
    ax.loglog(k.r, 0.4 / k.r, "k--", label="0.4/r")
    ax.set(xlabel="Moment order r", ylabel="Asian MMOT value gap")
    ax.set_xticks([2, 4, 6, 8, 10, 12], labels=[2, 4, 6, 8, 10, 12])
    ax.tick_params(axis="x", which="minor", labelbottom=False)
    ax.legend()
    for ext in ["png", "pdf"]:
        fig.savefig(root / f"figures/stage0_moments.{ext}", dpi=180)
    plt.close(fig)
