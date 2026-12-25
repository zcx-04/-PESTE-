from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "outputs"
DEST = OUT / "figures"
COLORS = ["#31568a", "#288882", "#da8a37", "#a75668", "#735a9c"]
INK = "#152d43"
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
        "font.size": 10,
        "pdf.fonttype": 42,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.edgecolor": "#738493",
        "axes.labelcolor": INK,
        "text.color": INK,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlepad": 10,
    }
)


def save(fig, stem):
    DEST.mkdir(exist_ok=True, parents=True)
    fig.savefig(
        DEST / (stem + ".pdf"),
        bbox_inches="tight",
        pad_inches=0.13,
        metadata={"CreationDate": None, "ModDate": None},
    )
    fig.savefig(DEST / (stem + ".png"), dpi=220, bbox_inches="tight", pad_inches=0.13)
    plt.close(fig)


def classes():
    d = pd.read_csv(OUT / "labels.csv")
    q = pd.read_csv(OUT / "ale/classes.csv")
    annual = pd.read_csv(OUT / "annual.csv")
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.55), layout="constrained")
    ax[0].set_title("a   Distribution of SEPCR scores")

    edges = np.linspace(0, 1, 71)
    parts = [d.y[d.Jenks5 == c] for c in range(1, 6)]
    ax[0].hist(parts, edges, stacked=True, color=COLORS)
    ax[0].set(xlabel="SEPCR", ylabel="City-years", xlim=(0, 1))
    for pos in q.upper[:-1]:
        ax[0].axvline(pos, ls=":", color=INK, lw=0.7)
    ax[1].set_title("b   Class composition by year")
    bottom = np.zeros(len(annual))
    for i, c in enumerate(COLORS, 1):
        height = annual[str(i)].to_numpy() / 274
        ax[1].bar(
            annual.year, height, bottom=bottom, width=0.82, color=c, label=f"Class {i}"
        )
        bottom += height
    np.testing.assert_allclose(bottom, 1)
    ax[1].set(xticks=range(2008, 2023, 2), xlabel="Year", ylim=(0, 1))
    ax[1].yaxis.set_major_formatter(PercentFormatter(1))
    ax[1].legend(
        ncol=5,
        loc="upper center",
        bbox_to_anchor=(0.50, -0.18),
        frameon=False,
        fontsize=9,
        handlelength=1,
        columnspacing=1.1,
    )
    save(fig, "Jenks_classes_and_years")


def comparison():
    d = pd.read_csv(OUT / "random_jenks_comparison.csv").sort_values("jenks_oof_rank")
    dims = pd.read_csv(OUT / "dimensions.csv")
    fig = plt.figure(figsize=(9.3, 7.3), layout="constrained")
    gs = fig.add_gridspec(2, 2, width_ratios=[1.11, 1], wspace=0.1, hspace=0.08)
    a = fig.add_subplot(gs[:, 0])
    b = fig.add_subplot(gs[0, 1])
    c = fig.add_subplot(gs[1, 1])
    a.set_title("a   Feature shares")
    pos = np.arange(len(d))
    a.hlines(
        pos, d.random_jenks_pct, d.jenks_oof_pct, color="#92a6b0", lw=1.4, zorder=1
    )
    a.scatter(
        d.random_jenks_pct,
        pos,
        marker="o",
        facecolor="white",
        edgecolor="#a65c29",
        s=27,
        label="Random holdout",
        zorder=2,
    )
    a.scatter(d.jenks_oof_pct, pos, s=22, color=COLORS[0], label="City folds", zorder=3)
    a.set(
        yticks=pos,
        yticklabels=d.feature,
        xlim=(
            0,
            max(9, np.ceil(max(d.random_jenks_pct.max(), d.jenks_oof_pct.max()) + 0.3)),
        ),
        ylim=(len(d) - 0.5, -0.5),
        xlabel="Relative importance (%)",
    )
    a.legend(frameon=False, loc="lower right", fontsize=9)
    for ax, col, tag, xlab in [
        (b, "total_pct", "b   Dimension totals", "Share of total importance (%)"),
        (c, "per_predictor_pct", "c   Mean per predictor", "Share per predictor (%)"),
    ]:
        ax.set_title(tag)
        ax.barh(np.arange(5), dims[col], color=COLORS, height=0.5)
        ax.set(
            yticks=np.arange(5),
            yticklabels=[
                "Political (5)",
                "Economic (5)",
                "Technological (5)",
                "Social (6)",
                "Environmental (5)",
            ],
            xlabel=xlab,
            xlim=(0, dims[col].max() * 1.23),
        )
        ax.invert_yaxis()
        for j, val in enumerate(dims[col]):
            ax.text(
                val + dims[col].max() * 0.02, j, f"{val:.2f}", va="center", fontsize=9
            )
    for ax in [a, b, c]:
        ax.grid(axis="x", c="#d6e0e8", lw=0.5)
        ax.set_axisbelow(True)
    save(fig, "Fig8_comparison")


def profiles():
    x = pd.read_csv(OUT / "ale/profiles.csv").query("bins==10")
    r = (
        pd.read_csv(OUT / "ale/sensitivity.csv")
        .query("bins==10")
        .set_index(["feature", "level"])
    )
    fig, axes = plt.subplots(4, 5, figsize=(11.8, 7.6), sharex=True)
    fig.subplots_adjust(
        left=0.085, right=0.99, top=0.89, bottom=0.12, wspace=0.31, hspace=0.36
    )
    for i, f in enumerate(["A1", "B4", "E3", "E5"]):
        for j in range(1, 6):
            ax = axes[i, j - 1]
            sub = x.query("feature==@f and level==@j")
            ax.axhline(0, color="#b7c3ca", lw=0.7)
            ax.plot(sub.group, sub.TreeSHAP, "o-", color=COLORS[0], lw=1.1, ms=3)
            ax.plot(
                sub.group,
                sub.ALE_mean_endpoints,
                "s--",
                color="#bb6031",
                lw=1.1,
                ms=2.8,
            )
            ax.set(xticks=[1, 4, 7, 10])
            ax.margins(y=0.16)
            ax.tick_params(labelsize=8)
            ax.set_title(
                f"ρ = {r.loc[(f, j), 'rho']:.3f}",
                fontsize=9,
                pad=4,
                fontweight="normal",
            )
            if i == 0:
                ax.text(
                    0.5,
                    1.30,
                    f"Class {j}",
                    transform=ax.transAxes,
                    ha="center",
                    fontweight="bold",
                    fontsize=12,
                )
            if j == 1:
                ax.set_ylabel(f, fontsize=12, fontweight="bold")
    fig.legend(
        handles=[
            Line2D([0], [0], marker="o", color=COLORS[0], label="TreeSHAP"),
            Line2D([0], [0], marker="s", ls="--", color="#bb6031", label="ALE"),
        ],
        loc="lower center",
        frameon=False,
        ncol=2,
    )
    fig.text(0.53, 0.05, "Predictor decile", ha="center")
    fig.text(
        0.012,
        0.5,
        "Contribution to the raw class score",
        ha="center",
        rotation=90,
        va="center",
    )
    save(fig, "Class_specific_SHAP_ALE")


if __name__ == "__main__":
    classes()
    comparison()
    profiles()
