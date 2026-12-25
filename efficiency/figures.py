from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle

root = Path(__file__).resolve().parent / "outputs"


plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
        "font.size": 10,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "text.color": "#152a3b",
        "axes.labelcolor": "#152a3b",
        "xtick.color": "#152a3b",
        "ytick.color": "#152a3b",
    }
)
colors = {
    "A": "#B994D4",
    "B": "#74ADD2",
    "C": "#EDBC5D",
    "D": "#E68179",
    "E": "#78B78F",
}
groups = ["Politics", "Economy", "Technology", "Society", "Environment"]


def export(fig, name, out):
    fig.savefig(out / (name + ".pdf"), facecolor="white")
    fig.savefig(out / (name + ".png"), dpi=185, facecolor="white")
    fig.savefig(
        out / (name + ".tif"),
        dpi=600,
        facecolor="white",
        pil_kwargs={"compression": "tiff_lzw"},
    )


def dat(v, case):
    return v[v.model == case + "_Jenks"].sort_values("rank").reset_index(drop=True)


def bars(ax, h, limits=10, fs=10):
    val = h.share.to_numpy() * 100
    x = np.arange(len(h))
    ax.set_axisbelow(True)
    ax.set_yticks(x, h.feature, fontsize=fs, fontweight="bold")
    ax.set_ylim(25.55, -0.55)
    limits = max(limits, float(val.max()) * 1.2)
    ax.set_xlim(0, limits)
    ax.set_xticks(np.arange(0, limits - 0.2, 2))
    ax.tick_params(axis="x", labelsize=fs - 1, pad=4, length=3)
    ax.tick_params(axis="y", length=0, pad=4)
    ax.grid(axis="x", lw=0.45, color="#D1DCE2")
    ax.barh(
        x,
        val,
        color=[colors[f[0]] for f in h.feature],
        height=0.66,
        linewidth=0.38,
        edgecolor="#364C59",
    )
    for i, u in enumerate(val):
        ax.text(u + 0.13, i, f"{u:.2f}", fontsize=fs - 1.1, va="center", ha="left")
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color("#456073")
        ax.spines[s].set_linewidth(0.65)
    ax.axhline(4.5, color="#687D89", ls=(0, (4, 3)), lw=0.85)
    ax.set_xlabel(
        "Normalized mean absolute SHAP value (%)", labelpad=5, fontsize=fs + 0.1
    )


def legend(fig, y):
    handles = [
        Patch(facecolor=colors[k], label=g, edgecolor="#455B69", linewidth=0.38)
        for k, g in zip(colors, groups)
    ]
    fig.legend(
        handles=handles,
        ncol=5,
        loc="center",
        bbox_to_anchor=(0.5, y),
        frameon=False,
        fontsize=9.5,
        handlelength=1.2,
        handletextpad=0.42,
        columnspacing=1.3,
    )


cols = ["base", "end2021", "no4cities", "train20", "ddf", "start2011", "train60"]
headers = [
    "SBM\nbase",
    "Omit\n2022",
    "Omit 4\ncities",
    "Train\n20%",
    "DDF",
    "2011–\n2022",
    "Train\n60%",
]


def plot(directory=root):
    out = directory / "figures"
    v = pd.read_csv(directory / "results/importance.csv")
    out.mkdir(exist_ok=True)
    fig = plt.figure(figsize=(8.0, 7.75))
    ax = fig.add_axes([0.067, 0.118, 0.406, 0.759])
    h = dat(v, "ddf")
    bars(ax, h, 9.92, 10.2)
    ay = fig.add_axes([0.56, 0.118, 0.423, 0.759])
    ax.text(
        -0.11,
        1.119,
        "(a)  Importance under DDF",
        fontsize=12.3,
        weight="bold",
        transform=ax.transAxes,
    )
    ay.text(
        -0.087,
        1.119,
        "(b)  Ranks across specifications",
        fontsize=12.3,
        weight="bold",
        transform=ay.transAxes,
    )
    ax.text(
        0,
        1.034,
        "Five Jenks classes, equally weighted",
        fontsize=10.2,
        transform=ax.transAxes,
    )
    ay.axis("off")
    ay.set_xlim(-0.5, len(cols) - 0.5)
    ay.set_ylim(25.55, -0.55)
    colpalette = ["#124D6A", "#1B6383", "#267999", "#3B8CA8", "#5498AE"]
    for i, case in enumerate(cols):
        y = dat(v, case).set_index("feature").loc[h.feature, "rank"].to_numpy()
        ay.text(
            i,
            -1.51,
            headers[i],
            ha="center",
            va="center",
            size=9.05,
            linespacing=0.93,
            weight="bold" if i in [0, 4] else "normal",
        )
        for j, k in enumerate(y):
            color = (
                colpalette[k - 1]
                if k <= 5
                else ("#D3E7EC" if k <= 10 else ("#E7EFF2" if k <= 18 else "#F3F6F7"))
            )
            ay.add_patch(
                Rectangle((i - 0.489, j - 0.475), 0.978, 0.95, fc=color, ec="none")
            )
            ay.text(
                i,
                j,
                str(k),
                ha="center",
                va="center",
                size=9.75,
                color="white" if k <= 5 else "#243D49",
                weight="bold" if k <= 5 else "normal",
            )
    for j, f in enumerate(h.feature):
        ay.text(-0.615, j, f, ha="right", va="center", fontsize=9.75, weight="bold")
    ay.text(
        0.5,
        -0.068,
        "Darker cells indicate higher ranks.",
        ha="center",
        transform=ay.transAxes,
        fontsize=10,
    )
    legend(fig, 0.027)
    export(fig, "Fig_R6_SHAP_and_ranks", out)
    plt.close(fig)
    for col, s in [
        ("end2021", "a"),
        ("no4cities", "b"),
        ("train20", "c"),
        ("ddf", "d"),
        ("start2011", "e"),
        ("train60", "additional"),
    ]:
        fig = plt.figure(figsize=(5.3, 6.7))
        ax = fig.add_axes([0.09, 0.108, 0.89, 0.876])
        bars(ax, dat(v, col), 9.84, 10.5)
        export(fig, "Reestimated_" + s + "_" + col, out)
        plt.close(fig)


if __name__ == "__main__":
    plot()
