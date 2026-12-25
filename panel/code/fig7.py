from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from sklearn.metrics import roc_auc_score, roc_curve

root = Path(__file__).resolve().parents[1] / "outputs"
dest = root / "figures"
dest.mkdir(exist_ok=True)
mpl.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 0.65,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.07,
    }
)
ms = ["XGB", "RF", "LGBM", "SVM", "L1", "DT"]
labs = [
    "XGBoost",
    "Random forest",
    "LightGBM",
    "RBF SVM",
    "L1 logistic (OvR)",
    "Decision tree",
]


def save(f, title):
    for ext in [".pdf", ".png"]:
        f.savefig(
            dest / (title + ext), dpi=450 if ext == ".png" else 300, facecolor="white"
        )
    plt.close(f)


p = pd.read_csv(root / "results/fixed_predictions.csv", float_precision="round_trip")
z = pd.read_csv(root / "results/fixed_summary.csv")
colors = ["#254F87", "#008D95", "#8663A4", "#D0922E", "#BE423F"]
fig, axs = plt.subplots(
    2,
    3,
    figsize=(9.8, 6.55),
    sharey=True,
    sharex=True,
    gridspec_kw={"wspace": 0.17, "hspace": 0.32},
)
for j, (ax, m, l) in enumerate(zip(axs.flat, ms, labs)):
    a = p[(p.design == "city") & (p.model == m)]
    scores = []
    ax.set_axisbelow(True)
    ax.grid(which="major", lw=0.3, c="#E2E6EA")
    ax.plot([0, 1], [0, 1], color="#7B8189", ls=(0, (4, 4)), lw=0.7)
    for c in range(1, 6):
        y = a.true == c
        q = a[f"score_{c}"]
        xx, yy, th = roc_curve(y, q)
        scores.append(roc_auc_score(y, q))
        ax.plot(xx, yy, color=colors[c - 1], lw=1.05, alpha=0.97)
    ave = np.mean(scores)
    assert abs(ave - z.query('design=="city" and model==@m').macro_auc.item()) < 1e-8
    ax.set_title(f"({chr(97 + j)})  {l}", loc="left", weight="bold", pad=6)
    ax.text(
        0.954,
        0.072,
        f"Macro AUC = {ave:.4f}",
        ha="right",
        va="bottom",
        color="#212832",
        bbox=dict(
            edgecolor="none", boxstyle="square,pad=0.17", facecolor="white", alpha=0.85
        ),
        transform=ax.transAxes,
        fontsize=9.7,
    )
    ax.set(
        xticks=np.linspace(0, 1, 6),
        yticks=np.linspace(0, 1, 6),
        xlim=(0, 1.012),
        ylim=(0, 1.012),
        aspect="equal",
    )
    ax.tick_params(direction="out", pad=3, length=2.8, labelsize=9.1)
    if j % 3 == 0:
        ax.set_ylabel("True positive rate", labelpad=4)
    if j >= 3:
        ax.set_xlabel("False positive rate", labelpad=4)
fig.legend(
    handles=[
        Line2D([], [], color=col, label=f"Jenks {i + 1}", lw=2.1)
        for i, col in enumerate(colors)
    ]
    + [Line2D([], [], color="#7B8189", ls=(0, (4, 4)), label="Chance", lw=0.9)],
    loc="lower center",
    ncol=6,
    frameon=False,
    bbox_to_anchor=(0.51, -0.035),
    handlelength=1.8,
    columnspacing=2,
    fontsize=10,
)
save(fig, "Fig7_grouped_ROC")
fig, ax = plt.subplots(figsize=(8.2, 3.7))
ax.set_axisbelow(True)
ax.grid(axis="x", lw=0.4, c="#CCD3DD")
for j, (d, legend, color, mk) in enumerate(
    [
        ("random", "Random rows", "#9C9C9C", "o"),
        ("city", "Held-out cities", "#215A8E", "s"),
        ("time", "Later years", "#BB552F", "D"),
        ("joint", "New cities in later years", "#008C83", "^"),
    ]
):
    a = z[z.design == d].set_index("model").loc[ms]
    if not a.macro_auc.between(0.50, 1).all():
        raise ValueError("Check displayed range of design AUC values.")
    ax.scatter(
        a.macro_auc,
        np.arange(6)[::-1] + (0.225 - j * 0.15),
        s=33,
        label=legend,
        color=color,
        marker=mk,
        zorder=5,
        edgecolor="white",
        lw=0.4,
    )
ax.set(
    xlabel="Macro-average one-vs-rest AUC",
    xticks=np.arange(0.5, 1.001, 0.05),
    xlim=(0.49, 1.01),
    yticks=np.arange(6)[::-1],
    yticklabels=labs,
    ylim=(-0.6, 5.65),
)
ax.tick_params(axis="y", length=0, pad=6)
ax.legend(
    frameon=False,
    loc="lower center",
    bbox_to_anchor=(0.48, 1.005),
    ncol=4,
    columnspacing=1.2,
    handletextpad=0.25,
    fontsize=9.6,
)
save(fig, "FigS_validation_designs")
