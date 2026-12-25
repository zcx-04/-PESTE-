from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from sklearn.metrics import roc_auc_score, roc_curve

mpl.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 0.62,
        "xtick.major.width": 0.55,
        "ytick.major.width": 0.55,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.edgecolor": "#30373D",
        "text.color": "#171A20",
        "axes.labelcolor": "#181D22",
        "xtick.color": "#30373D",
        "ytick.color": "#30373D",
    }
)
ms = ["XGBoost", "Decision Tree", "Random Forest", "LightGBM", "L1 logistic", "SVM"]
labs = [
    "XGBoost",
    "Decision tree",
    "Random forest",
    "LightGBM",
    "L1 logistic regression",
    "SVM (RBF kernel)",
]


def draw(root):
    src = pd.read_csv(root / "random/predictions.csv.gz", float_precision="round_trip")
    tab = pd.read_csv(root / "random/results.csv", float_precision="round_trip")
    colors = ["#195789", "#CD672D", "#008E7A", "#B34470", "#6D53A4"]
    series = []
    fig, axs = plt.subplots(
        2,
        3,
        figsize=(10.24, 7.26),
        sharey=True,
        sharex=True,
        gridspec_kw={
            "left": 0.064,
            "right": 0.985,
            "bottom": 0.083,
            "top": 0.936,
            "wspace": 0.145,
            "hspace": 0.315,
        },
    )
    for j, (ax, m, l) in enumerate(zip(axs.flat, ms, labs)):
        a = src[(src.tag == "SBM") & (src.model == m)]
        assert len(a) == 1233
        scores = []
        labels = []
        ax.set_axisbelow(True)
        ax.grid(which="major", lw=0.35, c="#E1E5E9")
        ax.plot([0, 1], [0, 1], color="#838D95", ls=(0, (4, 4)), lw=0.7)
        for c in range(5):
            y = a.true == c + 1
            q = a[f"score_{c + 1}"]
            xx, yy, th = roc_curve(y, q)
            auc = roc_auc_score(y, q)
            scores.append(auc)
            series.append(
                pd.DataFrame(
                    {"model": m, "class": c + 1, "FPR": xx, "TPR": yy, "threshold": th}
                )
            )
            ax.plot(xx, yy, color=colors[c], lw=1.1, alpha=0.97)
            labels.append(
                Line2D(
                    [],
                    [],
                    color=colors[c],
                    lw=1.65,
                    label=f"Class {c + 1}     {auc:.4f}",
                )
            )
        ave = np.mean(scores)
        assert (
            abs(ave - tab.query('measure=="SBM" and classifier==@m').macro_AUC.item())
            < 1e-10
        )
        ax.set_title(
            f"({chr(97 + j)})  {l}", loc="left", fontweight="bold", pad=7, fontsize=11.8
        )
        ax.legend(
            handles=labels,
            loc="lower right",
            bbox_to_anchor=(1, 0.09),
            frameon=False,
            labelspacing=0.18,
            handlelength=1.6,
            handletextpad=0.6,
            fontsize=9.2,
            borderaxespad=0.14,
        )
        ax.text(
            0.972,
            0.04,
            f"Macro-AUC = {ave:.4f}",
            ha="right",
            va="bottom",
            color="#1D2331",
            transform=ax.transAxes,
            fontsize=9.9,
            fontweight="bold",
        )
        ax.set(
            xticks=np.linspace(0, 1, 6),
            yticks=np.linspace(0, 1, 6),
            xlim=(0, 1.009),
            ylim=(0, 1.009),
            aspect="equal",
        )
        ax.tick_params(direction="out", pad=3, length=2.7, labelsize=9.8)
        if j % 3 == 0:
            ax.set_ylabel("True positive rate", labelpad=6, fontsize=10.8)
        if j >= 3:
            ax.set_xlabel("False positive rate", labelpad=6, fontsize=10.8)
    for ext in ["pdf", "png", "tif"]:
        opts = {"pil_kwargs": {"compression": "tiff_lzw"}} if ext == "tif" else {}
        fig.savefig(
            root / ("Fig7_SuperSBM_ROC." + ext),
            dpi=(600 if ext == "tif" else 140),
            facecolor="white",
            **opts,
        )
    plt.close(fig)
    pd.concat(series, ignore_index=True).to_csv(
        root / "Fig7_ROC_coordinates.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )


if __name__ == "__main__":
    draw(Path(__file__).resolve().parent / "outputs")
