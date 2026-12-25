import argparse
import warnings
from pathlib import Path

import matplotlib as mpl
import pandas as pd

mpl.use("Agg")
from matplotlib import font_manager as fm
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator
from PIL import Image

root = Path(__file__).resolve().parents[1] / "outputs"
out = root / "figures"
out.mkdir(exist_ok=True)
parser = argparse.ArgumentParser()
parser.add_argument(
    "--font", help="Path to Times New Roman regular TTF, if not installed"
)
args = parser.parse_args()
if args.font:
    fm.fontManager.addfont(args.font)
tn = next(
    (
        font
        for font in ["Times New Roman", "Liberation Serif", "DejaVu Serif"]
        if font in fm.fontManager.get_font_names()
    ),
    "DejaVu Serif",
)
mpl.rcParams.update(
    {
        "font.family": tn,
        "font.size": 9.0,
        "pdf.fonttype": 42,
        "axes.unicode_minus": True,
        "axes.linewidth": 0.60,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#343b43",
        "axes.labelcolor": "#111922",
        "text.color": "#111922",
        "xtick.color": "#283640",
        "ytick.color": "#283640",
        "xtick.major.size": 2.4,
        "ytick.major.size": 2.4,
        "xtick.major.width": 0.56,
        "ytick.major.width": 0.56,
        "xtick.major.pad": 2.6,
        "ytick.major.pad": 2.6,
        "xtick.labelsize": 8.3,
        "ytick.labelsize": 8.3,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
        "axes.labelsize": 9.1,
        "axes.labelpad": 3.5,
        "lines.solid_capstyle": "round",
    }
)
warnings.filterwarnings("error", message="Glyph .* missing.*")
blue = "#155c77"
red = "#af4c24"
figdata = root / "analysis"
profiles = pd.read_csv(figdata / "profiles.csv", float_precision="round_trip")
edges = pd.read_csv(figdata / "edges.csv", float_precision="round_trip")
cor = pd.read_csv(figdata / "Table_R1.csv").set_index("feature")
focus = ["A1", "B4", "E3", "E5"]
outfiles = ["FigR1_FiveClass_SHAP_ALE", "FigR2_FiveClass_ALE"]


def save(fig, name):
    fig.savefig(out / (name + ".pdf"), metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(out / (name + ".png"), dpi=600)
    with Image.open(out / (name + ".png")) as orig:
        orig.convert("RGB").save(
            out / (name + ".tif"), dpi=(600, 600), compression="tiff_lzw"
        )
    fig.savefig(out / (name + "_preview.png"), dpi=157)
    plt.close(fig)


def lines(ax, x, y, primary, tag):
    col = blue if primary else red
    return ax.plot(
        x,
        y,
        marker="o" if primary else "s",
        markersize=3.25 if primary else 3.7,
        markerfacecolor=col if primary else "white",
        markeredgewidth=0.65 if primary else 0.84,
        color=col,
        linestyle="-" if primary else (0, (4, 2.3)),
        linewidth=1.13 if primary else 1.0,
        zorder=4 if primary else 3,
        label=tag,
    )[0]


def style(ax, j, mode):
    f = focus[j]
    ax.axhline(0, lw=0.65, color="#858b8f", ls=(0, (2.6, 2.7)), zorder=1)
    ax.text(
        0,
        1.063,
        "(" + ("ABCD"[j]) + ")   " + f,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=10.4,
    )
    if not mode:
        ax.text(
            1,
            1.063,
            "Spearman correlation = %.4f" % cor.loc[f, "rho_10"],
            transform=ax.transAxes,
            va="bottom",
            ha="right",
            fontsize=8.9,
        )
    ax.tick_params(direction="out")
    if j % 2 == 0:
        ax.set_ylabel(
            "Profile value (raw score)" if not mode else "Mean ALE (raw score)"
        )
    ax.set_xlabel("Predictor decile" if not mode else "Feature value")
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
    ax.margins(y=0.115, x=0.042)


for mode in [0, 1]:
    fig, axes = plt.subplots(2, 2, figsize=(7.12, 5.02))
    fig.subplots_adjust(
        left=0.101, right=0.976, bottom=0.218, top=0.929, hspace=0.644, wspace=0.244
    )
    for i, ax in enumerate(axes.flat):
        f = focus[i]
        style(ax, i, mode)
        if not mode:
            sub = profiles[(profiles.feature == f) & (profiles.bins == 10)]
            assert len(sub) == 10
            h1 = lines(ax, sub.bin, sub.shap_mean_raw, False, "Mean SHAP value")
            h2 = lines(ax, sub.bin, sub.ale_mean_raw, True, "Mean ALE")
            ax.set_xticks(range(1, 11))
            ax.set_xlim(0.6, 10.4)
        else:

            def subdata(b):
                return edges[
                    (edges.feature == f)
                    & (edges.bins == b)
                    & (edges.edge > 0)
                    & (edges.edge < b)
                ]

            g10 = subdata(10)
            g20 = subdata(20)
            assert len(g10) == 9 and len(g20) == 19
            h1 = lines(ax, g10.x, g10.ale_mean_raw, False, "10 groups")
            h2 = lines(ax, g20.x, g20.ale_mean_raw, True, "20 groups")
            xticks = (
                [20, 35, 50, 65, 80],
                [5, 8, 11, 14, 17, 20],
                [0, 0.5, 1, 1.5, 2],
                [6, 9, 12, 15, 18, 21],
            )
            ax.set_xticks(xticks[i])
    key = fig.legend(
        handles=[h1, h2],
        loc="center",
        bbox_to_anchor=(0.5, 0.059),
        ncol=2,
        frameon=False,
        fontsize=9.4,
        handlelength=2.9,
        handletextpad=0.75,
        columnspacing=3.0,
        borderaxespad=0,
        borderpad=0.2,
    )
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bb = [ax.get_tightbbox(renderer) for ax in axes.flat]
    keybox = key.get_window_extent(renderer)
    clearance = (min(b.y0 for b in bb) - keybox.y1) * 72 / fig.dpi
    assert abs((keybox.x0 + keybox.x1) / 2 - fig.bbox.width / 2) < 0.02
    assert clearance > 7 and keybox.y0 * 72 / fig.dpi > 5
    print(
        outfiles[mode],
        "legend clearance (pt)",
        round(clearance, 2),
        "lower margin (pt)",
        round(keybox.y0 * 72 / fig.dpi, 2),
    )
    for i, b in enumerate(bb):
        assert (
            b.xmin > 0
            and b.ymin > 0
            and b.xmax < fig.bbox.width
            and b.ymax < fig.bbox.height
        )
        for other in bb[:i]:
            assert not b.overlaps(other)
    save(fig, outfiles[mode])
