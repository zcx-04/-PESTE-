import argparse
from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd

mpl.use("Agg")
import warnings

from matplotlib import font_manager as fm
from matplotlib import pyplot as plt
from matplotlib import ticker
from matplotlib.textpath import TextToPath
from PIL import Image

ORDER = "A1 A2 A3 A4 A5 B1 B2 B3 B4 B5 C1 C2 C4 C3 C5 D2 D3 D4 D5 D6 D7 E1 E2 E3 E4 E5".split()
BASE = Path(__file__).resolve().parents[1] / "outputs" / "figures"
parser = argparse.ArgumentParser()
parser.add_argument("--source", type=Path, default=BASE.parent / "results")
parser.add_argument(
    "--font",
    type=Path,
    help="Path to the Times New Roman regular font, when not installed",
)
parser.add_argument("--preview-only", action="store_true")
parser.add_argument(
    "--panels",
    action="store_true",
    help="Also save each individual plot as a separate PDF and PNG",
)
a = parser.parse_args()
dest = BASE
if a.font:
    fm.fontManager.addfont(str(a.font))
family = next(
    (
        font
        for font in ["Times New Roman", "Liberation Serif", "DejaVu Serif"]
        if font in fm.fontManager.get_font_names()
    ),
    "DejaVu Serif",
)
fp = a.font or Path(
    fm.findfont(fm.FontProperties(family=family), fallback_to_default=False)
)
family = fm.FontProperties(fname=fp).get_name()
mpl.rcParams.update(
    {
        "font.family": family,
        "font.size": 6.4,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "svg.hashsalt": "SEPCR9classic",
        "axes.linewidth": 0.41,
        "axes.edgecolor": "#111111",
        "axes.unicode_minus": True,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.width": 0.38,
        "ytick.major.width": 0.38,
        "xtick.major.size": 1.9,
        "ytick.major.size": 1.9,
        "xtick.major.pad": 1.6,
        "ytick.major.pad": 1.8,
        "xtick.labelsize": 6.1,
        "ytick.labelsize": 6.1,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "text.color": "black",
    }
)
warnings.filterwarnings("error", message="Glyph .* missing.*")
mat = np.load(a.source / "TreeSHAP.npz")
names = mat["features"].tolist()
ids = mat["excel_row"]
xx = mat["X"]
ss = mat["shap"].mean(axis=1)
bee = pd.read_csv(BASE / "layout.csv", float_precision="round_trip")
assert (
    bee.drop_duplicates("feature").sort_values("display_order").feature.tolist()
    == ORDER
)
assert (
    set(names) == set(ORDER)
    and len(np.unique(ids)) == 1233
    and ss.shape == xx.shape == (1233, 26)
)
assert not bee.duplicated(["feature", "excel_row"]).any() and len(bee) == ss.size
for f in ORDER:
    g = bee.loc[bee.feature == f].set_index("excel_row").loc[ids]
    np.testing.assert_array_equal(g.signed_mean, ss[:, names.index(f)])
    np.testing.assert_array_equal(g.x_source, xx[:, names.index(f)])


def font(size):
    return fm.FontProperties(fname=fp, size=size)


t2p = TextToPath()


def line(ax, f, before, after, size, y, offset):
    parts = [
        (before + f[0], size, 0),
        (f[1], size * 0.74, -0.22 * size),
        (after, size, 0),
    ]
    widths = [
        t2p.get_text_width_height_descent(t, font(z), False)[0] for t, z, q in parts
    ]
    x = -sum(widths) * 0.5
    for (t, z, q), w in zip(parts, widths):
        if t:
            ax.annotate(
                t,
                xy=(0.5, y),
                xycoords="axes fraction",
                xytext=(x, offset + q),
                textcoords="offset points",
                va="baseline",
                ha="left",
                annotation_clip=False,
                fontproperties=font(z),
            )
        x += w


def fmt(t, pos=None):
    return f"{t:g}".replace("-", "−") if abs(t) > 1.0e-10 else "0"


def setticks(ax, v, dim, f, scale):
    lo, hi = v.min(), v.max()
    if dim == "y":
        lo, hi = min(lo, 0.0), max(hi, 0.0)
    pad = (hi - lo) * 0.054
    left, right = lo - pad, hi + pad
    getattr(ax, "set_" + dim + "lim")(left, right)
    axis = getattr(ax, dim + "axis")
    for n in [5, 6, 7]:
        t = ticker.MaxNLocator(
            nbins=n, steps=[1, 2, 2.5, 5, 10], min_n_ticks=3
        ).tick_values(left, right)
        t = t[(t >= left) & (t <= right)]
        if len(t) >= 3:
            break
    if dim == "x":
        custom = {
            "A1": [0, 30, 60, 90, 120, 150],
            "B4": [0, 10, 20, 30, 40, 50, 60, 70],
            "C2": [0, 3000, 6000, 9000],
            "E5": [0, 5, 10, 15, 20, 25],
            "D4": [0, 10, 20, 30, 40, 50],
            "E4": [0, 50, 100, 150, 200, 250],
            "B5": [0, 3, 6, 9, 12, 15, 18],
        }
        if f in custom:
            t = np.asarray(custom[f])
    if dim == "x" and f == "C4":
        t = np.array([0, 2, 4, 6, 8, 10])
    axis.set_ticks(t)
    axis.set_major_formatter(ticker.FuncFormatter(fmt))
    for label in axis.get_ticklabels():
        label.set_fontproperties(font(6.05 * scale))


def keybox(ax, x, y, scale):
    xmin, xmax = ax.get_xlim()
    ymin, ymax = ax.get_ylim()
    xx = (x - xmin) / (xmax - xmin)
    yy = (y - ymin) / (ymax - ymin)

    corners = [
        ("upper right", xx > 0.56, yy > 0.81, 1),
        ("upper left", xx < 0.44, yy > 0.81, 1),
        ("lower right", xx > 0.56, yy < 0.19, 0),
        ("lower left", xx < 0.44, yy < 0.19, 0),
    ]
    zy = -ymin / (ymax - ymin)
    for loc, xc, yc, up in corners:
        if (up and zy > 0.84) or (not up and zy < 0.16):
            continue
        if not (xc & yc).any():
            break
    else:
        ax.set_ylim(ymin, ymax + 0.19 * (ymax - ymin))
        loc = "upper right"
    leg = ax.legend(
        loc=loc,
        prop=font(5.4 * scale),
        borderaxespad=0.49,
        handlelength=1.6,
        handletextpad=0.48,
        borderpad=0.3,
        facecolor="white",
        frameon=True,
        edgecolor="#BBBBBB",
        framealpha=0.95,
        fancybox=True,
    )
    leg.get_frame().set_linewidth(0.3 * scale)
    return leg


def panel(ax, f, scale=1):
    j = names.index(f)
    x = xx[:, j]
    s = ss[:, j]
    for sp in ax.spines.values():
        sp.set_linewidth(0.42 * scale)
    ax.tick_params(
        axis="both",
        which="major",
        length=1.9 * scale,
        width=0.4 * scale,
        pad=1.7 * scale,
    )
    setticks(ax, x, "x", f, scale)
    setticks(ax, s, "y", f, scale)
    ax.set_ylabel(
        "Mean SHAP value", fontproperties=font(6.65 * scale), labelpad=1.7 * scale
    )
    art = ax.scatter(
        x,
        s,
        s=(1.38 * scale) ** 2,
        facecolors="#007DAF",
        edgecolors="#071B29",
        alpha=0.64,
        linewidths=0.18 * scale,
        marker="o",
        zorder=2,
        rasterized=False,
    )
    art.set_gid("points_" + f)
    np.testing.assert_array_equal(art.get_offsets(), np.c_[x, s])
    ax.axhline(
        0, c="black", lw=0.61 * scale, ls=(0, (3.5, 2.3)), label="SHAP = 0", zorder=3
    )
    line(ax, f, "", "", 6.38 * scale, 1, 3.75 * scale)
    line(ax, f, "", " (Feature value)", 6.7 * scale, 0, -16.3 * scale)
    return keybox(ax, x, s, scale)


def make(allfig=True, f=None):
    cols, rows, k = (5, 6, 1.0) if allfig else (1, 1, 2.35)
    cw, ch = 145.0, 134.0
    side = 5 if allfig else 3
    W, H = cw * cols + 2 * side, ch * rows
    fig = plt.figure(figsize=(W * k / 72, H * k / 72), dpi=150)
    items = []
    for i, code in enumerate(ORDER if allfig else [f]):
        cx = i % 5
        cy = i // 5
        ax = fig.add_axes(
            [(side + cx * cw + 36) / W, (H - (cy + 1) * ch + 23) / H, 96.5 / W, 90 / H],
            label=code,
        )
        leg = panel(ax, code, k)
        items.append((code, ax, leg))
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = []
    for code, ax, leg in items:
        bbox = ax.get_tightbbox(renderer)
        assert (
            bbox.xmin >= -0.01
            and bbox.ymin >= -0.01
            and bbox.xmax <= fig.bbox.xmax + 0.01
            and bbox.ymax <= fig.bbox.ymax + 0.01
        ), (code, bbox, fig.bbox)
        for key, other in boxes:
            assert not bbox.overlaps(other), (key, code, bbox, other)
        boxes.append((code, bbox))
        p = ax.transData.transform(ax.collections[0].get_offsets())
        rect = leg.get_window_extent(renderer).padded(1.0 * k * fig.dpi / 72)
        assert not (
            (p[:, 0] >= rect.xmin)
            & (p[:, 0] <= rect.xmax)
            & (p[:, 1] >= rect.ymin)
            & (p[:, 1] <= rect.ymax)
        ).any(), code
    return fig


if __name__ == "__main__":
    f = make()
    f.savefig(dest / "Fig9_FiveClassMean_preview.png", dpi=173)
    if not a.preview_only:
        f.savefig(
            dest / "Fig9_FiveClassMean.pdf",
            metadata={
                "CreationDate": None,
                "ModDate": None,
                "Title": "Signed SHAP values averaged across all five SEPCR class scores",
            },
        )
        f.savefig(dest / "Fig9_FiveClassMean.svg", metadata={"Date": None})
        f.savefig(dest / "Fig9_FiveClassMean.png", dpi=600)
        with Image.open(dest / "Fig9_FiveClassMean.png") as im:
            im.convert("RGB").save(
                dest / "Fig9_FiveClassMean.tif", dpi=(600, 600), compression="tiff_lzw"
            )
    plt.close(f)
    if a.panels:
        folder = dest / "panels"
        folder.mkdir(exist_ok=True)
        for i, key in enumerate(ORDER):
            f = make(False, key)
            name = f"{i + 1:02}_{key}"
            f.savefig(
                folder / (name + ".pdf"),
                metadata={"CreationDate": None, "ModDate": None},
            )
            f.savefig(folder / (name + ".png"), dpi=600)
            plt.close(f)
    print("Verified all 32,058 coordinates, all labels, and all legend positions.")
