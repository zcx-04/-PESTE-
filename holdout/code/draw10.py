import argparse
import warnings
from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd

mpl.use("Agg")
from matplotlib import font_manager as fm
from matplotlib import pyplot as plt
from matplotlib import ticker
from matplotlib.colors import LinearSegmentedColormap, Normalize
from PIL import Image

ROOT = Path(__file__).resolve().parents[1] / "outputs" / "figures"
PANEL = "A1 A2 A3 A4 A5 B1 B2 B3 B4 B5 C1 C2 C4 C3 C5 D2 D3 D4 D5 D6 D7 E1 E2 E3 E4 E5".split()
SELECT = "A1 A4 B3 B4 C4 C5 D2 D7 E3 E5".split()
CM = LinearSegmentedColormap.from_list(
    "shap", ["#008BFB", "#5372E7", "#9850BA", "#D22D81", "#FF0053"], N=256
)
NORM = Normalize(0, 1)
INK = "#161E27"
LIM = (-0.565, 0.475)


def style(fonts):
    if fonts:
        fm.fontManager.addfont(str(fonts))
    warnings.filterwarnings("error", message="Glyph .* missing.*")
    tn = (
        fm.FontProperties(fname=fonts).get_name()
        if fonts
        else next(
            (
                font
                for font in ["Times New Roman", "Liberation Serif", "DejaVu Serif"]
                if font in fm.fontManager.get_font_names()
            ),
            "DejaVu Serif",
        )
    )
    fp = fm.findfont(fm.FontProperties(family=tn), fallback_to_default=False)
    assert fm.FontProperties(fname=fp).get_name() == tn
    mpl.rcParams.update(
        {
            "font.family": tn,
            "font.size": 10,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "svg.hashsalt": "SEPCR26",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.65,
            "xtick.major.width": 0.55,
            "ytick.major.width": 0.55,
            "xtick.major.size": 2.7,
            "ytick.major.size": 2.7,
            "xtick.major.pad": 2.4,
            "ytick.major.pad": 2.4,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "axes.labelsize": 10.5,
            "axes.unicode_minus": True,
            "axes.edgecolor": "#39434E",
            "axes.labelcolor": INK,
            "text.color": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "savefig.facecolor": "white",
        }
    )


def save(fig, out, name):
    for ext in ["pdf", "svg", "png"]:
        kw = (
            {"CreationDate": None, "ModDate": None}
            if ext == "pdf"
            else ({"Date": None} if ext == "svg" else {})
        )
        fig.savefig(out / (name + "." + ext), dpi=600, metadata=kw)
    with Image.open(out / (name + ".png")) as a:
        a.convert("RGB").save(
            out / (name + ".tif"), compression="tiff_lzw", dpi=(600, 600)
        )
    fig.savefig(out / (name + "_preview.png"), dpi=158)
    plt.close(fig)


def prepare():
    with np.load(ROOT.parent / "results/TreeSHAP.npz") as d:
        fs = d["features"].tolist()
        S = d["shap"].mean(axis=1)
        X = d["X"]
        ids = d["excel_row"]
    assert (
        X.shape == S.shape == (1233, 26)
        and len(set(ids)) == 1233
        and set(fs) == set(PANEL)
    )
    assert np.isfinite(S).all() and np.isfinite(X).all()

    rng = np.random.default_rng(42)
    data = {}
    for j in np.argsort(-np.abs(S).mean(axis=0), kind="stable"):
        f = fs[j]
        v = S[:, j]
        x = X[:, j]
        lo, hi = np.quantile(x, [0.05, 0.95])
        assert hi > lo
        color = np.clip((x - lo) / (hi - lo), 0, 1)
        ix = np.floor((v - LIM[0]) / (LIM[1] - LIM[0]) * 208).astype(int)
        dy = np.zeros(len(ix))
        for col in np.unique(ix):
            where = np.flatnonzero(ix == col)
            n = len(where)
            if n < 2:
                continue
            rng.shuffle(where)
            half = 0.365 * (1.0 - np.exp(-(n - 1) / 16.0))
            dy[where] = np.linspace(-half, half, n)
        idx = rng.permutation(len(x))
        df = pd.DataFrame(
            dict(
                feature=f,
                excel_row=ids,
                x_source=x,
                signed_mean=v,
                color_value=color,
                vertical_offset=dy,
            )
        )
        data[f] = (df, idx)
    return data


def bee(out, tag, order, data):
    fig = plt.figure(figsize=(180 / 25.4, 174 / 25.4))
    ax = fig.add_axes([0.067, 0.086, 0.824, 0.894])
    ax.spines["left"].set_visible(False)
    ax.set_xlim(LIM)
    ax.set_ylim(-0.77, 25.65)
    ax.set_xticks(np.arange(-5, 5) / 10)
    ax.tick_params(axis="x", labelsize=9.5, pad=3.5)
    ax.xaxis.set_major_formatter(
        ticker.FuncFormatter(
            lambda x, pos: "0" if x == 0 else f"{x:.1f}".replace("-", "−")
        )
    )
    ax.set_yticks([])
    ax.set_xlabel(
        "Mean SHAP value across five classes (raw scores)", labelpad=4.5, fontsize=11
    )
    ax.axvline(0, lw=0.94, c="#737A82", zorder=1)
    rows = []
    checks = []
    for r, f in enumerate(order):
        y0 = 25 - r
        ax.text(
            -0.02,
            y0,
            f,
            ha="right",
            va="center",
            transform=ax.get_yaxis_transform(),
            fontsize=10.15,
        )
        ax.axhline(y0, c="#D5D9DD", ls=(0, (1.3, 2.25)), lw=0.5, zorder=0)
        if r % 5 == 4:
            ax.axhline(
                y0 - 0.5, c="#B5BCC5", lw=0.46, zorder=0, xmin=-0.05, clip_on=False
            )
        df, idx = data[f]
        u = df.iloc[idx].copy()
        u.insert(2, "display_order", r + 1)
        rows.append(u)
        col = ax.scatter(
            u.signed_mean,
            y0 + u.vertical_offset,
            c=u.color_value,
            cmap=CM,
            norm=NORM,
            linewidths=0,
            s=4.05,
            alpha=0.86,
            zorder=2,
        )
        col.set_gid("points_" + f)
        np.testing.assert_array_equal(col.get_offsets()[:, 0], u.signed_mean)
        np.testing.assert_array_equal(col.get_array(), u.color_value)
        assert LIM[0] < u.signed_mean.min() <= u.signed_mean.max() < LIM[1]
        checks.append(
            dict(
                order=r + 1,
                fig9_row=r // 5 + 1,
                fig9_column=r % 5 + 1,
                feature=f,
                n=len(u),
                mean_abs=np.mean(abs(u.signed_mean)),
                min_shap=u.signed_mean.min(),
                max_shap=u.signed_mean.max(),
                color_p05=u.x_source.quantile(0.05),
                color_p95=u.x_source.quantile(0.95),
            )
        )
    cax = fig.add_axes([0.917, 0.086, 0.012, 0.894])
    bar = fig.colorbar(mpl.cm.ScalarMappable(cmap=CM, norm=NORM), cax=cax)
    bar.set_ticks([])
    bar.outline.set_visible(False)
    cax.text(
        1.55, 1, "High", ha="left", va="center", transform=cax.transAxes, fontsize=9.2
    )
    cax.text(
        1.55, 0, "Low", ha="left", va="center", transform=cax.transAxes, fontsize=9.2
    )
    bar.set_label("Feature value", rotation=270, fontsize=10.5, labelpad=12)
    layout = pd.concat(rows, ignore_index=True)
    layout.to_csv(out / "layout.csv", encoding="utf-8-sig", index=False)
    pd.DataFrame(checks).to_csv(
        out / "row_summary.csv", encoding="utf-8-sig", index=False
    )
    save(fig, out, "Fig10_" + tag)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--font", type=Path)
    args = parser.parse_args()
    ROOT.mkdir(exist_ok=True, parents=True)
    style(args.font)
    bee(ROOT, "FiveClassMean", PANEL, prepare())
