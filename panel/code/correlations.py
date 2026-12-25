import argparse
from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Rectangle
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1] / "outputs"
AUD = ROOT / "audit"
OUT = ROOT / "figures"
GROUPS = [
    ("A", "Political", 5),
    ("B", "Economic", 5),
    ("C", "Technological", 5),
    ("D", "Social", 7),
    ("E", "Environmental", 5),
]
CODES = [f"{g}{i + 1}" for g, name, n in GROUPS for i in range(n)]


def compute(workbook):
    raw = pd.read_excel(workbook, sheet_name="Sheet1", engine="openpyxl")
    assert len(raw) == 4110 and raw.id.nunique() == 274
    assert not raw.duplicated(["id", "year"]).any() and list(raw.columns[6:]) == CODES
    raw["row"] = np.arange(2, len(raw) + 2)
    keep = raw.dropna(subset=["y.1"]).sort_values(["id", "year"]).reset_index(drop=True)
    assert len(keep) == 4109 and np.isfinite(keep[CODES].to_numpy()).all()
    keys = ["row", "id", "year", "y.1"]
    folds = pd.read_csv(AUD / "test_membership.csv", usecols=keys + ["city"]).rename(
        columns={"city": "fold"}
    )
    assert not folds.duplicated(["id", "year"]).any()
    d = (
        keep.merge(folds, on=keys, how="outer", indicator=True, validate="one_to_one")
        .sort_values(["id", "year"])
        .reset_index(drop=True)
    )
    assert d._merge.eq("both").all() and d.groupby("id").fold.nunique().eq(1).all()
    split = GroupKFold(5, shuffle=True, random_state=42).split(d, groups=d.id)
    corr = []
    records = []
    for f, (tr, te) in enumerate(split, 1):
        assert np.array_equal(np.flatnonzero(d.fold.eq(f)), te)
        assert set(d.id.iloc[tr]).isdisjoint(d.id.iloc[te])
        t = d.iloc[tr]

        r = t[CODES].corr(method="pearson")
        corr.append(r.to_numpy())
        sr = r.loc["D1"].drop("D1")
        for other, value in sr[sr.abs() >= 0.70].items():
            records.append(
                dict(
                    fold=f,
                    n_training=len(tr),
                    cities_training=t.id.nunique(),
                    variable="D1",
                    paired_with=other,
                    Pearson_r=value,
                )
            )
    avg = np.mean(corr, axis=0)
    assert np.allclose(avg, avg.T) and np.allclose(np.diag(avg), 1)
    pd.DataFrame(avg, index=CODES, columns=CODES).rename_axis("feature").to_csv(
        AUD / "Fig6_mean_train_pearson.csv", float_format="%.12f", encoding="utf-8-sig"
    )
    links = pd.DataFrame(records)
    assert links.groupby("fold").size().eq(5).all()
    links.to_csv(
        AUD / "Fig6_D1_pairs_by_fold.csv",
        index=False,
        float_format="%.12f",
        encoding="utf-8-sig",
    )
    print(
        links.groupby("paired_with")["Pearson_r"].agg(["min", "mean", "max"]).round(4)
    )
    return avg


def draw(x):
    OUT.mkdir(exist_ok=True)
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.size": 12,
            "axes.unicode_minus": True,
            "text.color": "#172633",
            "xtick.color": "#172633",
            "ytick.color": "#172633",
        }
    )
    fig = plt.figure(figsize=(9.55, 10.6))
    ax = fig.add_axes([0.065, 0.134, 8.97 / 9.55, 8.97 / 10.6])
    n = len(CODES)
    cols = [
        "#14345B",
        "#1C5791",
        "#4380AF",
        "#79AACB",
        "#B9D6E8",
        "#F7F7F5",
        "#F8D0B8",
        "#ED9C76",
        "#D66446",
        "#AF302B",
        "#79152A",
    ]
    cmap = LinearSegmentedColormap.from_list("thermal", cols, N=513)
    norm = Normalize(-1, 1)

    for r in range(n):
        for c in range(n):
            value = x[r, c]
            color = cmap(norm(value))
            ax.add_patch(Rectangle((c, r), 1, 1, facecolor=color, edgecolor="none"))
            if r != c and abs(value) >= 0.70:
                txt = f"{value:.2f}".replace("-", "−")
                ax.text(
                    c + 0.50,
                    r + 0.51,
                    txt,
                    ha="center",
                    va="center",
                    fontsize=9.1,
                    color="white",
                    fontweight="bold",
                )
    ax.set(xlim=(0, n), ylim=(n, 0))
    ticks = np.arange(n) + 0.5
    ax.set_xticks(ticks, CODES, fontsize=12)
    ax.set_yticks(ticks, CODES, fontsize=12)
    ax.tick_params(length=0, pad=5)
    for labs in [ax.get_xticklabels(), ax.get_yticklabels()]:
        labs[CODES.index("D1")].set_fontweight("bold")
    for q in np.arange(1, n):
        lw = 1.65 if q in (5, 10, 15, 22) else 0.33
        ax.axvline(q, color="white", lw=lw)
        ax.axhline(q, color="white", lw=lw)
    start = 0
    for group, name, size in GROUPS:
        ax.text(
            start + size / 2,
            -0.65,
            name,
            ha="center",
            va="center",
            fontsize=13.2,
            clip_on=False,
        )
        ax.plot(
            [start + 0.10, start + size - 0.10],
            [-0.20, -0.20],
            lw=0.8,
            color="#6A7981",
            clip_on=False,
        )
        start += size
    for edge in ax.spines.values():
        edge.set_visible(False)
    cax = fig.add_axes([0.214, 0.072, 0.64, 0.018])
    sm = mpl.cm.ScalarMappable(cmap=cmap, norm=norm)
    cb = fig.colorbar(
        sm,
        cax=cax,
        orientation="horizontal",
        ticks=[-1, -0.75, -0.5, -0.25, 0, 0.25, 0.5, 0.75, 1],
    )
    cb.ax.set_xticklabels(
        ["−1", "−0.75", "−0.50", "−0.25", "0", "0.25", "0.50", "0.75", "1"]
    )
    cb.ax.tick_params(length=2.5, width=0.6, labelsize=11.7)
    cb.set_label(
        "Mean Pearson correlation across training folds", fontsize=13.0, labelpad=5
    )
    cb.outline.set_visible(False)
    cb.solids.set_rasterized(False)
    cb.solids.set_edgecolor("face")
    cb.solids.set_linewidth(0.3)
    fig.savefig(
        OUT / "Fig6_training_correlations.pdf",
        bbox_inches="tight",
        pad_inches=0.12,
        metadata={"Creator": "Matplotlib"},
    )
    fig.savefig(
        OUT / "Fig6_training_correlations.png",
        dpi=480,
        bbox_inches="tight",
        pad_inches=0.12,
    )
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description='Recreate the mean of the five outer training-only Pearson matrices (Fig. 6).\nUsage: python code/correlations.py PATH_TO_SOURCE_WORKBOOK\nRun validate.py --stage fixed (or all) before this script.\n')
    p.add_argument("workbook", type=Path)
    draw(compute(p.parse_args().workbook))
