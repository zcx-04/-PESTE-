import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import PathPatch, Rectangle
from matplotlib.path import Path as MPath
from scipy.stats import spearmanr
from temporal_checks import REF, YEARS, compare_files
from temporal_models import FEATURES, require

palette = {
    "A": "#BB692D",
    "B": "#218367",
    "C": "#785398",
    "D": "#316FA4",
    "E": "#BB426C",
}
ink = "#19252D"
line = "#41515B"
pale = "#CDD6D8"
ocean = "#13627e"
orange = "#b24e21"
muted = "#455e6a"
grid = "#d9e3e6"


def save(fig, out, name, tif):
    fig.savefig(out / (name + ".png"), dpi=300, facecolor="white")
    fig.savefig(out / (name + ".pdf"), facecolor="white")
    if tif:
        fig.savefig(
            out / (name + ".tif"),
            dpi=600,
            facecolor="white",
            pil_kwargs={"compression": "tiff_lzw"},
        )
    plt.close(fig)


def calc(frame, spec, year):
    v = frame.loc[:, ["early", "late"]].copy()
    require(len(v) == 26 and set(v.index) == set(FEATURES), "Feature mismatch")
    require(v.early.nunique() == v.late.nunique() == 26, "Tied feature ranks")
    ranks = v.rank(ascending=False).astype(int)
    top_early = set(v.nlargest(10, "early").index)
    top_late = set(v.nlargest(10, "late").index)
    tech = v[v.index.str.startswith("C")]
    s = {
        "spec": spec,
        "last_early_year": year,
        "rho": spearmanr(v.early, v.late).statistic,
        "top10_shared": len(top_early & top_late),
        "top10_enter": ",".join(sorted(top_late - top_early)),
        "top10_leave": ",".join(sorted(top_early - top_late)),
    }
    for period in ["early", "late"]:
        s[period + "_top10_pct"] = 100 * v.nlargest(10, period)[period].sum()
        s[period + "_tech_pct"] = 100 * tech[period].sum()
        s[period + "_C2_in_tech_pct"] = (
            100 * tech.loc["C2", period] / tech[period].sum()
        )
        s[period + "_C4_C5_in_tech_pct"] = (
            100 * tech.loc[["C4", "C5"], period].sum() / tech[period].sum()
        )
        s[period + "_C5_minus_C2_pp"] = 100 * (
            v.loc["C5", period] - v.loc["C2", period]
        )
        s[period + "_E3_E5_pct"] = 100 * v.loc[["E3", "E5"], period].sum()
    return ranks, s


def draw(v, year, method, name, limit, tick, tag, out, tif):
    ranks, summary = calc(v, method, year)
    rho = summary["rho"]
    fig = plt.figure(figsize=(8.4, 6.95))
    a = fig.add_axes([0, 0, 1, 1])
    a.set_xlim(0, 100)
    a.set_ylim(30.8, -2.62)
    a.axis("off")

    def t(x, y, s, fs=10, weight="normal", color=ink, ha="center", **kw):
        return a.text(
            x,
            y,
            s,
            fontsize=fs,
            fontweight=weight,
            color=color,
            va="center",
            ha=ha,
            **kw,
        )

    def ln(x1, x2, y1, y2, c=line, lw=0.65, **kw):
        a.plot([x1, x2], [y1, y2], color=c, lw=lw, **kw)

    for s, period, label in [
        (-1, "early", "2008–" + str(year)),
        (1, "late", str(year + 1) + "–2022"),
    ]:
        zero = 50 + s * 16.55
        edge = zero + s * 22.8
        rx = 50 + s * 47.1
        t(rx, -1.59, "Rank", 9.7, "bold")
        t((zero + edge) / 2, -1.59, label, 14, "bold")
        ln(50 + s * 12.96, 50 + s * 49.05, -0.76, -0.76, lw=0.8)
        for j in range(0, limit + 1, tick):
            x = zero + s * 22.8 * j / limit
            ln(x, x, -0.47, 25.63, c=pale, lw=0.42, ls=(0, (2.4, 2.8)), zorder=0)
            ln(x, x, 25.63, 25.82, lw=0.57)
            t(x, 26.23, str(j), 9.1, color=line)
        ln(zero, edge, 25.63, 25.63, lw=0.69)
        t((zero + edge) / 2, 27.09, tag, 9.9, "bold")
        order = v[period].sort_values(ascending=False)
        for i, (feat, weight) in enumerate(order.items()):
            w = weight * 100 * 22.8 / limit
            x = zero + s * w
            t(
                rx,
                i,
                str(i + 1),
                9.6,
                "bold" if i < 5 else "normal",
                color=ink if i < 5 else line,
            )
            a.add_patch(
                Rectangle(
                    (min(zero, x), i - 0.315),
                    w,
                    0.63,
                    linewidth=0.58,
                    facecolor="#FFE087" if s == -1 else "#D6E688",
                    edgecolor="#91702F" if s == -1 else "#637635",
                    hatch="////" if s == -1 else None,
                    zorder=2,
                )
            )
            t(
                x + s * 0.55,
                i,
                f"{weight * 100:.3f}",
                9.25,
                ha="right" if s == -1 else "left",
                zorder=4,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.17},
            )
            t(50 + s * 14.28, i, feat, 10.15, "bold")
        ln(zero, zero, -0.48, 25.63, lw=0.73, zorder=3)
    t(50, -1.64, "Spearman ρ", 10, "bold", line)
    t(50, -0.82, f"{rho:.4f}", 10.7, "bold")
    for j, feat in enumerate(
        sorted(
            ranks.index,
            key=lambda f: (
                f in ("C5", "C2"),
                abs(ranks.loc[f, "early"] - ranks.loc[f, "late"]),
            ),
        )
    ):
        y0, y1 = ranks.loc[feat, ["early", "late"]] - 1
        col = palette[feat[0]]
        x0 = 38.45
        x1 = 61.55
        width = 1.54 if feat in ("C2", "C5") else 1.18
        p = MPath([(x0, y0), (47.4, y0), (52.6, y1), (x1, y1)], [1, 4, 4, 4])
        a.add_patch(
            PathPatch(
                p,
                fill=False,
                edgecolor=col,
                linewidth=width,
                capstyle="round",
                zorder=3 + j * 0.1,
                path_effects=[
                    pe.Stroke(linewidth=width + 1.25, foreground="white"),
                    pe.Normal(),
                ],
            )
        )
        a.scatter(
            [x0, x1],
            [y0, y1],
            s=23.3,
            edgecolor="white",
            facecolor=col,
            linewidth=0.58,
            zorder=22,
        )
    ln(1.2, 98.8, 28.05, 28.05, c="#AFBABC", lw=0.55)
    for x, group, label in [
        (3.4, "A", "Politics (A)"),
        (21.3, "B", "Economy (B)"),
        (40.1, "C", "Technology (C)"),
        (61.2, "D", "Society (D)"),
        (78.6, "E", "Environment (E)"),
    ]:
        ln(x, x + 2.93, 29.39, 29.39, c=palette[group], lw=1.45)
        a.scatter([x + 1.465], [29.39], s=22, c=palette[group], zorder=8)
        t(x + 3.94, 29.39, label, 10, ha="left")

    save(fig, out, name, tif)
    return summary


def fmt(x):
    return f"{x:+.3f}".replace("-", "−")


def txt(ax, x, y, s, size=10, weight="normal", color=ink, ha="center", **kw):
    return ax.text(
        x, y, s, va="center", ha=ha, fontsize=size, fontweight=weight, color=color, **kw
    )


def paired(df, out, tif):
    fig = plt.figure(figsize=(7.25, 5.78))
    panelheight = 0.985
    for i, (year, lab) in enumerate(
        [(2014, "One year earlier"), (2016, "One year later")]
    ):
        ax = fig.add_axes([0.003 + i * 0.505, 0.004, 0.489, panelheight])
        ax.set_xlim(-1.6, 12.35)
        ax.set_ylim(28.85, -4.08)
        ax.axis("off")
        v = df[year]
        pre = v.S_pre_pct
        post = v.S_post_pct
        txt(ax, -1.48, -3.39, "ab"[i], 13, "bold", ha="left")
        txt(ax, 5.52, -3.38, lab, 12.2, "bold")
        for xp, mark, clr, period in [
            (1.07, "o", ocean, "2008–" + str(year)),
            (6.61, "D", orange, str(year + 1) + "–2022"),
        ]:
            ax.scatter(xp, -2.03, marker=mark, c=clr, s=22, zorder=6, lw=0.2, ec=clr)
            txt(ax, xp + 0.36, -2.03, period, 10, "bold", clr, "left")
        txt(ax, 11.04, -2.03, "Δ (pp)", 9.4, "bold")
        for yy in [0, 5, 10, 15, 21]:
            if yy in (5, 15):
                ax.add_patch(
                    Rectangle(
                        (-1.56, yy - 0.5),
                        13.86,
                        5 if yy == 5 else 6,
                        fc="#f3f7f8",
                        ec="none",
                        zorder=0,
                    )
                )
        for y in [-0.5, 4.5, 9.5, 14.5, 20.5, 25.5]:
            ax.plot(
                [-1.55, 12.29],
                [y, y],
                color="#afc3ca" if -0.5 < y < 25.5 else "#577385",
                lw=0.54,
                zorder=2,
            )
        for x in [0, 2, 4, 6, 8]:
            ax.plot([x, x], [-0.5, 25.53], lw=0.43, c=grid, zorder=1)
            txt(ax, x, 26.32, str(x), 9.6, color=muted)
        for j, f in enumerate(FEATURES):
            a, b = pre.loc[f], post.loc[f]
            txt(ax, -0.41, j, f, 9.55, "bold", ink, "right")
            ax.plot(
                [a, b],
                [j, j],
                color="#8196a0",
                lw=1.3,
                solid_capstyle="round",
                zorder=3,
            )
            ax.scatter(a, j, s=23, marker="o", c=ocean, lw=0.42, ec="white", zorder=4)
            ax.scatter(b, j, s=13.5, marker="D", c=orange, lw=0.4, ec="white", zorder=5)
            txt(ax, 12.16, j, fmt(b - a), 9.2, weight="normal", color=ink, ha="right")
        txt(ax, 4.56, 27.55, "SHAP importance share (%)", 10)
    save(fig, out, "Fig_R6_1_SHAP_periods", tif)


def rankmap(df, out, tif):
    fig = plt.figure(figsize=(7.25, 5.65))
    ax = fig.add_axes([0.004, 0.006, 0.992, 0.986])
    ax.set_xlim(-0.95, 13.38)
    ax.set_ylim(28.5, -4.01)
    ax.axis("off")
    palette = LinearSegmentedColormap.from_list(
        "rank", ["#164665", "#296e83", "#68a6ae", "#a8d1cf", "#dcece7", "#f3f6f2"], N=26
    )
    for i, (year, tag) in enumerate(
        [(2014, "One year earlier"), (2015, "Baseline"), (2016, "One year later")]
    ):
        g = i * 4.5
        v = df[year]
        txt(ax, g + 2.07, -3.32, tag, 11.75, "bold")
        ax.plot([g, g + 4.14], [-2.66, -2.66], c="#60808c", lw=0.55)
        for k, (s, period) in enumerate(
            [("pre", f"2008–{year}"), ("post", f"{year + 1}–2022")]
        ):
            x = g + k * 2.14
            txt(ax, x + 1, -2.04, period, 10, "bold", muted)
            for h, (meth, label) in enumerate([("S", "SHAP"), ("A", "ALE")]):
                xx = x + h
                txt(ax, xx + 0.5, -1.04, label, 9.25, "bold")
                for j, f in enumerate(FEATURES):
                    rank = int(v.loc[f, meth + "_" + s + "_rank"])
                    fc = palette(rank - 1)
                    ax.add_patch(
                        Rectangle(
                            (xx + 0.009, j - 0.48),
                            0.982,
                            0.96,
                            fc=fc,
                            ec="white",
                            lw=0.28,
                        )
                    )
                    txt(
                        ax,
                        xx + 0.5,
                        j,
                        str(rank),
                        9.7,
                        "bold" if rank <= 5 else "normal",
                        "white" if rank <= 9 else "#0C2936",
                    )
            txt(
                ax,
                x + 1,
                26.42,
                f"{spearmanr(v['S_' + s + '_rank'], v['A_' + s + '_rank']).statistic:.4f}",
                10.2,
                "bold",
                ocean,
            )
    for j, f in enumerate(FEATURES):
        txt(ax, -0.14, j, f, 9.7, "bold", ink, "right")
    for y in [4.5, 9.5, 14.5, 20.5]:
        ax.plot([-0.87, 13.13], [y, y], c="white", lw=1.18, zorder=4)
    txt(ax, -0.13, 26.4, "ρ", 12.4, "bold", ocean, "right")
    ax.plot([-0.85, 13.13], [25.74, 25.74], c="#60808c", lw=0.55)
    txt(ax, 4.1, 27.9, "Rank   1", 9.7, "bold", ink, "right")
    for k in range(26):
        ax.add_patch(
            Rectangle((4.26 + k * 0.143, 27.6), 0.147, 0.58, fc=palette(k), ec="none")
        )
    txt(ax, 8.12, 27.9, "26", 9.7, "bold", ink, "left")
    save(fig, out, "Fig_R6_2_SHAP_ALE_ranks", tif)


def render(source, destination, tif=False):

    out = destination / "figures"
    out.mkdir(exist_ok=True, parents=True)
    weights = pd.read_csv(source / "independent" / "period_weights.csv")
    period = (
        weights[weights.cut == 2015].pivot(
            index="feature", columns="period", values="pct"
        )
        / 100
    )
    require((period.sum() - 1).abs().max() < 1e-10, "Unexpected figure totals")
    imp = pd.read_csv(source / "city5" / "importance.csv")
    df = {
        year: imp[(imp.bins == 10) & (imp.last_early_year == year)].set_index("feature")
        for year in YEARS
    }
    available = {font.name for font in font_manager.fontManager.ttflist}
    family = next(
        f
        for f in ("Times New Roman", "Liberation Serif", "DejaVu Serif")
        if f in available
    )
    with plt.rc_context(
        {
            "font.family": family,
            "font.size": 10,
            "pdf.fonttype": 42,
            "hatch.linewidth": 0.36,
            "axes.linewidth": 0.75,
            "lines.solid_capstyle": "round",
        }
    ):
        paired(df, out, tif)
        rankmap(df, out, tif)
        stats = [
            draw(
                period,
                2015,
                "Separate models, SHAP",
                "Fig11_Jenks",
                10,
                2,
                "SHAP importance share (%)",
                out,
                tif,
            )
        ]
        for year, table in df.items():
            for method, name, limit, step, axis in (
                ("S", "SHAP", 10, 2, "SHAP importance share (%)"),
                ("A", "ALE", 12, 3, "Mean absolute ALE share (%)"),
            ):
                part = table[[method + "_pre_pct", method + "_post_pct"]] / 100
                part.columns = ["early", "late"]
                stats.append(
                    draw(
                        part,
                        year,
                        "Common model, " + name,
                        f"Ranks_{name}_{year}",
                        limit,
                        step,
                        axis,
                        out,
                        tif,
                    )
                )
    summary = destination / "rank_summary.csv"
    pd.DataFrame(stats).to_csv(summary, index=False, encoding="utf-8-sig")
    compare_files(summary, REF / "rank_summary.csv")
    print(f"Nine plots verified and drawn using {family}: {out}")
