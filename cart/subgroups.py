from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd

if __package__:
    from .reproduce import GROUPS, REGIONS, YEARS
else:
    from reproduce import GROUPS, REGIONS, YEARS

ROOT = Path(__file__).resolve().parent
GROUPED = ROOT.parent / "grouped"
OUT = ROOT / "outputs" / "subgroups"
MIN_CITIES = 15


def load():
    from sepcr_labels import read_panel

    panel = read_panel().sort_values(["id", "year"])
    with np.load(GROUPED / "outputs" / "ale" / "oof.npz", allow_pickle=False) as pack:
        keys = pd.DataFrame({k: pack[k] for k in ("id", "year", "fold")})
        features, shap = pack["features"], pack["shap"]
        np.testing.assert_array_equal(panel[["id", "year"]], keys[["id", "year"]])
        np.testing.assert_array_equal(panel.jenks_class, pack["classes"])
    if (
        shap.shape != (4110, 5, 26)
        or not np.isfinite(shap).all()
        or len(keys) != len(shap)
        or len(features) != 26
        or len(set(features)) != 26
    ):
        raise ValueError("Check the shape and integrity of the OOF contributions.")
    if (
        keys.duplicated(["id", "year"]).any()
        or set(keys.year) != set(YEARS)
        or set(keys.fold) != set(range(1, 6))
        or not keys.groupby("id").fold.nunique().eq(1).all()
    ):
        raise ValueError("Require one record per city-year and one fold per city.")
    names = pd.read_csv(ROOT / "outputs" / "City_groups_274.csv").set_index("地区代码")
    if (
        not names.index.is_unique
        or set(names.index) != set(keys.id)
        or names["图14组别"].value_counts().to_dict() != dict(enumerate(GROUPS, 1))
    ):
        raise ValueError("Check city IDs and archived group sizes.")
    keys["city_type"] = "G" + keys.id.map(names["图14组别"]).astype(str)
    lookup = {code: name for name, codes in REGIONS.items() for code in codes}
    keys["region"] = (keys.id // 10000).map(lookup)
    if keys.isna().any().any() or not keys.groupby("id").size().eq(len(YEARS)).all():
        raise ValueError("Check region mapping and balanced city panels.")

    return keys, pd.DataFrame(np.abs(shap).mean(axis=1), columns=features)


def summarize(keys, values):
    national = values.mean()
    ref = pd.read_csv(GROUPED / "reference" / "ale" / "importance.csv")
    archived = ref.query("fold == 0 and level == 0").set_index("feature").mean_abs
    np.testing.assert_allclose(
        national, archived.loc[national.index], rtol=0, atol=1e-12
    )
    check = pd.DataFrame(
        {"national": national, "archive": archived.loc[national.index]}
    )
    tables = []
    for partition, labels in (
        ("national", ["All"]),
        ("region", list(REGIONS)),
        ("city_type", [f"G{i}" for i in range(1, 8)]),
    ):
        weighted = np.zeros(len(national))
        total_n = 0
        for label in labels:
            mask = (
                np.ones(len(keys), dtype=bool)
                if label == "All"
                else keys[partition].eq(label)
            )
            cities = keys.loc[mask, "id"].nunique()
            n = int(mask.sum())
            score = values.loc[mask].mean()
            if n == 0 or n != cities * len(YEARS) or score.sum() <= 0:
                raise ValueError(f"Invalid group: {label}")
            share = 100 * score / score.sum()
            np.testing.assert_allclose(share.sum(), 100, rtol=0, atol=1e-10)
            small = cities < MIN_CITIES
            rank = score.rank(ascending=False, method="min").astype("Int64")
            if small:
                rank[:] = pd.NA
            tables.append(
                pd.DataFrame(
                    dict(
                        partition=partition,
                        group=label,
                        cities=cities,
                        city_years=n,
                        feature=score.index,
                        mean_abs=score,
                        share_pct=share,
                        rank=rank,
                        small_group=small,
                    )
                )
            )
            weighted += n * score.to_numpy()
            total_n += n
        if total_n != len(values):
            raise ValueError("Partition does not exhaust the panel.")
        if partition != "national":
            restored = weighted / total_n
            np.testing.assert_allclose(restored, national, rtol=0, atol=1e-12)
            check[partition + "_weighted"] = restored
            check[partition + "_abs_error"] = np.abs(restored - national.to_numpy())
    return pd.concat(tables, ignore_index=True), check.rename_axis(
        "feature"
    ).reset_index()


def draw(table):
    info = table.drop_duplicates("group").set_index("group")
    matrix = table.pivot(index="feature", columns="group", values="share_pct")[
        info.index
    ]
    labels = [
        f"{g}{'†' if row.small_group else ''}\n({row.cities})"
        for g, row in info.iterrows()
    ]
    colors = LinearSegmentedColormap.from_list(
        "bluegreen", ["#fbfbf6", "#d4ece5", "#76beb6", "#287b8c", "#153458"]
    )
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
            "pdf.fonttype": 42,
            "font.size": 10,
        }
    )
    fig = plt.figure(figsize=(9.0, 9.4))
    fig.text(
        0.055,
        0.96,
        "Relative feature importance by region and city type",
        fontsize=17,
        weight="bold",
        color="#17374f",
    )
    fig.text(
        0.055,
        0.932,
        "Out-of-fold TreeSHAP contributions to SEPCR classification, 2008–2022",
        fontsize=11,
        color="#345368",
    )
    ax = fig.add_axes([0.088, 0.142, 0.885, 0.675])
    high = 2 * np.ceil(matrix.to_numpy().max() / 2)
    image = ax.imshow(matrix.to_numpy(), cmap=colors, vmin=0, vmax=high, aspect="auto")
    ax.set_xticks(range(len(labels)), labels)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(matrix)), matrix.index)
    ax.tick_params(length=0, pad=5, colors="#16344b")
    for spine in ax.spines.values():
        spine.set_visible(False)
    for i, j in np.ndindex(matrix.shape):
        val = matrix.iat[i, j]
        ax.text(
            j,
            i,
            f"{val:.1f}",
            va="center",
            ha="center",
            color="#ffffff" if val > 0.64 * high else "#123148",
            fontsize=9.6,
        )
    for i in range(1, len(matrix.columns)):
        ax.axvline(i - 0.5, color="white", lw=3.0 if i in (1, 5) else 0.4)
    for i in range(1, len(matrix)):
        ax.axhline(i - 0.5, color="white", lw=2.2 if i in (5, 10, 15, 21) else 0.4)
    for start, stop, section in [
        (0, 1, "China"),
        (1, 5, "Region"),
        (5, 12, "City type"),
    ]:
        ax.text(
            (start + stop) / 24,
            1.076,
            section,
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            weight="bold",
            fontsize=11.5,
            color="#17374f",
        )
        ax.plot(
            [start / 12 + 0.005, stop / 12 - 0.005],
            [1.066] * 2,
            transform=ax.transAxes,
            clip_on=False,
            color="#568692",
            lw=1.1,
        )
    fig.text(0.055, 0.104, "Share of total mean absolute TreeSHAP (%)", fontsize=10.6)
    bar = fig.colorbar(
        image,
        cax=fig.add_axes([0.44, 0.106, 0.53, 0.012]),
        orientation="horizontal",
        ticks=np.arange(0, high + 1, 2),
    )
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=2, labelsize=9)
    fig.text(
        0.055,
        0.057,
        "Each column sums to 100% before rounding. Parentheses give city counts.",
        color="#345368",
    )
    fig.text(
        0.055,
        0.034,
        "† Fewer than 15 cities. These estimates are descriptive only. "
        "All groups use the same national models.",
        color="#345368",
    )
    for suffix in ("pdf", "png"):
        fig.savefig(OUT / f"subgroup_shares.{suffix}", dpi=320)
    plt.close(fig)


def main():
    table, checks = summarize(*load())
    OUT.mkdir(exist_ok=True, parents=True)
    table.to_csv(OUT / "subgroup_shares.csv", index=False, encoding="utf-8-sig")
    checks.to_csv(OUT / "reconciliation.csv", index=False, encoding="utf-8-sig")
    draw(table)
    print(
        "National OOF SHAP reconciled with 4 regions and 7 city types; no separate model fits."
    )


if __name__ == "__main__":
    main()
