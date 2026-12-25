from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent
REF = ROOT / "reference"
ARCHIVE = {
    "SBM": "SBM",
    "Exclude four municipalities": "b",
    "1 to 4": "c",
    "2011-2022": "e",
}
FITTED = {"a": "end2021_Jenks", "d": "ddf_Jenks"}


def archived_ranks():
    x = pd.read_csv(REF / "history/plot_shares.csv", index_col="Feature")
    if (
        x.shape != (26, 4)
        or list(x) != list(ARCHIVE)
        or not x.nunique().eq(26).all()
        or not x.index.is_unique
    ):
        raise ValueError("Check Fig. 8 and the three transcribed series.")
    np.testing.assert_allclose(x.sum(), 1, rtol=0, atol=1e-5)
    orders = x.rank(ascending=False).astype(int).rename(columns=ARCHIVE)
    baseline = pd.read_csv(REF / "fig8_order.csv").set_index("feature")
    np.testing.assert_array_equal(baseline.loc[orders.index, "rank"], orders.SBM)
    return orders


def summarise(orders):
    rows = []
    for name, rank in orders.items():
        if sorted(rank) != list(range(1, 27)):
            raise ValueError(f"Invalid order for {name}")
        delta = int(((rank - orders.SBM) ** 2).sum())
        rho = spearmanr(orders.SBM, rank).statistic
        np.testing.assert_allclose(
            rho, 1 - 6 * delta / (26 * (26**2 - 1)), atol=1e-12, rtol=0
        )
        rows.append(
            dict(
                spec=name,
                source=FITTED.get(name, "archived_shares"),
                rho_vs_figure8=rho,
                sum_d2=delta,
                top5_overlap=int(((rank <= 5) & (orders.SBM <= 5)).sum()) / 5,
                B4=rank["B4"],
                A1=rank["A1"],
                E3=rank["E3"],
            )
        )
    return pd.DataFrame(rows)


def tables(root):
    archive = archived_ranks()
    orders = archive.copy()
    scores = pd.read_csv(root / "results/importance.csv", float_precision="round_trip")
    for letter, model in FITTED.items():
        fit = scores.loc[scores.model == model].set_index(
            "feature", verify_integrity=True
        )
        if set(fit.index) != set(orders.index) or not np.isfinite(fit.mean_abs).all():
            raise ValueError(f"Invalid feature set for {model}")
        ranks = fit.mean_abs.rank(ascending=False)
        np.testing.assert_array_equal(ranks, fit["rank"])
        orders[letter] = ranks.astype(int)
    orders = orders[["SBM", "a", "b", "c", "d", "e"]].sort_index().reset_index()
    expected = pd.read_csv(REF / "history/appendix_ranks.csv")
    pd.testing.assert_frame_equal(orders, expected, check_exact=True)
    return {
        "history/plot_only.csv": summarise(archive),
        "results/Table_D1_ranks.csv": orders,
        "results/Table_D1.csv": summarise(orders.set_index("Feature")),
    }


def audit(root=ROOT / "outputs"):
    reports = tables(root)
    for name, frame in reports.items():
        dest = root / name
        dest.parent.mkdir(exist_ok=True, parents=True)
        frame.to_csv(dest, index=False)
    print("D1: five specifications compared with the printed Fig. 8 ranking.")
    print(reports["results/Table_D1.csv"].round(4).to_string(index=False))


if __name__ == "__main__":
    audit()
