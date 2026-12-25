from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "outputs"


def partitions(groups):


    def collapse(node, minimum):
        if isinstance(node, int):
            return [(node,)]
        children = collapse(node[0], minimum) + collapse(node[1], minimum)
        if any(groups.isin(branch).sum() < minimum for branch in children):
            return [sum(children, ())]
        return children

    rows = []
    for minimum in (2, 5, 10, 15, 20):
        parts = collapse((((1, 2), (3, 4)), ((5, 6), 7)), minimum)
        merged = groups.map({g: i for i, part in enumerate(parts) for g in part})
        sizes = merged.value_counts().sort_index()
        rows.append(
            [
                minimum,
                len(parts),
                " / ".join(map(str, sizes)),
                adjusted_rand_score(groups, merged),
            ]
        )
    return pd.DataFrame(
        rows, columns=["Minimum", "Group count", "City counts", "Adjusted Rand index"]
    )


def omissions(groups):
    with np.load(ROOT.parent / "grouped/outputs/ale/oof.npz", allow_pickle=False) as a:
        keys = pd.DataFrame({k: a[k] for k in ("id", "year", "fold")})
        shap = a["shap"]
        if (
            shap.shape != (4110, 5, 26)
            or not np.isfinite(shap).all()
            or len(keys) != 4110
            or len(set(a["features"])) != 26
            or set(keys.id) != set(groups.index)
            or set(keys.year) != set(range(2008, 2023))
            or keys.duplicated(["id", "year"]).any()
            or set(keys.fold) != set(range(1, 6))
            or not keys.groupby("id").fold.nunique().eq(1).all()
        ):
            raise ValueError(
                "Check the grouped out-of-fold TreeSHAP archive and city IDs."
            )
        values = pd.DataFrame(np.abs(shap).mean(axis=1), columns=a["features"])
    summary, details = [], []
    for group in (2, 5, 7):
        cities = groups[groups == group].index
        selected = keys.id.isin(cities)
        full = values.loc[selected].mean()
        shares = 100 * full / full.sum()
        removed = {}
        for city in cities:
            keep = selected & keys.id.ne(city)
            score = values.loc[keep].mean()
            removed[city] = 100 * score / score.sum()
        after = pd.DataFrame(removed).T
        delta = (after - shares).abs()
        np.testing.assert_allclose(after.sum(axis=1), 100, rtol=0, atol=1e-10)
        i, j = np.unravel_index(delta.to_numpy().argmax(), delta.shape)
        summary.append(
            [group, len(cities), delta.iat[i, j], cities[i], delta.columns[j]]
        )
        for f in values.columns:
            for city in cities:
                details.append(
                    [group, city, f, shares[f], after.loc[city, f], delta.loc[city, f]]
                )
    return (
        pd.DataFrame(
            summary,
            columns=[
                "Group",
                "N",
                "Max absolute change (pp)",
                "Omitted city ID",
                "Feature",
            ],
        ),
        pd.DataFrame(
            details,
            columns=[
                "Group",
                "Omitted city ID",
                "Feature",
                "Full share (%)",
                "Omitted share (%)",
                "Absolute change (pp)",
            ],
        ),
    )


def main():
    groups = (
        pd.read_csv(DATA / "City_groups_274.csv")
        .set_index("地区代码")["图14组别"]
        .sort_index()
    )
    sizes = dict(enumerate([103, 14, 51, 58, 10, 34, 4], 1))
    if (
        len(groups) != 274
        or not groups.index.is_unique
        or groups.value_counts().to_dict() != sizes
    ):
        raise ValueError("Check the fixed Fig. 14 roster.")
    summary, details = omissions(groups)
    tables = {
        "01_partition": partitions(groups),
        "02_city_omission": summary,
        "03_details": details,
        "04_archived_fig14_check": pd.read_csv(DATA / "05_Fig14_arithmetic_only.csv"),
    }
    for key, frame in tables.items():
        ref = pd.read_csv(ROOT / "reference7" / (key + ".csv"))
        pd.testing.assert_frame_equal(
            frame, ref, rtol=0, atol=1e-11, check_exact=False, obj=key
        )
    out = DATA / "reviewer7"
    out.mkdir(parents=True, exist_ok=True)
    for key, frame in tables.items():
        frame.to_csv(out / (key + ".csv"), index=False, encoding="utf-8-sig")

    nodes = tables["04_archived_fig14_check"].set_index("descendant_groups")
    leaves = pd.DataFrame(
        {
            "group": range(1, 8),
            "type": ["IUDC", "EREC", "GGIC", "SRPC", "ETCC", "IIDC", "FTM"],
            "n": [int(groups.eq(i).sum()) for i in range(1, 8)],
            "reported_gini": [nodes.at[str(i), "printed_gini"] for i in range(1, 8)],
        }
    )
    pd.testing.assert_frame_equal(
        leaves, pd.read_csv(ROOT / "reference7/Table_R7_1.csv"), check_exact=True
    )
    leaves.to_csv(out / "Table_R7_1.csv", index=False, float_format="%.3f")
    tables["01_partition"].to_csv(
        out / "Table_R7_2.csv", index=False, float_format="%.4f"
    )
    print(summary.to_string(index=False))
    print("Reviewer 1, Comment 7: four tables verified. No subgroup refitting.")


if __name__ == "__main__":
    main()
