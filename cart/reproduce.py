from math import comb
from pathlib import Path
from tempfile import TemporaryDirectory
import shutil

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(1, str(ROOT.parent))
from sepcr_labels import read_panel

DATA = ROOT / "data"
REGIONS = {
    "East": [11, 12, 13, 31, 32, 33, 35, 37, 44, 46],
    "Central": [14, 34, 36, 41, 42, 43],
    "West": [15, 45, 50, 51, 52, 53, 54, 61, 62, 63, 64, 65],
    "Northeast": [21, 22, 23],
}
GROUPS = [103, 14, 51, 58, 10, 34, 4]
YEARS = range(2008, 2023)


def roster():

    names = pd.read_excel(DATA / "roster_273.xlsx", usecols=[0, 1, 2])
    names.columns = ["id", "group", "city"]
    names["Cluster_confirmed"] = pd.Series(pd.NA, index=names.index, dtype="Int64")
    note = pd.read_csv(DATA / "roster_addendum.csv")
    if len(names) != 273 or note.id.tolist() != [130400]:
        raise ValueError("Check original roster and Handan addendum.")
    names = pd.concat([names, note], ignore_index=True)
    names = names.sort_values(["group", "id"]).reset_index(drop=True)
    if not names.id.is_unique or names[["id", "group", "city"]].isna().any().any():
        raise ValueError("Expect unique non-missing city codes and complete roster.")
    if names.groupby("group").size().to_dict() != dict(enumerate(GROUPS, 1)):
        raise ValueError("Group counts do not match the archived list.")
    return names


def panel(names):
    cols = ["id", "city", "year", "y", "B1", "B2"]
    d = read_panel()[cols].copy()
    if len(d) != 4110 or d.isna().any().any() or d.duplicated(["id", "year"]).any():
        raise ValueError(
            "Require one complete record per city and year for these fields."
        )
    if set(d.id) != set(names.id) or set(d.year) != set(YEARS):
        raise ValueError("Check panel cities and years.")
    if not np.isfinite(d[["y", "B1", "B2"]]).all().all() or not d.B1.gt(0).all():
        raise ValueError("Check continuous SEPCR and sector shares.")
    lookup = d.id.map(names.set_index("id").city)
    if not d.city.str.removesuffix("市").eq(lookup.str.removesuffix("市")).all():
        raise ValueError("Inconsistent city name for at least one code.")
    return d


def matched_jaccard(original, candidate):

    a, b = np.asarray(original), np.asarray(candidate)
    if a.ndim != 1 or a.shape != b.shape or not len(a):
        raise ValueError("Need aligned, nonempty group vectors.")
    for g in np.unique(a):
        selected = a == g
        scores = []
        for h in np.unique(b):
            alt = b == h
            overlap = int((selected & alt).sum())
            scores.append(
                dict(
                    G=int(g),
                    original_n=int(selected.sum()),
                    best_group=int(h),
                    match_n=int(alt.sum()),
                    overlap_n=overlap,
                    jaccard=overlap / int((selected | alt).sum()),
                )
            )
        yield max(scores, key=lambda x: x["jaccard"])


def mergers(groups):

    records = []
    for limit in (2, 5, 10, 15, 20):

        def collapse(node):
            if isinstance(node, int):
                return [(node,)]
            both = collapse(node[0]) + collapse(node[1])
            if any(groups.isin(part).sum() < limit for part in both):
                return [sum(both, ())]
            return both

        parts = collapse((((1, 2), (3, 4)), ((5, 6), 7)))
        mapping = {g: h for h, part in enumerate(parts, 1) for g in part}
        new = groups.map(mapping)
        ari = adjusted_rand_score(groups, new)
        for match in matched_jaccard(groups, new):
            records.append(
                dict(
                    minimum=limit,
                    n=len(groups),
                    groups=len(parts),
                    merged=str(parts),
                    ARI=ari,
                    **match,
                )
            )
    return pd.DataFrame(records)


def isa_checks(names, d, cut):

    sub = names.loc[names.group <= 4, ["id", "group", "city"]].copy()
    sub.columns = ["id", "G", "name"]
    sub = sub.set_index("id")
    ratio = d.assign(ratio=d.B2 / d.B1).pivot(
        index="id", columns="year", values="ratio"
    )
    z = ratio.loc[sub.index, list(YEARS)]
    yrs = z.columns.to_numpy()
    w = yrs - 2007

    def score(weights):
        return z @ weights / weights.sum()

    sub["full"] = score(w)
    sub["left"] = sub.full.le(cut)
    sub["matches_original_split"] = sub.left.eq(sub.G.isin([1, 2]))
    sub["equal"] = z.mean(axis=1)
    sub["early"] = score(np.where(yrs <= 2015, w, 0))
    sub["late"] = score(np.where(yrs >= 2016, yrs - 2015, 0))
    sub["change_if_equal"] = sub.left.ne(sub.equal.le(cut))
    sub["change_between_periods"] = sub.early.le(cut).ne(sub.late.le(cut))
    sub["crossing_count"] = 0
    rows = []
    for t in yrs:
        cross = score(w * (yrs != t)).le(cut).ne(sub.left)
        sub["crossing_count"] += cross.astype(int)
        rows.append(
            dict(
                omitted_year=t,
                n=len(z),
                crossings=int(cross.sum()),
                same_side=int((~cross).sum()),
                agreement=1 - cross.mean(),
            )
        )
    return pd.DataFrame(rows), sub.reset_index()


def coverage(n, k, sample):

    rows = [
        dict(
            n_test=sample,
            number_of_four_cities=j,
            probability=comb(k, j) * comb(n - k, sample - j) / comb(n, sample),
        )
        for j in range(k + 1)
    ]
    probs = pd.DataFrame(rows)
    np.testing.assert_allclose(probs.probability.sum(), 1, atol=1e-14, rtol=0)
    return probs


def audit_printed_tree(fig):


    count = {k: list(map(int, row.counts.split())) for k, row in fig.iterrows()}
    leaves = np.array([count["1/2"]] + [count[str(i)] for i in range(2, 8)])
    leaves[0] -= leaves[1]
    if np.any(leaves < 0) or leaves.sum(axis=1).tolist() != GROUPS:
        raise ValueError("Conditional leaf counts are incompatible with the roster.")
    rows = []
    for key, row in fig.iterrows():
        ids = np.array([int(i) - 1 for i in key.split("/")])
        implied = leaves[ids].sum(axis=0)
        n = int(implied.sum())
        if row.printed_n != n:
            raise ValueError(f"Printed node size disagrees with roster at {key}.")
        gini = 1 - np.square(implied / n).sum()
        rows.append(
            dict(
                descendant_groups=key,
                roster_n=n,
                printed_counts=str(count[key]),
                printed_count_sum=sum(count[key]),
                printed_gini=row.gini,
                counts_implied_by_tree=str(implied.tolist()),
                gini_from_implied_counts=gini,
                check_counts=count[key] != implied.tolist(),
                check_gini=round(gini, 3) != row.gini,
            )
        )
    return pd.DataFrame(rows)


def fit(d, names):

    x = pd.get_dummies(d[names].astype(str), drop_first=True, dtype=float)
    design = np.column_stack([np.ones(len(x)), x.to_numpy()])
    y = d.sepcr.to_numpy()
    n, p = design.shape
    if n <= p or np.linalg.matrix_rank(design) != p or np.var(y) == 0:
        raise ValueError(
            "Check rank, residual degrees of freedom or outcome variation."
        )
    resid = y - design @ np.linalg.lstsq(design, y, rcond=None)[0]

    within = (d.sepcr - d.groupby("region").sepcr.transform("mean")).to_numpy()
    if "group" in names:
        z = pd.get_dummies(d.group, drop_first=True, dtype=float)
        z = (z - z.groupby(d.region).transform("mean")).to_numpy()
        within = within - z @ (np.linalg.pinv(z) @ within)
    np.testing.assert_allclose(resid, within, rtol=0, atol=1e-11)
    r2 = 1 - resid.dot(resid) / np.square(y - y.mean()).sum()
    return r2, 1 - (1 - r2) * (n - 1) / (n - p)


def region_analysis(names, panel_data):
    means = panel_data.groupby("id").y.mean().rename("sepcr")
    d = (
        names[["id", "group"]]
        .join(means, on="id", validate="one_to_one")
        .sort_values("id")
    )
    lookup = {code: name for name, codes in REGIONS.items() for code in codes}
    d["region"] = (d.id // 10000).map(lookup)
    if d.groupby("region").size().to_dict() != dict(zip(REGIONS, [85, 79, 77, 33])):
        raise ValueError("Check region mapping or roster.")
    rows = []
    for region in [*REGIONS, "All"]:
        s = d if region == "All" else d[d.region.eq(region)]
        for group in ["All", *range(1, 8)]:
            m = s if group == "All" else s[s.group.eq(group)]
            rows.append([region, group, len(m), m.sepcr.mean(), m.sepcr.std()])
    cross = pd.DataFrame(rows, columns=["region", "group", "cities", "mean", "sd"])
    rows = []
    large = d[d.groupby("group").id.transform("size") >= 15]
    for label, sample in [("Full", d), ("Groups with at least 15 cities", large)]:
        r0, q0 = fit(sample, ["region"])
        r1, q1 = fit(sample, ["region", "group"])
        rows.append(
            [label, len(sample), sample.group.nunique(), r0, r1, q0, q1, q1 - q0]
        )
    cols = [
        "sample",
        "n",
        "types",
        "R2_region",
        "R2_region_type",
        "adj_R2_region",
        "adj_R2_region_type",
        "delta_adj_R2",
    ]
    return d[["id", "group", "sepcr"]], cross, pd.DataFrame(rows, columns=cols)


def reproduce():
    names = roster()
    d = panel(names)
    fig = pd.read_csv(DATA / "fig14_printed.csv", index_col=0)
    checks, details = isa_checks(names, d, fig.loc["1/2/3/4", "threshold"])
    city, regions, fits = region_analysis(names, d)
    exported = names.copy()
    exported.insert(3, "zero", names.group - 1)
    exported.columns = [
        "地区代码",
        "图14组别",
        "城市名称",
        "分组序号从0开始",
        "Cluster_仅邯郸已确认",
    ]
    return {
        "City_groups_274": exported,
        "01_fixed_mergers": mergers(names.group),
        "02_ISA_delete_one_year": checks,
        "03_ISA_city_details": details,
        "04_test_sample_coverage": coverage(
            len(names), int(names.group.eq(7).sum()), 83
        ),
        "05_Fig14_arithmetic_only": audit_printed_tree(fig),
        "city_means": city,
        "region_type_means": regions,
        "incremental_fit": fits,
    }


def main():
    tables = reproduce()
    out = ROOT / "outputs"
    with TemporaryDirectory(dir=ROOT) as temp:
        for name, table in tables.items():
            f = Path(temp) / (name + ".csv")
            table.to_csv(f, index=False, encoding="utf-8-sig")
            actual = pd.read_csv(f, float_precision="round_trip")
            reference = pd.read_csv(
                ROOT / "reference" / f.name, float_precision="round_trip"
            )

            tol = 5.1e-11 if name in {"region_type_means", "incremental_fit"} else 1e-12
            pd.testing.assert_frame_equal(
                actual, reference, check_exact=False, rtol=0, atol=tol
            )
        out.mkdir(exist_ok=True)
        for f in Path(temp).glob("*.csv"):
            shutil.copyfile(f, out / f.name)
    print(f"CART fixed roster: {len(tables)} reference tables verified. No tree refit.")
    print(tables["incremental_fit"].to_string(index=False))


if __name__ == "__main__":
    main()
