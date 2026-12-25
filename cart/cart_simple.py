import argparse
import os
from pathlib import Path


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, plot_tree
from threadpoolctl import threadpool_limits

FEATURES = ["ISA", "PGDP", "ECI", "NHWTC"]
ALIASES = {
    "地区代码": "id",
    "城市代码": "id",
    "年份": "year",
    "产业结构高级化": "ISA",
    "人均地区生产总值(元)": "PGDP",
    "能源消费强度": "ECI",
    "生活垃圾-无害化处理能力_吨/日": "NHWTC",
}
OUTPUT = Path(__file__).resolve().parent / "outputs" / "cart_simple"


def load(file):
    d = pd.read_csv(file) if file.suffix.lower() == ".csv" else pd.read_excel(file)
    d.columns = d.columns.map(lambda c: str(c).strip())
    d = d.rename(columns=ALIASES)
    if not d.columns.is_unique or not {"id", *FEATURES}.issubset(d):
        raise ValueError("Supply unique columns id, ISA, PGDP, ECI and NHWTC.")
    d["id"] = pd.to_numeric(d.id, errors="raise")
    d[FEATURES] = d[FEATURES].apply(pd.to_numeric)
    if (
        d.id.nunique() != 274
        or not np.isfinite(d[["id", *FEATURES]]).all().all()
        or (d.id % 1 != 0).any()
    ):
        raise ValueError(
            "Require 274 cities and complete finite classification variables."
        )
    y = None
    if "Cluster" in d and d.Cluster.notna().any():
        labels = d.Cluster.astype("string").str.strip()
        if labels.isna().any() or labels.eq("").any() or labels.nunique() != 5:
            raise ValueError(
                "Provide all five original cluster labels or omit Cluster entirely."
            )
        if labels.groupby(d.id).nunique().max() != 1:
            raise ValueError("Each city must have one initial cluster.")
        y = labels.groupby(d.id).first().sort_index().to_numpy(dtype=str)
    if len(d) == 274:
        x = d.set_index("id")[FEATURES].sort_index()
    else:
        if (
            "year" not in d
            or len(d) != 4110
            or set(d.year) != set(range(2008, 2023))
            or d.duplicated(["id", "year"]).any()
        ):
            raise ValueError(
                "Use weighted data or one row per city and year for 2008-2022."
            )

        x = (
            d[FEATURES].mul(d.year - 2007, axis=0).groupby(d.id).sum().sort_index()
            / 120
        )
    return x, y


def fit(x, labels, out, holdout=False):
    idx = np.arange(len(x))
    train, test = (
        train_test_split(idx, test_size=0.30, random_state=66)
        if holdout
        else (idx, idx[:0])
    )
    source = "provided" if labels is not None else "kmeans"

    if labels is None:
        z = StandardScaler().fit(x.iloc[train]).transform(x)
        if len(np.unique(z[train], axis=0)) < 5:
            raise ValueError("Five clusters require five distinct training vectors.")
        with threadpool_limits(limits=1):
            km = KMeans(n_clusters=5, n_init=50, random_state=66).fit(z[train])
            labels = km.predict(z)
    model = DecisionTreeClassifier(
        criterion="gini",
        max_depth=3,
        min_samples_split=2,
        min_samples_leaf=2,
        random_state=66,
        ccp_alpha=0.0,
    )
    model.fit(x.iloc[train], labels[train])
    leaf, pred = model.apply(x), model.predict(x)

    types = np.unique(leaf, return_inverse=True)[1] + 1
    name = "holdout" if holdout else "full"
    folder = out / source / name
    folder.mkdir(parents=True, exist_ok=True)
    records = x.assign(
        sample=np.where(np.isin(idx, test), "test", "fit"),
        Cluster=labels,
        predicted_cluster=pred,
        node=leaf,
        city_type=types,
    )
    records.to_csv(folder / "cities.csv", encoding="utf-8-sig")
    rows = []
    for group, part in records.groupby("city_type"):
        trained = part[part["sample"] == "fit"]
        node = int(part.node.iloc[0])
        counts = trained.Cluster.value_counts()
        rows.append(
            dict(
                city_type=group,
                node=node,
                fit_n=len(trained),
                test_n=len(part) - len(trained),
                gini=model.tree_.impurity[node],
                predicted_cluster=part.predicted_cluster.iloc[0],
                **{f"cluster_{c}_n": counts.get(c, 0) for c in np.unique(labels)},
            )
        )
    pd.DataFrame(rows).to_csv(folder / "leaves.csv", index=False)
    score = np.mean(labels[test] == pred[test]) if holdout else None
    pd.DataFrame(
        [
            dict(
                tree=name,
                labels=source,
                fit_n=len(train),
                test_n=len(test),
                leaves=len(rows),
                test_label_agreement=score,
            )
        ]
    ).to_csv(folder / "summary.csv", index=False)
    fig, ax = plt.subplots(figsize=(19, 9))
    plot_tree(
        model,
        ax=ax,
        feature_names=FEATURES,
        class_names=list(map(str, model.classes_)),
        node_ids=True,
        filled=True,
        rounded=True,
        precision=5,
    )
    ax.set_title(f"CART | {name} | {source} | {len(train)} fitting cities")
    fig.savefig(folder / "tree.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"{name}: {source}, {len(train)} fit, {len(test)} test, {len(rows)} leaves")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='274 城 CART 分类。默认使用全部城市，另加 --holdout 可输出独立的留出结果。\n\n运行示例  python cart_simple.py 分类结果4.xlsx\n截面提供 id、ISA、PGDP、ECI、NHWTC。若使用年度面板，另提供 year。\n有初始五类 Cluster 时直接使用，整列为空或不存在时重新聚类。\n依赖安装  python -m pip install numpy pandas openpyxl scikit-learn matplotlib threadpoolctl\n')
    parser.add_argument("file", type=Path, nargs="?", default=Path("分类结果4.xlsx"))
    parser.add_argument("--holdout", action="store_true")
    args = parser.parse_args()
    if not args.file.is_file():
        parser.error(
            "请提供包含四项分类指标的 XLSX 或 CSV 路径。默认读取当前目录的分类结果4.xlsx。"
        )
    X, y = load(args.file)
    fit(X, y, OUTPUT)
    if args.holdout:
        fit(X, y, OUTPUT, holdout=True)
