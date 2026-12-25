import argparse
import json
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

KEY = ["id", "year"]


def natural_breaks(x, k=5):

    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError("连续得分必须为有限值。")
    u, w = np.unique(x, return_counts=True)
    m = len(u)
    if m < k:
        raise ValueError("不同取值的个数不足以分组。")

    def prefix(a):
        return np.r_[0.0, np.cumsum(a, dtype=float)]

    n, s, q = prefix(w), prefix(w * u), prefix(w * u * u)
    loss = np.full(m + 1, np.inf)
    loss[0] = 0.0
    prev = np.zeros((k + 1, m + 1), dtype=int)
    for r in range(1, k + 1):
        next_loss = np.full_like(loss, np.inf)
        for end in range(r, m + 1):
            starts = slice(r - 1, end)
            sse = (q[end] - q[starts]) - (s[end] - s[starts]) ** 2 / (
                n[end] - n[starts]
            )
            costs = loss[starts] + sse
            best = int(np.argmin(costs))
            prev[r, end] = best + r - 1
            next_loss[end] = costs[best]
        loss = next_loss
    end, cuts = m, []
    for r in range(k, 1, -1):
        end = prev[r, end]
        cuts.append(u[end - 1])
    return np.array(cuts[::-1])


def check(ok, message):
    if not ok:
        raise ValueError(message)


def level(x):
    cuts = natural_breaks(x)

    return cuts, 1 + (np.asarray(x)[:, None] > cuts).sum(axis=1)


def main_panel(content):
    data = pd.read_excel(
        BytesIO(content),
        sheet_name="Sheet1",
        engine="openpyxl",
        usecols=["id", "year", "city", "y"],
    )
    check(
        len(data) == 4110
        and data.id.nunique() == 274
        and not data.duplicated(KEY).any()
        and set(data.year) == set(range(2008, 2023)),
        "城市年份面板不完整。",
    )
    check(data.y.between(0, 1).all(), "连续得分越界。")
    cuts, labels = level(data.y)
    np.testing.assert_array_equal(
        cuts,
        [0.337950497229526, 0.424677525642546, 0.514852711446325, 0.653464605746666],
        err_msg="Jenks 断点变化",
    )
    data["jenks_class"] = labels
    sizes = np.bincount(labels)[1:].tolist()
    check(sizes == [634, 1533, 1158, 628, 157], "各等级样本数不符。")
    print(f"Super-SBM / Jenks   {cuts.tolist()}   {sizes}")
    return data, cuts


def verify_bundle(fetch, data, cuts):
    def read(name):
        return pd.read_csv(
            BytesIO(fetch(name)),
            float_precision="round_trip",
            compression="gzip" if name.endswith(".gz") else None,
        )

    detail = read("efficiency/outputs/detail.csv")
    panel = data[KEY + ["city", "y", "jenks_class"]].merge(
        detail[["year", "city", "SEPCR"]],
        on=["year", "city"],
        validate="one_to_one",
        how="left",
        sort=False,
    )
    np.testing.assert_array_equal(panel[KEY], data[KEY])
    ddf_cuts, ddf_labels = level(panel.SEPCR)
    panel["DDF_class"] = ddf_labels
    sizes = np.bincount(ddf_labels)[1:].tolist()
    check(sizes == [689, 1038, 953, 892, 538], "DDF 各级样本数不符。")
    print(f"DDF / Jenks         {ddf_cuts.tolist()}   {sizes}")
    rules = {"SBM": cuts, "DDF": ddf_cuts}
    index = pd.MultiIndex.from_frame(panel[KEY])
    verified = []

    def rows(title, t, col, target="SBM", extra=(), n=4110):
        check(len(t) == n and not t.empty, f"{title} 行数错误。")
        if set(KEY) <= set(t):
            pos = index.get_indexer(pd.MultiIndex.from_frame(t[KEY]))
        else:
            pos = t.excel_row.to_numpy() - 2
        check(((pos >= 0) & (pos < len(panel))).all(), f"{title} 城市或行号无法匹配。")
        for row in ("row", "excel_row"):
            if row in t:
                np.testing.assert_array_equal(t[row], pos + 2, err_msg=title)
        units = t[list(extra)].copy()
        units["pos"] = pos
        check(not units.duplicated().any(), f"{title} 发现重复观测。")
        truth = panel.jenks_class.to_numpy()[pos]
        alt = ddf_labels[pos]
        if isinstance(target, str):
            check(target in rules, "未知测度。")
            expected = truth if target == "SBM" else alt
        else:
            check(target.isin(rules).all(), "未知测度。")
            expected = np.where(target.to_numpy() == "SBM", truth, alt)
        np.testing.assert_array_equal(t[col], expected, err_msg=title)
        verified.append((title, len(t)))

    def check_cuts(t, names, tag):
        check(not t.empty, "断点表不能为空。")
        for col in names:
            check(col in t, "缺少分级断点。")
        for _, r in t.iterrows():
            np.testing.assert_array_equal(r[names].to_numpy(dtype=float), rules[tag(r)])

    cutnames = [f"cut_{i}" for i in range(1, 5)]
    rows("核查表", read("audit/outputs/jenks_classes.csv"), "jenks_class")
    stored_limits = read("audit/outputs/jenks_breaks.csv")
    np.testing.assert_array_equal(
        stored_limits.upper_inclusive.to_numpy(), np.r_[cuts, 1.0]
    )
    np.testing.assert_array_equal(stored_limits.n, np.bincount(panel.jenks_class)[1:])
    for folder in ["outputs", "reference"]:
        dist = read("grouped/" + folder + "/ale/classes.csv")
        np.testing.assert_array_equal(dist.upper.to_numpy(), np.r_[cuts, 1.0])
        np.testing.assert_array_equal(dist.n, stored_limits.n)
        np.testing.assert_array_equal(
            json.loads(fetch("grouped/" + folder + "/design.json"))["jenks_bounds"],
            cuts,
        )
        with np.load(
            BytesIO(
                fetch(
                    "holdout/"
                    + folder
                    + ("/results" if folder == "outputs" else "")
                    + "/TreeSHAP.npz"
                )
            ),
            allow_pickle=False,
        ) as datafile:
            rows(
                "随机留出 SHAP " + folder,
                pd.DataFrame({k: datafile[k] for k in ("excel_row", "y")}),
                "y",
                n=1233,
            )
    with np.load(
        BytesIO(fetch("grouped/outputs/ale/oof.npz")), allow_pickle=False
    ) as datafile:
        rows(
            "折外 SHAP 矩阵",
            pd.DataFrame({k: datafile[k] for k in ("id", "year", "classes")}),
            "classes",
        )
    rows("城市五折", read("grouped/outputs/labels.csv"), "Jenks5")
    rows("折外 SHAP", read("grouped/outputs/ale/oof_predictions.csv"), "Jenks5")
    rows(
        "B1 / B2",
        read("grouped/outputs/Jenks/oof_probabilities.csv"),
        "actual",
        extra=("model",),
        n=3 * 4110,
    )
    rows(
        "分组及时间对照",
        read("grouped/outputs/benchmark_predictions.csv.gz"),
        "actual",
        extra=("design", "model"),
        n=9 * (4110 + 822),
    )
    rows("随机留出全部样本", read("holdout/outputs/results/sample.csv"), "Jenks_class")
    rows(
        "随机留出测试集",
        read("holdout/outputs/results/test_predictions.csv"),
        "Jenks_class",
        n=1233,
    )
    rows("面板划分", read("panel/outputs/audit/test_membership.csv"), "jenks_class")
    for run, size in {
        "fixed": 7 * (4110 + 822 * 2 + 1233),
        "rf_script": (4110 + 822 * 2 + 1233),
        "nested": 6 * (4110 + 822),
        "selection": 4110 + 822,
        "all27": 6 * (4110 + 822),
    }.items():
        t = read(f"panel/outputs/results/{run}_predictions.csv")
        rows(run, t, "true", extra=("design", "model"), n=size)
    for path, sbm, ddf in [
        ("validation/outputs/labels.csv", "label_SBM", "label_DDF"),
        ("efficiency/outputs/results/keys.csv", "SBM_class", "DDF_class"),
    ]:
        t = read(path)
        rows(path + " SBM", t, sbm)
        rows(path + " DDF", t, ddf, "DDF")
        ref = panel.set_index(KEY).loc[pd.MultiIndex.from_frame(t[KEY])]
        np.testing.assert_allclose(
            t[["SBM", "DDF"]], ref[["y", "SEPCR"]], rtol=0, atol=1e-14
        )
    t = read("efficiency/outputs/results/predictions_Jenks.csv")
    rows("配对五折", t, "true", t.index_type, ("index_type",), 8220)
    for run, count in [("random", 1233), ("fix", 4110)]:
        t = read(f"validation/outputs/{run}/predictions.csv.gz").rename(
            columns={"citykey": "id"}
        )
        rows("六模型 " + run, t, "true", t.tag, ("tag", "model"), count * 12)
    check_cuts(read("validation/outputs/cutoffs.csv"), cutnames, lambda r: r.measure)
    check_cuts(
        read("panel/outputs/audit/global_jenks_cutpoints.csv"),
        cutnames,
        lambda r: "SBM",
    )
    check_cuts(read("grouped/outputs/benchmark_folds.csv"), cutnames, lambda r: "SBM")
    check_cuts(
        read("curves/outputs/fits.csv"),
        cutnames,
        lambda r: "DDF" if r.spec == "d" else "SBM",
    )
    check_cuts(
        read("efficiency/outputs/results/folds.csv"),
        [f"cut{i}" for i in range(1, 5)],
        lambda r: r.target,
    )
    for path in (
        "temporal/fit.json",
        "holdout/outputs/results/fit.json",
        "holdout/reference/fit.json",
    ):
        np.testing.assert_array_equal(json.loads(fetch(path))["cutoffs"], cuts)
    with np.load(
        BytesIO(fetch("sensitivity/outputs/seeds/oof.npz")), allow_pickle=False
    ) as f:
        rows(
            "变量与种子敏感性",
            pd.DataFrame({k: f[k] for k in ["id", "year", "jenks_class"]}),
            "jenks_class",
        )
        check(f["probability"].shape == (25, 4110, 5), "敏感性分析的观测维度错误。")
    s = read("sensitivity/outputs/continuous/class_check.csv")
    np.testing.assert_array_equal(s["count"], np.bincount(panel.jenks_class)[1:])
    np.testing.assert_array_equal(s["max"].to_numpy()[:-1], cuts)
    for name, n in verified:
        print(f"  {name}  {n:,} / {n:,}")
    print(
        f"共核对 {len(verified)} 组、{sum(n for _, n in verified):,} 条等级记录，包含跨模型重复观测。"
    )


def inspect(fetch, original, full):
    data, cuts = main_panel(fetch("data/source.xlsx"))
    if original is not None:
        raw = pd.read_excel(original, sheet_name="Sheet1")
        fields = [c for c in data.columns if c != "jenks_class"]
        pd.testing.assert_frame_equal(
            data[fields], raw[fields], check_exact=True, check_dtype=False
        )
        print("连续得分及城市年份均和输入原表一致。")
    if full:
        verify_bundle(fetch, data, cuts)
    print("Jenks 核对通过。")


def main():
    parser = argparse.ArgumentParser(description='独立复核工作簿或完整代码库的 Jenks 五级标签。仅需 numpy、pandas、openpyxl。')
    parser.add_argument(
        "source",
        type=Path,
        nargs="?",
        default=Path(__file__).resolve().parent,
        help="代码库根目录、分发 ZIP 或原始工作簿 source.xlsx",
    )
    parser.add_argument(
        "--original", type=Path, help="可选原表，仅比对连续得分、城市年份和预测变量"
    )
    parser.add_argument(
        "--outputs", action="store_true", help="另核对完整重训后各模块的逐行输出。"
    )
    args = parser.parse_args()
    path = args.source
    if path.is_file() and path.suffix.lower() == ".zip":
        with ZipFile(path) as archive:
            hits = [
                n
                for n in archive.namelist()
                if n == "data/source.xlsx" or n.endswith("/data/source.xlsx")
            ]
            check(len(hits) == 1, "压缩包须包含唯一的 data/source.xlsx。")
            prefix = hits[0][: -len("data/source.xlsx")]
            inspect(
                lambda name: archive.read(prefix + name), args.original, args.outputs
            )
    elif path.is_file() and path.suffix.lower() == ".xlsx":
        if args.outputs:
            parser.error("--outputs 需要完整的代码库目录或压缩包。")
        inspect(lambda _: path.read_bytes(), args.original, False)
    else:
        for folder in ("SEPCR_Jenks", "SEPCR"):
            if (path / folder / "data/source.xlsx").is_file():
                path = path / folder
                break
        inspect(lambda name: (path / name).read_bytes(), args.original, args.outputs)


if __name__ == "__main__":
    main()
