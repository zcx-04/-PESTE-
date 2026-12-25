import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from measure import coordinate, five, read, save
from refit import (
    REFERENCE,
    F,
    MODEL,
    designs,
    write,
    classify,
    jenks_breaks,
    read_panel,
    performance,
    eligible,
)
from scipy.optimize import linprog
from scipy.special import softmax


def dual(root):

    d = pd.read_csv(root / "detail.csv", float_precision="round_trip")
    assert not d.duplicated(["year", "city"]).any()
    s = d[["year", "city"]].copy()
    for bad, eff in [("PM25", "PRE"), ("CO2", "CRE")]:
        for yr, g in d.groupby("year"):
            z = g[["K", "E", "L", "GDP", bad]].to_numpy()
            output = []
            for m in z:
                a, b, c, y, q = (z / m).T


                sol = linprog(
                    [1, 1, 1, -2],
                    A_ub=np.c_[-a, -b, -c, y + q],
                    b_ub=q,
                    method="highs-ipm",
                    options={
                        "ipm_optimality_tolerance": 1e-11,
                        "primal_feasibility_tolerance": 1e-9,
                        "dual_feasibility_tolerance": 1e-9,
                    },
                )
                if not sol.success:
                    raise ValueError(sol.message)
                output.append(-sol.fun)
            s.loc[g.index, eff] = output
    s["C"] = np.sqrt(
        (1.0 - abs(s.PRE - s.CRE)) * np.minimum(s.PRE, s.CRE) / np.maximum(s.PRE, s.CRE)
    )
    s["T"] = s[["PRE", "CRE"]].mean(axis=1)
    s["SEPCR"] = np.sqrt(s["C"] * s["T"])
    metrics = ["PRE", "CRE", "C", "T", "SEPCR"]
    err = (d[metrics] - s[metrics]).abs().max()
    assert err.max() < 1e-8
    print("Maximum abs. differences from duals,", 2 * len(d), "LPs")
    print(err.to_string())
    save(s, root / "dual_scores.csv")
    assert d.flag.eq(d.duplicated(["K", "E", "L", "GDP", "CO2"], keep=False)).all()
    assert (d.groupby("year").city.nunique() == 274).all()


def export_stata(base, features):

    d = pd.read_csv(base / "paper_2008_2022.csv", float_precision="round_trip")
    w = pd.read_excel(
        features, sheet_name="Sheet1", usecols=["id", "year", "city", "y"]
    ).rename(columns={"y": "SBM"})
    d = d.merge(
        w[["id", "year", "city", "SBM"]],
        on=["year", "city"],
        how="left",
        validate="one_to_one",
    )
    assert len(d) == 4110 and d.id.nunique() == 274 and d.id.notna().all()
    assert d.SBM.notna().all()
    keep = [
        "id",
        "year",
        "city",
        "PRE",
        "CRE",
        "C",
        "T",
        "SEPCR",
        "beta_p",
        "beta_c",
        "flag",
        "SBM",
        "K",
        "E",
        "L",
        "GDP",
        "CO2",
        "PM25",
    ]
    desc = {
        "id": "原特征表城市编码",
        "year": "年份",
        "city": "城市",
        "PRE": "DDF减污效率",
        "CRE": "DDF降碳效率",
        "C": "修正耦合度",
        "T": "等权综合水平",
        "SEPCR": "DDF减污降碳协同效率",
        "beta_p": "PM2.5方向性距离",
        "beta_c": "CO2方向性距离",
        "flag": "全期五项数据完全重复标记",
        "SBM": "原基准表连续SEPCR",
        "K": "固定资本存量",
        "E": "能源消耗总量，原表数值",
        "L": "从业人员数",
        "GDP": "实际GDP",
        "CO2": "CO2排放量",
        "PM25": "PM2.5浓度，沿用原表数值",
    }
    d = d[keep].sort_values(["id", "year"]).reset_index(drop=True)
    d.to_stata(
        base / "SEPCR_DDF_2008_2022.dta",
        write_index=False,
        version=118,
        time_stamp=datetime(2000, 1, 1),
        variable_labels=desc,
    )
    r = pd.read_stata(base / "SEPCR_DDF_2008_2022.dta")
    assert d.city.equals(r.city) and np.array_equal(
        d.drop(columns="city").values, r.drop(columns="city").values
    )
    print("Stata round-trip OK", len(r))


def load(path):
    return pd.read_csv(path, float_precision="round_trip")


def match(actual, expected, tolerance=1e-8):

    pd.testing.assert_frame_equal(
        actual.reset_index(drop=True),
        expected.reset_index(drop=True),
        check_dtype=False,
        check_exact=False,
        atol=tolerance,
        rtol=0,
    )


def verify_ddf(out, raw, *, require_dual=True):
    d = load(out / "detail.csv")
    source = read(raw)
    fields = ["year", "city"] + five + ["PM25"]
    pd.testing.assert_frame_equal(
        d[fields], source[fields], check_dtype=False, atol=1e-10, rtol=1e-14
    )
    historical = load(REFERENCE / "ddf.csv")
    match(d[historical.columns], historical)
    checkcols = ["year", "city", "PRE", "CRE", "C", "T", "SEPCR"]
    if require_dual:
        independent = load(out / "dual_scores.csv")
        match(d[checkcols], independent)
    match(d[d.year >= 2008], load(out / "paper_2008_2022.csv"))
    np.testing.assert_allclose(
        d[["PRE", "CRE"]], 1 - d[["beta_p", "beta_c"]].values, rtol=0, atol=1e-12
    )
    coupled = coordinate(d.PRE, d.CRE)
    np.testing.assert_allclose(
        np.column_stack(coupled), d[["C", "T", "SEPCR"]], rtol=0, atol=1e-12
    )
    audit = load(out / "source_audit.csv")
    match(
        audit[["year", "city", "src1", "src2"]],
        source[["year", "city", "src1", "src2"]],
    )
    sizes = d.groupby(["year"] + five).city.transform("size")
    np.testing.assert_array_equal(sizes - 1, audit.n_same_year)
    np.testing.assert_array_equal(d.duplicated(five, keep=False), audit.flag)
    y22 = sizes[d.year.eq(2022)]
    if y22.max() != 159 or y22.gt(1).sum() != 173:
        raise ValueError(
            "Production data changed. Recheck the 2022 cross-city duplicates."
        )
    print(
        "DDF scores verified against the archive. 2022 has 173 repeated city records across the five audited fields."
    )


def verify_artifacts(out, *, generate=False):

    res = out / "results"
    folder = out / "artifacts"
    keys = load(res / "keys.csv")
    imp = load(res / "importance.csv")
    predicted = {}
    predictions = []
    archive = {}
    counts = {}
    folds = load(res / "folds.csv").set_index(["case", "fold"], verify_integrity=True)
    fold_ranks = load(res / "fold_ranks.csv").set_index(
        ["model", "fold"], verify_integrity=True
    )
    summary = load(res / "overview.csv").set_index("model", verify_integrity=True)
    assert len(folds) == len(fold_ranks) == 35 and len(summary) == 7 and len(imp) == 182
    spec = json.loads((res / "specification.json").read_text(encoding="utf-8"))
    assert spec["model"] == MODEL and spec["features"] == F
    assert spec["baseline"] == "base_Jenks" and spec["reference_period"] == [2008, 2022]
    cuts = {t: jenks_breaks(keys[t]) for t in ("SBM", "DDF")}
    for target, bounds in cuts.items():
        np.testing.assert_array_equal(bounds, spec["cuts"][target])
        np.testing.assert_array_equal(
            keys[target + "_class"], classify(keys[target], bounds)
        )
    if len(list(folder.glob("*.npz"))) != 35:
        raise ValueError("Expected exactly 35 fold archives.")
    for case, kind, k, tr, te in designs(keys):
        tag = case + "_Jenks"
        with np.load(folder / f"{tag}_{k}.npz", allow_pickle=False) as data:
            np.testing.assert_array_equal(data["train"], tr)
            np.testing.assert_array_equal(data["test"], te)
            np.testing.assert_array_equal(data["features"], F)
            raw = data["values"].sum(axis=2, dtype=float) + data["bias"]
            np.testing.assert_allclose(raw, data["score"], rtol=0, atol=1e-4)
            np.testing.assert_allclose(
                softmax(data["score"], axis=1), data["proba"], rtol=0, atol=1e-6
            )
            y = keys[kind + "_class"].to_numpy()[te]
            np.testing.assert_array_equal(y, data["y"])
            np.testing.assert_array_equal(cuts[kind], data["cuts"])
            info = folds.loc[case, k]
            assert info.target == kind and info.rule == "Jenks" and info.overlap == 0
            assert info.ntrain == len(tr) and info.ntest == len(te)
            assert info.train_cities == keys.id.iloc[tr].nunique()
            assert info.test_cities == keys.id.iloc[te].nunique()
            np.testing.assert_array_equal(
                cuts[kind], info[["cut1", "cut2", "cut3", "cut4"]]
            )
            np.testing.assert_allclose(
                info.max_error, np.abs(raw - data["score"]).max(), rtol=0, atol=1e-12
            )
            absolute = np.abs(data["values"].astype(float))
            ranks = pd.Series(absolute.mean(axis=(0, 1)), index=F).rank(ascending=False)
            for feature in ["B4", "A1", "E3"]:
                assert fold_ranks.at[(tag, k), feature + "_rank"] == ranks[feature]
            if tag not in archive:
                archive[tag] = [np.zeros((5, len(F))), 0]
                counts[tag] = np.zeros(len(keys), dtype=int)
                predicted[tag] = []
            counts[tag][te] += 1
            predicted[tag].append((y, data["proba"]))
            archive[tag][0] += absolute.sum(axis=0)
            archive[tag][1] += len(te)
            if case in ("base", "ddf"):
                rows = keys.iloc[te][["year", "id", "city"]].copy()
                rows["index_type"] = kind
                rows["fold"] = k
                rows["true"] = y
                rows["pred"] = data["proba"].argmax(1) + 1
                rows[[f"p_{j + 1}" for j in range(5)]] = data["proba"].astype(float)
                predictions.append(rows)
    for tag, (totals, n_test) in archive.items():

        tab = imp[imp.model == tag].set_index("feature").loc[F]
        means = totals / n_test
        case = tag.removesuffix("_Jenks")
        keep = eligible(keys, case)
        multiplicity = {"train20": 4, "train60": 2}.get(case, 1)
        np.testing.assert_array_equal(counts[tag], keep * multiplicity)
        row = summary.loc[tag]
        assert row.n == keep.sum() and row.cities == keys.id[keep].nunique()
        assert row.appearances == multiplicity
        values = pd.Series(means.mean(axis=0), index=F)
        np.testing.assert_allclose(values, tab.mean_abs, rtol=0, atol=1e-11)
        np.testing.assert_array_equal(values.rank(ascending=False), tab["rank"])
        for i in range(5):
            np.testing.assert_array_equal(
                pd.Series(means[i]).rank(ascending=False), tab[f"rank_class_{i + 1}"]
            )
        assert row.top5 == " ".join(values.nlargest(5).index)
        for feature in ["B4", "A1", "E3"]:
            assert row[feature] == tab.at[feature, "rank"]
        if multiplicity == 1:
            truth, proba = (np.concatenate(a) for a in zip(*predicted[tag]))
            for name, value in performance(truth, proba).items():
                np.testing.assert_allclose(row[name], value, rtol=0, atol=1e-12)
        else:
            assert row[["accuracy", "macro_F1", "macro_AUC"]].isna().all()
        np.testing.assert_allclose(
            means.T, tab.filter(regex="^mean_abs_class_"), rtol=0, atol=1e-11
        )
        np.testing.assert_allclose(
            totals.sum(axis=0) / totals.sum(), tab.share, rtol=0, atol=1e-11
        )
    rows = pd.concat(predictions, ignore_index=True).sort_values(
        ["index_type", "fold", "id", "year"]
    )
    if generate:
        write(rows, res / "predictions_Jenks.csv")
    else:
        match(rows, load(res / "predictions_Jenks.csv"))
    print("Verified 35 fold files, 182 weights, exact TreeSHAP sums and probabilities.")


def verify_tables(out, features):
    res = out / "results"
    match(
        load(res / "continuous_comparison.csv"),
        load(REFERENCE / "continuous_comparison.csv"),
    )
    comparison = load(res / "comparison.csv")
    if (
        not comparison.model.is_unique
        or set(comparison.baseline) != {"base_Jenks"}
        or len(comparison) != 7
    ):
        raise ValueError(
            "Expected seven specifications with a single common Jenks baseline."
        )
    overview = load(res / "overview.csv")
    match(comparison[overview.columns], overview)
    spec = json.loads((res / "specification.json").read_text(encoding="utf-8"))
    assert spec["features_sha256"] == hashlib.sha256(features.read_bytes()).hexdigest()
    assert (
        spec["detail_sha256"]
        == hashlib.sha256((out / "detail.csv").read_bytes()).hexdigest()
    )
    keys = load(res / "keys.csv")
    np.testing.assert_array_equal(keys.index_0, np.arange(4110))
    labels = read_panel(features)[["year", "city", "id", "y", "jenks_class"]].copy()
    labels["row"] = np.arange(2, len(labels) + 2)
    labels = (
        labels.rename(columns={"y": "SBM", "jenks_class": "SBM_class"})
        .sort_values(["id", "year"])
        .reset_index(drop=True)
    )
    match(keys[labels.columns], labels, tolerance=0)
    panel = pd.read_stata(out / "SEPCR_DDF_2008_2022.dta")
    match(panel[["year", "city", "id", "SBM"]], labels[["year", "city", "id", "SBM"]])
    d = load(out / "paper_2008_2022.csv")
    pair = labels.merge(d, on=["year", "city"], validate="one_to_one")
    match(panel, pair[panel.columns])
    np.testing.assert_allclose(panel.SEPCR, keys.DDF, rtol=0, atol=1e-12)
    p = load(res / "predictions_Jenks.csv")
    if (
        p.groupby("index_type").size().to_dict() != {"DDF": 4110, "SBM": 4110}
        or p.duplicated(["index_type", "id", "year"]).any()
        or p.groupby("id").fold.nunique().max() != 1
    ):
        raise ValueError("Mismatched paired predictions or city leakage.")
    print(
        "Verified 8,220 paired predictions and seven full-period Jenks specifications."
    )


def verify_inputs(raw, features):
    sources = [
        (raw, "90d79df6c4115e35b7c467f3701dd925bc5ef0e56695d1d4b734c3efa8c4bb88"),
        (features, "530622941d6c8f742d5eb5c6ff8ba817ed5e29fd5e82ea9a253c9705127a21e8"),
    ]
    for file, expected in sources:
        if hashlib.sha256(file.read_bytes()).hexdigest() != expected:
            raise ValueError(
                f"{Path(file).name} differs from the original input. Use a separate analysis for new data."
            )


def verify_auxiliary(root):

    from rank_tables import tables

    for path, frame in tables(root).items():
        match(load(root / path), frame, tolerance=1e-12)
    diag = load(root / "diagnostic/independent_sbm.csv")
    stored = pd.read_stata(root / "SEPCR_DDF_2008_2022.dta")
    keys = ["year", "city"]
    merged = diag.merge(stored[keys + ["SBM"]], on=keys, validate="one_to_one")
    if len(merged) != 4110:
        raise ValueError("Incomplete diagnostic panel.")
    np.testing.assert_allclose(merged.y, merged.SBM, atol=1e-12, rtol=0.0)
    est = coordinate(diag.ordinary_PRE, diag.ordinary_CRE)[2]
    np.testing.assert_allclose(est, diag.ordinary_SEPCR, atol=1e-12, rtol=0.0)
    np.testing.assert_allclose(est - diag.y, diag.ordinary_delta, atol=1e-12, rtol=0.0)
    for field in ("PRE", "CRE"):
        reg = diag["ordinary_" + field]
        extra = diag["super_" + field]
        unchanged = reg < 1.0
        np.testing.assert_allclose(
            reg[unchanged], extra[unchanged], atol=1.0e-12, rtol=0.0
        )
        if not (np.isfinite(extra) & (extra >= reg - 1e-7)).all():
            raise ValueError("Check super-efficiency domain.")
    outside = (diag.super_PRE > 1) | (diag.super_CRE > 1)
    np.testing.assert_array_equal(outside, diag.super_outside_domain)
    if outside.sum() != 182:
        raise ValueError(
            "Unexpected count of diagnostic scores outside the coupling domain."
        )
    np.testing.assert_allclose(
        diag.ordinary_delta.abs().mean(), 0.1916256504291206, atol=1e-8, rtol=0.0
    )
    print("Checked paired D1 ranks and the diagnostic SBM reconstruction.")
