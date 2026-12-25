import hashlib
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from measure import coordinate, five, read, save
from refit import REFERENCE, F, designs, write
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
    predictions = []
    archive = {}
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
            y = np.searchsorted(data["cuts"], keys[kind].iloc[te], side="left") + 1
            np.testing.assert_array_equal(y, data["y"])
            if tag not in archive:
                archive[tag] = [np.zeros((5, len(F))), 0]
            archive[tag][0] += np.abs(data["values"].astype(float)).sum(axis=0)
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
    for name in [
        "importance",
        "overview",
        "comparison",
        "folds",
        "fold_ranks",
        "predictions_Jenks",
        "continuous_comparison",
    ]:
        expected = load(REFERENCE / (name + ".csv"))
        current = load(res / (name + ".csv"))

        eps = 1e-6 if name in ("predictions_Jenks", "folds", "importance") else 1e-8
        match(current, expected, eps)
    keys = load(res / "keys.csv")
    labels = pd.read_excel(
        features, sheet_name="Sheet1", usecols=["year", "city", "id", "y", "y.1"]
    )
    labels["row"] = np.arange(2, len(labels) + 2)
    labels = (
        labels.rename(columns={"y": "SBM"})
        .sort_values(["id", "year"])
        .reset_index(drop=True)
    )
    mask = labels["y.1"].notna()
    match(keys[labels.columns], labels[mask])
    panel = pd.read_stata(out / "SEPCR_DDF_2008_2022.dta")
    match(panel[["year", "city", "id", "SBM"]], labels[["year", "city", "id", "SBM"]])
    d = load(out / "paper_2008_2022.csv")
    pair = labels.merge(d, on=["year", "city"], validate="one_to_one")
    match(panel, pair[panel.columns])
    np.testing.assert_allclose(panel[mask].SEPCR, keys.DDF, rtol=0, atol=1e-12)
    p = load(res / "predictions_Jenks.csv")
    if len(p) != 8218 or p.groupby("id").fold.nunique().max() != 1:
        raise ValueError("Mismatched paired predictions or city leakage.")
    print(
        "Matched 8,218 held-out predictions and seven model summaries to prior Jenks results."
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

    from audit_history import tables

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
    print(
        "Checked plot transcriptions and the diagnostic SBM reconstruction separately."
    )
