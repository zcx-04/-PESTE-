import argparse
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

for key in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[key] = "1"

import jenkspy
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import spearmanr
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
OUT = HERE / "outputs"
REF = HERE / "reference"
FEATURES = [
    f"{letter}{i}"
    for letter, n in zip("ABCDE", (5, 5, 5, 7, 5))
    for i in range(1, n + 1)
    if f"{letter}{i}" != "D1"
]
KEYS = ["B4", "A1", "E3"]
SPECS = ("base", "a", "b", "c", "d", "e")
PARAMS = {
    "n_estimators": 500,
    "max_depth": 6,
    "learning_rate": 0.1,
    "min_child_weight": 2,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "objective": "multi:softprob",
    "random_state": 42,
    "n_jobs": 1,
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return pd.read_csv(path, float_precision="round_trip")


def compare(actual, path):
    pd.testing.assert_frame_equal(
        actual, read(path), check_exact=False, atol=1e-10, rtol=1e-10, obj=path.name
    )


def inputs():

    raw = pd.read_excel(PROJECT / "data/source.xlsx", sheet_name="Sheet1")
    detail = read(PROJECT / "efficiency/outputs/detail.csv")
    keys = ["year", "city"]
    panel = raw.merge(
        detail[keys + ["SEPCR"]], on=keys, how="left", sort=False, validate="one_to_one"
    )
    pd.testing.assert_frame_equal(panel[keys], raw[keys])
    require(len(panel) == 4110 and panel.id.nunique() == 274, "Unexpected panel size")
    require(set(panel.year) == set(range(2008, 2023)), "Unexpected study period")
    panel["muni"] = panel.city.isin(["北京市", "天津市", "上海市", "重庆市"]).astype(
        int
    )
    require(panel.muni.sum() == 60, "Municipality names did not match")
    panel = panel[["year", "muni", "y", "SEPCR"] + FEATURES].rename(
        columns={"y": "SBM", "SEPCR": "DDF"}
    )
    require(np.isfinite(panel.to_numpy()).all(), "Missing or non-finite matched data")
    cuts = {
        name: jenkspy.jenks_breaks(panel[name].to_numpy(), n_classes=5)[1:-1]
        for name in ("SBM", "DDF")
    }
    labels = {
        name: np.searchsorted(edges, panel[name], side="left")
        for name, edges in cuts.items()
    }
    rows = np.arange(len(panel))
    train, test = train_test_split(rows, test_size=0.3, random_state=42)
    with np.load(
        PROJECT / "holdout/outputs/results/TreeSHAP.npz", allow_pickle=False
    ) as pack:
        np.testing.assert_array_equal(pack["excel_row"], test + 2)
        np.testing.assert_array_equal(pack["features"], FEATURES)
        np.testing.assert_array_equal(pack["X"], panel[FEATURES].to_numpy()[test])
        np.testing.assert_array_equal(pack["y"], labels["SBM"][test] + 1)
        benchmark = pack["shap"]
        require(
            benchmark.shape == (len(test), 5, 26),
            "Unexpected Fig. 9 contribution shape",
        )
        np.testing.assert_allclose(
            benchmark.sum(axis=2) + pack["bias"], pack["raw_score"], atol=1e-4, rtol=0
        )
        for key in KEYS:
            panel.loc[test, "reference_" + key] = benchmark[
                :, :, FEATURES.index(key)
            ].mean(axis=1)


    splits, log = {}, []
    masks = {
        "a": panel.year.to_numpy() < 2022,
        "b": panel.muni.to_numpy() == 0,
        "e": panel.year.to_numpy() >= 2011,
    }
    for spec in SPECS:
        tr, te = train, test
        if spec in masks:
            tr, te = tr[masks[spec][tr]], te[masks[spec][te]]
        if spec == "c":
            tr, te = train_test_split(rows, test_size=0.8, random_state=42)
            require(
                np.isin(tr, train).all() and np.isin(test, te).all(),
                "Unexpected split nesting",
            )
        common = test[np.isin(test, te)]
        require(not np.intersect1d(tr, te).size and len(common), "Invalid split")
        target = "DDF" if spec == "d" else "SBM"
        splits[spec] = (tr, common, labels[target])
        log.append([spec, len(tr), len(te), len(common), *cuts[target]])
    fits = pd.DataFrame(
        log,
        columns=[
            "spec",
            "training",
            "test",
            "common_test",
            "cut_1",
            "cut_2",
            "cut_3",
            "cut_4",
        ],
    )
    compare(fits, REF / "fits.csv")
    return panel, benchmark, splits, fits


def estimate(panel, benchmark, splits, workers):
    x = panel[FEATURES].to_numpy(float)

    def fit(spec):
        train, common, y = splits[spec]
        require(np.unique(y[train]).size == 5, "Training set is missing a class")
        scale = MinMaxScaler().fit(x[train])
        model = (
            xgb.XGBClassifier(**PARAMS)
            .fit(scale.transform(x[train]), y[train])
            .get_booster()
        )
        matrix = xgb.DMatrix(scale.transform(x[common]), nthread=1)
        shap = model.predict(
            matrix, pred_contribs=True, strict_shape=True, approx_contribs=False
        ).astype(float)
        raw = model.predict(matrix, output_margin=True, strict_shape=True)
        error = np.max(np.abs(shap.sum(axis=2) - raw))
        require(error < 1e-4, f"{spec} failed TreeSHAP additivity")
        if spec == "base":
            np.testing.assert_allclose(shap[:, :, :-1], benchmark, atol=1e-8, rtol=1e-8)

        signed = shap[:, :, :-1].mean(axis=1)
        frame = pd.DataFrame({"row": common + 2, "spec": spec})
        for key in KEYS:
            frame[key] = signed[:, FEATURES.index(key)]
        print(
            f"R8.1 {spec}: {len(common)} common rows, max additivity error {error:.3g}",
            flush=True,
        )
        return frame

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return pd.concat(list(pool.map(fit, SPECS)), ignore_index=True)


def summarize(panel, matched, splits):

    compare(matched, REF / "matched.csv.gz")
    ref = matched[matched.spec == "base"].set_index("row")
    np.testing.assert_array_equal(ref.index, splits["base"][1] + 2)
    for key in KEYS:
        np.testing.assert_allclose(
            ref[key], panel.loc[ref.index - 2, "reference_" + key], atol=1e-8, rtol=1e-8
        )
    stats, profiles = [], []
    for spec in SPECS[1:]:
        alt = matched[matched.spec == spec].set_index("row")
        np.testing.assert_array_equal(alt.index, splits[spec][1] + 2)
        for key in KEYS:
            x = panel.loc[alt.index - 2, key].to_numpy()
            edges = np.unique(np.quantile(x, np.linspace(0, 1, 11), method="linear"))
            group = np.searchsorted(edges[1:-1], x, side="left")
            n = np.bincount(group, minlength=10)
            require(len(edges) == 11 and n.min() > 0, f"Empty decile for {spec} {key}")
            a = np.bincount(group, weights=ref.loc[alt.index, key]) / n
            b = np.bincount(group, weights=alt[key]) / n
            rho = spearmanr(a, b).statistic
            require(np.isfinite(rho), f"Undefined rank correlation for {spec} {key}")
            same = np.count_nonzero(np.diff(a) * np.diff(b) > 0)
            stats.append([spec, key, len(x), rho, same])
            for i in range(10):
                profiles.append(
                    [spec, key, i + 1, edges[i], edges[i + 1], n[i], a[i], b[i]]
                )
    tables = {
        "profile_correlations.csv": pd.DataFrame(
            stats, columns=["spec", "feature", "n_common", "rho", "same_direction_of_9"]
        ),
        "decile_profiles.csv": pd.DataFrame(
            profiles,
            columns=[
                "spec",
                "feature",
                "bin",
                "lower",
                "upper",
                "n",
                "base",
                "alternative",
            ],
        ),
    }
    correlations = tables["profile_correlations.csv"]
    printed = correlations.pivot(
        index=["spec", "n_common"], columns="feature", values="rho"
    )
    printed = (
        printed[["B4", "A1", "E3"]].rename_axis(columns=None).reset_index().round(4)
    )
    tables["Table_R8_1.csv"] = printed
    for name, frame in tables.items():
        compare(frame, REF / name)
    return tables


def main():
    parser = argparse.ArgumentParser(description='Re-estimate Table R8.1 on the observations shared with the Fig. 9 test set.')
    parser.add_argument(
        "--check-only", action="store_true", help="Audit stored results without fitting"
    )
    parser.add_argument("--workers", type=int, default=3, choices=range(1, 7))
    args = parser.parse_args()
    panel, benchmark, splits, fits = inputs()
    if args.check_only:
        matched = read(OUT / "matched.csv.gz")
    else:
        matched = estimate(panel, benchmark, splits, args.workers)
    tables = summarize(panel, matched, splits)
    tables.update(
        {"fits.csv": fits, "matched.csv.gz": matched, "profile_input.csv.gz": panel}
    )
    if args.check_only:
        for name, frame in tables.items():
            compare(frame, OUT / name)
    else:
        with TemporaryDirectory(dir=HERE) as tmp:
            for name, frame in tables.items():
                target = Path(tmp) / name
                compression = (
                    {"method": "gzip", "mtime": 0} if name.endswith(".gz") else None
                )
                frame.to_csv(target, index=False, compression=compression)
                compare(frame, target)
            OUT.mkdir(exist_ok=True)
            for name in tables:
                (Path(tmp) / name).replace(OUT / name)
    print(tables["profile_correlations.csv"].round(4).to_string(index=False))
    print("R8.1 verified against 15 correlations and 150 paired bin means.")


if __name__ == "__main__":
    main()
