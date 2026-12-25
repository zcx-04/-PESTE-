import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sepcr_labels import read_panel
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"


def audit_splits_and_plot_data():

    from scipy.stats import spearmanr
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import MinMaxScaler
    import xgboost as xgb

    src = read_panel()
    base = OUT / "results"
    ranks = pd.read_csv(base / "sensitivity_ranks.csv")
    cases = pd.read_csv(base / "sample_sensitivity.csv").set_index("case")
    splits = pd.read_csv(base / "sensitivity_splits.csv")
    full = src.index.to_numpy()
    specs = {
        "base": (full, 0.30),
        "start_2011": (src.index[src.year >= 2011], 0.30),
        "drop_four_municipalities": (
            src.index[~src.id.astype(str).str[:2].isin(["11", "12", "31", "50"])],
            0.30,
        ),
        "train80": (full, 0.20),
        "end_2021": (src.index[src.year <= 2021], 0.30),
    }
    assert cases.index.is_unique and set(cases.index) == set(ranks.case) == set(
        splits.case
    ) == set(specs)
    with np.load(base / "TreeSHAP.npz") as pack:
        features = pack["features"].tolist()
        mean_abs = np.abs(pack["shap"]).mean(axis=(0, 1))
        signed = pack["shap"].mean(axis=1)
        tr, te = train_test_split(full, test_size=0.30, random_state=42)
        np.testing.assert_array_equal(te + 2, pack["excel_row"])
        np.testing.assert_array_equal(pack["y"], src.jenks_class.iloc[te])
        values = src[features].to_numpy(dtype=float)
        scaler = MinMaxScaler().fit(values[tr])
        booster = xgb.Booster(params={"nthread": 1})
        booster.load_model(base / "model.ubj")
        booster.set_param({"nthread": 1})
        margin = booster.inplace_predict(
            scaler.transform(values[te]), predict_type="margin", strict_shape=True
        )
        np.testing.assert_array_equal(margin, pack["raw_score"])
        np.testing.assert_allclose(
            pack["bias"] + pack["shap"].sum(axis=2), margin, rtol=0, atol=1e-4
        )
        prediction = pd.read_csv(
            base / "test_predictions.csv", float_precision="round_trip"
        )
        np.testing.assert_array_equal(prediction.excel_row, te + 2)
        np.testing.assert_array_equal(
            prediction.predicted_class, pack["probability"].argmax(axis=1) + 1
        )
        np.testing.assert_array_equal(
            prediction[[f"P_{k}" for k in range(1, 6)]], pack["probability"]
        )
        keys = pd.MultiIndex.from_product(
            [te + 2, features], names=["excel_row", "feature"]
        )
        for path, field in [
            (base / "all_points.csv", "signed_average"),
            (OUT / "figures/layout.csv", "signed_mean"),
        ]:
            df = pd.read_csv(path, float_precision="round_trip").set_index(
                ["excel_row", "feature"], verify_integrity=True
            )
            assert len(df) == len(keys)
            aligned = df.loc[keys, :]
            np.testing.assert_array_equal(aligned.x_source, values[te].ravel())
            np.testing.assert_array_equal(aligned[field], signed.ravel())
    for name, (eligible, frac) in specs.items():
        tr, te = train_test_split(np.asarray(eligible), test_size=frac, random_state=42)
        v = splits[splits.case == name]
        assert len(v) == len(eligible)
        for label, idx in [("train", tr), ("test", te)]:
            np.testing.assert_array_equal(v.loc[v.split == label, "excel_row"], idx + 2)
        r = ranks[ranks.case == name].set_index("feature", verify_integrity=True)
        assert len(r) == len(features)
        r = r.loc[features]
        np.testing.assert_allclose(r.share_pct.sum(), 100, atol=1e-9, rtol=0)
        np.testing.assert_array_equal(r["rank"], r.share_pct.rank(ascending=False))
        if name == "base":
            np.testing.assert_allclose(
                r.share_pct, mean_abs / mean_abs.sum() * 100, atol=1e-9, rtol=0
            )
        row = cases.loc[name]
        assert (
            len(tr),
            len(te),
            src.iloc[eligible].id.nunique(),
            len(set(src.iloc[tr].id) & set(src.iloc[te].id)),
        ) == (row.n_train, row.n_test, row.cities, row.shared_cities)
        np.testing.assert_allclose(
            row.rank_rho, spearmanr(mean_abs, r.share_pct).statistic, atol=1e-12, rtol=0
        )
        assert " ".join(r.share_pct.nlargest(5).index) == row.top5
    print(
        "Verified saved model, test probabilities, all 32,058 pairs and five sensitivity designs."
    )


def audit():
    audit_splits_and_plot_data()
    for source in sorted((HERE / "reference").glob("*.csv")):
        folder = "results" if source.stem == "importance" else "analysis"
        pd.testing.assert_frame_equal(
            pd.read_csv(OUT / folder / source.name),
            pd.read_csv(source),
            check_dtype=False,
            rtol=1e-8,
            atol=1e-9,
            obj=source.name,
        )
    a, b = [
        json.loads(path.read_text())
        for path in [OUT / "results/fit.json", HERE / "reference/fit.json"]
    ]
    for key in [
        "cutoffs",
        "accuracy",
        "macro_F1",
        "AUC_ovr_macro",
        "AUC_by_class",
        "confusion_matrix",
        "shared_cities",
    ]:
        np.testing.assert_allclose(a[key], b[key], atol=1e-10, rtol=1e-9)
    with (
        np.load(HERE / "reference/TreeSHAP.npz") as src,
        np.load(OUT / "results/TreeSHAP.npz") as dst,
    ):
        for key in src.files:
            np.testing.assert_array_equal(src[key], dst[key], err_msg=key)
    print("Holdout SHAP arrays and ALE summaries verified.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Re-estimate the observation-level split used in Figs. 9-10 and check the archive.')
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()

    def run(name):
        subprocess.run(
            [sys.executable, str(HERE / "code" / (name + ".py"))], check=True
        )

    if not args.check_only:
        for name in [
            "fit",
            "analyze_ale",
            "crosscheck",
            "plot",
            "draw10",
            "draw9",
            "analyze",
            "robustness",
        ]:
            run(name)
    audit()
