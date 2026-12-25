import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from data_check import FEATURES, HOME, OUT


def read(path):
    return pd.read_csv(HOME / path, float_precision="round_trip")


def shares(s):
    if (
        set(s.index) != set(FEATURES)
        or len(s) != 26
        or not np.isfinite(s).all()
        or (s < 0).any()
        or s.sum() <= 0
    ):
        raise ValueError("Invalid feature vector")
    return 100 * s.loc[FEATURES] / s.sum()


def ranks():
    main = (
        read("grouped/outputs/Jenks/global_ranks.csv")
        .query("model=='reference'")
        .set_index("feature")
    )
    alt = (
        read("sensitivity/outputs/seeds/importance.csv")
        .query("omitted=='none' and split_seed==42 and model_seed==42")
        .set_index("feature")
    )
    national = (
        read("cart/outputs/subgroups/subgroup_shares.csv")
        .query("partition=='national'")
        .set_index("feature")
    )
    np.testing.assert_allclose(
        main.mean_abs_SHAP, alt.loc[main.index, "importance"], rtol=1e-9, atol=1e-10
    )
    np.testing.assert_allclose(
        main.share_pct, national.loc[main.index, "share_pct"], rtol=0, atol=1e-9
    )
    dd = read("efficiency/outputs/results/importance.csv")
    row = read("holdout/outputs/results/importance.csv").set_index("feature")
    table = pd.DataFrame(
        dict(
            SBM_city=shares(main.mean_abs_SHAP),
            SBM_random=shares(row.all_classes),
            DDF_city=shares(
                dd.query("model=='ddf_Jenks'").set_index("feature").mean_abs
            ),
        )
    )
    np.testing.assert_allclose(
        table.SBM_city,
        shares(dd.query("model=='base_Jenks'").set_index("feature").mean_abs),
        rtol=1e-9,
        atol=1e-9,
    )
    rank = table.rank(ascending=False, method="min").astype(int)
    combined = pd.concat(
        [table.add_suffix("_pct"), rank.add_suffix("_rank")], axis=1
    ).sort_values("SBM_city_rank")
    combined.to_csv(OUT / "feature_comparison.csv", index_label="feature")
    records = []
    for col in rank:
        records.append(
            dict(
                design=col,
                top5=" ".join(rank[col].nsmallest(5).index),
                rho_vs_SBM_city=spearmanr(table.SBM_city, table[col]).statistic,
                **rank.loc[["B4", "A1", "E3"], col].to_dict(),
            )
        )
    pd.DataFrame(records).to_csv(OUT / "rank_comparison.csv", index=False)


def keyed(t, truth, score_names):
    t = t.set_index(["id", "year"], verify_integrity=True).sort_index()
    frame = t[[truth, *score_names]].copy()
    frame.columns = ["class", "p1", "p2", "p3", "p4", "p5"]
    if not np.isfinite(frame).all().all():
        raise ValueError("Non-finite label or class score")
    return frame


def compare_predictions():
    suffix = [str(i) for i in range(1, 6)]
    names = ["score_" + k for k in suffix]
    probs = ["p_" + k for k in suffix]
    fixed = read("panel/outputs/results/fixed_predictions.csv")
    common = read("grouped/outputs/benchmark_predictions.csv.gz")
    dd = read("efficiency/outputs/results/predictions_Jenks.csv")
    records = []

    def pair(design, model, a, b):
        pd.testing.assert_index_equal(a.index, b.index)
        np.testing.assert_array_equal(a["class"], b["class"])
        x, y = a.iloc[:, 1:].to_numpy(), b.iloc[:, 1:].to_numpy()
        np.testing.assert_allclose(
            x, y, rtol=0, atol=1e-8, err_msg=f"{design} / {model}"
        )
        records.append(
            dict(
                design=design,
                model=model,
                n=len(a),
                label_mismatches=0,
                max_score_gap=np.abs(x - y).max(),
            )
        )

    for (ds, model), q in common.groupby(["design", "model"]):
        if model not in set(fixed.model):
            continue
        design = {"city_global_jenks": "city", "time_global_jenks": "time"}[ds]
        ref = fixed[(fixed.model == model) & (fixed.design == design)]
        pair(
            "grouped / panel " + design,
            model,
            keyed(q, "actual", names),
            keyed(ref, "true", names),
        )
    for name, design in [("fix", "city"), ("random", "random")]:
        val = read("validation/outputs/" + name + "/predictions.csv.gz").rename(
            columns={"citykey": "id"}
        )
        for key, model in {
            "XGBoost": "XGB",
            "Random Forest": "RF",
            "Decision Tree": "DT",
            "SVM": "SVM",
            "LightGBM": "LGBM",
            "L1 logistic": "L1",
        }.items():
            part = val[(val.tag == "SBM") & (val.model == key)]
            a = keyed(part, "true", names)
            b = keyed(
                fixed[(fixed.design == design) & (fixed.model == model)], "true", names
            )
            pair("validation / panel " + design, model, a, b)
        xgb = val[val.model == "XGBoost"]
        if name == "fix":
            for tag in ("SBM", "DDF"):
                a = keyed(xgb[xgb.tag == tag], "true", names)
                b = keyed(dd[dd.index_type == tag], "true", probs)
                pair("validation / efficiency " + tag, "XGB", a, b)
        else:
            row = read("holdout/outputs/results/test_predictions.csv")
            a = keyed(xgb[xgb.tag == "SBM"], "true", names)
            b = keyed(row, "Jenks_class", ["P_" + k for k in suffix])
            pair("Fig7 / Fig9-10 random", "XGB", a, b)
    pd.DataFrame(records).to_csv(OUT / "prediction_checks.csv", index=False)
    fixed_results = (
        read("panel/outputs/results/fixed_summary.csv").query("model=='XGB'").copy()
    )
    fixed_results.insert(0, "measure", "SBM")
    scores = ["measure", "design", "n", "accuracy", "macro_f1", "macro_auc"]
    extra = []
    for spec, design, n in [("random", "random", 1233), ("fix", "city", 4110)]:
        s = (
            read("validation/outputs/" + spec + "/results.csv")
            .query("classifier=='XGBoost' and measure=='DDF'")
            .iloc[0]
        )
        extra.append(["DDF", design, n, s.accuracy, s.macro_F1, s.macro_AUC])
    result = pd.concat(
        [fixed_results[scores], pd.DataFrame(extra, columns=scores)], ignore_index=True
    )
    result.to_csv(OUT / "xgboost_metrics.csv", index=False)
    print(result.to_string(index=False))
    print(f"Compared {len(records)} matching estimates by city and year.")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    ranks()
    compare_predictions()
