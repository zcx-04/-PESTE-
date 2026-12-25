import json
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


def compute():
    oof = read("grouped/outputs/ale/metrics.csv").query("fold==0").iloc[0]
    old = (
        read("panel/outputs/results/fixed_summary.csv")
        .query("design=='city' and model=='XGB'")
        .iloc[0]
    )
    base = read("grouped/outputs/Jenks/model_checks.csv").iloc[0]
    wb = read("grouped/outputs/Workbook/model_checks.csv").iloc[0]
    np.testing.assert_allclose(
        [oof.macro_AUC_ovr, old.macro_auc], [base.macro_AUC, wb.macro_AUC], atol=1e-12
    )
    j = (
        read("grouped/outputs/Jenks/global_ranks.csv")
        .query("model=='reference'")
        .set_index("feature")
    )
    w = (
        read("grouped/outputs/Workbook/global_ranks.csv")
        .query("model=='reference'")
        .set_index("feature")
    )
    other = (
        read("sensitivity/outputs/seeds/importance.csv")
        .query("omitted=='none'")
        .set_index("feature")
    )
    np.testing.assert_allclose(
        w.mean_abs_SHAP, other.loc[w.index, "importance"], rtol=1e-9, atol=1e-10
    )
    printed = read("grouped/reference/figure8_supplied.csv").set_index("feature")
    dd = read("efficiency/outputs/results/importance.csv")
    row = read("holdout/outputs/results/importance.csv").set_index("feature")
    national = (
        read("cart/outputs/subgroups/subgroup_shares.csv")
        .query("partition=='national'")
        .set_index("feature")
    )
    np.testing.assert_allclose(
        j.share_pct, national.loc[j.index, "share_pct"], atol=1e-9
    )

    table = pd.DataFrame(
        dict(
            fig8=printed.share_pct,
            city_jenks=shares(j.mean_abs_SHAP),
            city_workbook=shares(w.mean_abs_SHAP),
            row_jenks=shares(row.all_classes),
            paired_y=shares(
                dd.query("model=='base_Jenks'").set_index("feature").mean_abs
            ),
            paired_ddf=shares(
                dd.query("model=='ddf_Jenks'").set_index("feature").mean_abs
            ),
        )
    ).loc[FEATURES]
    assert abs(table.fig8.sum() - 100) < 0.002
    ranks = table.rank(ascending=False, method="min").astype(int)
    combined = pd.concat(
        [table.add_suffix("_pct"), ranks.add_suffix("_rank")], axis=1
    ).sort_values("fig8_rank")
    combined.to_csv(OUT / "feature_comparison.csv", index_label="feature")
    records = []
    for col in ranks.columns:
        records.append(
            dict(
                design=col,
                top5=" ".join(ranks[col].nsmallest(5).index),
                rho_vs_printed_fig8=spearmanr(table.fig8, table[col]).statistic,
                **ranks.loc[["B4", "A1", "E3"], col].to_dict(),
            )
        )
    pd.DataFrame(records).to_csv(OUT / "rank_comparison.csv", index=False)
    left = (
        read("efficiency/outputs/results/comparison.csv")
        .query("model=='ddf_Jenks'")
        .set_index("baseline")
    )
    np.testing.assert_allclose(
        [left.at["paper", "rho"], left.at["base_Jenks", "rho"]],
        [
            records[-1]["rho_vs_printed_fig8"],
            spearmanr(table.paired_y, table.paired_ddf).statistic,
        ],
    )
    hold = json.loads((HOME / "holdout/outputs/results/fit.json").read_text())
    pair = read("efficiency/outputs/results/overview.csv").set_index("model")
    performance = [
        ["city_jenks", 4110, 0, oof.accuracy, oof.macro_F1, oof.macro_AUC_ovr],
        ["city_workbook", 4109, 0, old.accuracy, old.macro_f1, old.macro_auc],
        [
            "row_jenks",
            hold["n_test"],
            hold["shared_cities"],
            hold["accuracy"],
            hold["macro_F1"],
            hold["AUC_ovr_macro"],
        ],
    ]
    for name, key in [("paired_y", "base_Jenks"), ("paired_ddf", "ddf_Jenks")]:
        v = pair.loc[key]
        performance.append([name, int(v.n), 0, v.accuracy, v.macro_F1, v.macro_AUC])


    legacy = read("panel/outputs/results/fixed_predictions.csv").query("model=='XGB'")
    for folder, prior in [("random", "random"), ("fix", "city")]:
        directory = f"validation/outputs/{folder}"
        predictions = read(f"{directory}/predictions.csv.gz").query(
            "model=='XGBoost' and tag=='SBM'"
        )
        a = predictions.set_index(
            ["citykey", "year"], verify_integrity=True
        ).sort_index()
        b = (
            legacy.loc[legacy.design == prior]
            .set_index(["id", "year"], verify_integrity=True)
            .sort_index()
        )
        assert a.index.tolist() == b.index.tolist()
        np.testing.assert_array_equal(a.fold, b.fold)

        assert set(a.true) == set(range(5)) and set(b.true) == set(range(1, 6))
        np.testing.assert_array_equal(a[["true", "pred"]] + 1, b[["true", "pred"]])
        np.testing.assert_allclose(
            a[[f"s{i}" for i in range(5)]],
            b[[f"score_{i}" for i in range(1, 6)]],
            atol=1e-8,
            rtol=0,
        )
        summaries = (
            read(f"{directory}/results.csv")
            .query("classifier=='XGBoost'")
            .set_index("measure")
        )
        folds = read(f"{directory}/folds.csv")
        assert folds.overlap.nunique() == 1
        for tag, rec in summaries.iterrows():
            if folder == "fix" and tag == "SBM":
                np.testing.assert_allclose(
                    [old.accuracy, old.macro_auc],
                    [rec.accuracy, rec.macro_AUC],
                    atol=1.0e-10,
                )
                continue
            design = ("city" if folder == "fix" else "row") + (
                "_ddf_fixed" if tag == "DDF" else "_workbook"
            )
            performance.append(
                [
                    design,
                    int(folds.test.sum()),
                    int(folds.overlap.iloc[0]),
                    rec.accuracy,
                    rec.macro_F1,
                    rec.macro_AUC,
                ]
            )
    result = pd.DataFrame(
        performance,
        columns=[
            "design",
            "evaluated_rows",
            "overlap_cities_per_split",
            "accuracy",
            "macro_f1",
            "macro_auc",
        ],
    )
    result.to_csv(OUT / "performance.csv", index=False)
    q = read("grouped/outputs/ale/Table_C1.csv").set_index("feature")
    signed = read("holdout/outputs/analysis/Table_R1.csv")
    common = (
        read("temporal/outputs/city5/importance.csv")
        .query("bins==10 and last_early_year==2015 and feature=='C2'")
        .iloc[0]
    )
    split = (
        read("temporal/outputs/results/independent_tests.csv")
        .query("last_early_year==2015")
        .iloc[0]
    )
    diagnostics = dict(
        median_classwise_4x5=float(np.median(q.to_numpy())),
        median_holdout_signed_10=float(signed.rho_10.median()),
        C2_common=[int(common.S_pre_rank), int(common.S_post_rank)],
        C2_separate=[int(split.C2_rank_pre), int(split.C2_rank_post)],
    )
    (OUT / "explanations.json").write_text(
        json.dumps(diagnostics, indent=2), encoding="utf-8"
    )
    print(result.round(5).to_string(index=False))
    print(diagnostics)


if __name__ == "__main__":
    compute()
