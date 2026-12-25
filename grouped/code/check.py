from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

base = Path(__file__).resolve().parents[1]
hist = base / "reference" / "legacy"
for scheme, n in [("Jenks", 4110), ("Workbook", 4109)]:
    root = base / "outputs" / scheme

    def data(name):
        return pd.read_csv(root / (name + ".csv"))

    results = data("model_checks").set_index("model")
    glob = data("global_ranks")
    per_fold = data("fold_ranks")
    preds = data("oof_probabilities")
    folds = data("fold_checks")
    assert (
        len(folds) == 15
        and folds.n_overlapping_cities.max() == 0
        and folds.max_margin_error.max() < 1e-4
    )
    assert (preds.groupby("excel_row").fold.nunique() == 1).all()
    ref = glob[glob.model == "reference"].set_index("feature")
    print(scheme)
    for key, res in results.iterrows():
        sub = glob[glob.model == key].set_index("feature")
        assert (
            len(sub) == res.shared_predictors and abs(sub.share_pct.sum() - 100) < 1e-8
        )
        probs = preds[preds.model == key]
        assert len(probs) == n and probs.excel_row.nunique() == n
        y = probs.actual.values
        auc = np.mean([roc_auc_score(y == k, probs["p" + str(k)]) for k in range(1, 6)])
        assert abs(auc - res.macro_AUC) < 1e-11
        rho = spearmanr(ref.loc[sub.index, "rank"], sub["rank"]).statistic
        assert abs(rho - res.rho) < 1e-11
        vals = per_fold[per_fold.model == key].pivot(
            index="feature", columns="fold", values="mean_abs_SHAP"
        )
        sizes = folds[folds.model == key].set_index("fold").n_test
        imp = vals.dot(sizes) / n
        assert np.allclose(
            imp.reindex(sub.index), sub.mean_abs_SHAP, rtol=0, atol=1e-11
        )
        if scheme == "Workbook":
            old = pd.read_csv(hist / "model_checks.csv").set_index("model").loc[key]
            assert abs(auc - old.macro_auc) < 1e-11 and abs(rho - old.spearman) < 1e-11
            tab = pd.read_csv(hist / "oof_global_shares.csv")
            before = tab[tab.model == key].set_index("feature")
            assert (before["rank"].reindex(sub.index) == sub["rank"]).all()
            assert (
                before.share_pct.reindex(sub.index) - sub.share_pct
            ).abs().max() < 1e-10
        print(
            key,
            "macro AUC",
            round(auc, 10),
            "rho",
            round(rho, 10),
            "B4 A1 E3 ranks",
            sub.loc[["B4", "A1", "E3"], "rank"].values,
        )
    print(data("R2").to_string(index=False))
print("All tests passed.")
