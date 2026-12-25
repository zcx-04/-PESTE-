import jenkspy
import numpy as np
import pandas as pd
import xgboost as xgb
from fit import DST, PAR, ROOT, F
from scipy.stats import spearmanr
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler


def main():
    data = pd.read_excel(ROOT.parents[1] / "data/source.xlsx")

    cuts = jenkspy.jenks_breaks(data.y.to_numpy(), n_classes=5)[1:-1]
    y = np.searchsorted(cuts, data.y.to_numpy(), side="left")
    x = data[F].to_numpy(dtype=float)
    reference = (
        pd.read_csv(DST / "importance.csv").set_index("feature").loc[F, "all_classes"]
    )
    keys = np.arange(len(data))
    setups = {
        "base": (keys, 0.30),
        "start_2011": (keys[data.year >= 2011], 0.30),
        "drop_four_municipalities": (
            keys[~(data.id // 10000).isin([11, 12, 31, 50])],
            0.30,
        ),
        "train80": (keys, 0.20),
        "end_2021": (keys[data.year <= 2021], 0.30),
    }
    rows = []
    members = []
    details = []
    for case, (subset, frac) in setups.items():
        tr, te = train_test_split(subset, test_size=frac, random_state=42)
        assert not np.intersect1d(tr, te).size and len(np.unique(y[tr])) == 5
        if case == "base":
            with np.load(DST / "TreeSHAP.npz") as result:
                np.testing.assert_array_equal(result["excel_row"], te + 2)
                v = np.abs(result["shap"]).mean(axis=(0, 1))
                np.testing.assert_allclose(v, reference, atol=1e-12)
        else:
            scaler = MinMaxScaler().fit(x[tr])
            model = xgb.XGBClassifier(**PAR).fit(scaler.transform(x[tr]), y[tr])
            z = scaler.transform(x[te])
            shap = (
                model.get_booster()
                .predict(
                    xgb.DMatrix(z, nthread=1), pred_contribs=True, strict_shape=True
                )
                .astype(float)
            )
            assert shap.shape == (len(te), 5, 27)
            np.testing.assert_allclose(
                shap.sum(2), model.predict(z, output_margin=True), atol=1e-4
            )
            v = np.abs(shap[:, :, :-1]).mean(axis=(0, 1))
        w = pd.Series(v, index=F)
        rows.append(
            dict(
                case=case,
                n_train=len(tr),
                n_test=len(te),
                cities=data.id.iloc[subset].nunique(),
                shared_cities=len(set(data.id.iloc[tr]) & set(data.id.iloc[te])),
                rank_rho=spearmanr(reference, w).statistic,
                top5=" ".join(w.nlargest(5).index),
            )
        )
        details.append(
            pd.DataFrame(
                dict(
                    case=case,
                    feature=F,
                    share_pct=100 * v / v.sum(),
                    rank=w.rank(ascending=False).to_numpy(),
                )
            )
        )
        members.append(
            pd.DataFrame(
                dict(
                    case=case,
                    excel_row=np.r_[tr, te] + 2,
                    split=["train"] * len(tr) + ["test"] * len(te),
                )
            )
        )
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(DST / "sample_sensitivity.csv", index=False)
    pd.concat(details).to_csv(DST / "sensitivity_ranks.csv", index=False)
    pd.concat(members).to_csv(DST / "sensitivity_splits.csv", index=False)


if __name__ == "__main__":
    main()
