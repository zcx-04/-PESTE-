import os

for k in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[k] = "1"
import hashlib
import json
import sys
from pathlib import Path

import jenkspy

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sepcr_labels import read_panel, jenks_breaks
import numpy as np
import pandas as pd
import sklearn
import xgboost as xgb
from scipy.special import softmax
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

ROOT = Path(__file__).resolve().parents[1] / "outputs"
DST = ROOT / "results"
F = [
    c + str(j + 1)
    for c, n in zip("ABCDE", (5, 5, 5, 7, 5))
    for j in range(n)
    if c + str(j + 1) != "D1"
]
MAIN = ["A1", "A4", "B3", "B4", "C5", "C4", "D7", "D2", "E3", "E5"]
PAR = dict(
    n_estimators=500,
    max_depth=6,
    learning_rate=0.1,
    min_child_weight=2,
    subsample=0.8,
    colsample_bytree=0.8,
    objective="multi:softprob",
    random_state=42,
    n_jobs=1,
)


def wr(name, data):
    pd.DataFrame(data).to_csv(DST / (name + ".csv"), encoding="utf-8-sig", index=False)


def go():
    DST.mkdir(exist_ok=True, parents=True)
    file = ROOT.parents[1] / "data/source.xlsx"
    sha = hashlib.sha256(file.read_bytes()).hexdigest()
    assert sha == "530622941d6c8f742d5eb5c6ff8ba817ed5e29fd5e82ea9a253c9705127a21e8"
    d = read_panel(file)
    assert not d.duplicated(["id", "year"]).any()
    X = d[F].to_numpy(float)
    assert X.shape == (4110, 26) and np.isfinite(X).all()
    y = d.y.to_numpy(float)
    cuts = jenks_breaks(y)
    Y = d.jenks_class.to_numpy() - 1
    assert np.bincount(Y).tolist() == [634, 1533, 1158, 628, 157]
    train, test = train_test_split(np.arange(len(y)), random_state=42, test_size=0.3)
    fold = d[["id", "city", "year", "y"]].rename(columns={"y": "SEPCR"})
    fold.insert(0, "excel_row", d.index + 2)
    fold["Jenks_class"] = Y + 1
    fold["split"] = "train"
    fold.loc[test, "split"] = "test"
    wr("sample", fold)
    s = MinMaxScaler().fit(X[train])
    m = xgb.XGBClassifier(**PAR).fit(s.transform(X[train]), Y[train])
    z = s.transform(X[test])
    assert list(m.classes_) == [0, 1, 2, 3, 4]
    score = m.predict(z, output_margin=True).astype(float)
    prob = m.predict_proba(z).astype(float)
    t = (
        m.get_booster()
        .predict(
            xgb.DMatrix(z, nthread=1),
            pred_contribs=True,
            approx_contribs=False,
            strict_shape=True,
        )
        .astype(float)
    )
    assert t.shape == (1233, 5, 27)
    err = abs(t.sum(axis=2) - score).max()
    assert err < 1e-4 and abs(softmax(score, axis=1) - prob).max() < 1e-6
    sh = t[:, :, :-1]
    ave = sh.mean(axis=1)
    np.savez_compressed(
        DST / "TreeSHAP.npz",
        excel_row=test + 2,
        features=np.array(F),
        X=X[test],
        y=Y[test] + 1,
        shap=sh,
        bias=t[:, :, -1],
        probability=prob,
        raw_score=score,
    )
    m.save_model(DST / "model.ubj")
    wr(
        "training_scaler",
        dict(
            feature=F, min=s.data_min_, max=s.data_max_, scale=s.scale_, offset=s.min_
        ),
    )
    allres = fold.iloc[test, :].reset_index(drop=True)
    allres["predicted_class"] = prob.argmax(axis=1) + 1
    for j in range(5):
        allres[f"raw_{j + 1}"] = score[:, j]
        allres[f"P_{j + 1}"] = prob[:, j]
        allres[f"base_{j + 1}"] = t[:, j, -1]
    wr("test_predictions", allres)
    flat = pd.DataFrame(
        np.repeat(
            allres[["excel_row", "id", "year", "Jenks_class"]].to_numpy(), 26, axis=0
        ),
        columns=["excel_row", "id", "year", "Jenks_class"],
    )
    flat["feature"] = np.tile(F, len(test))
    flat["x_source"] = X[test].ravel()
    flat["x_plot"] = flat.x_source
    for j in range(5):
        flat[f"shap_{j + 1}"] = sh[:, j, :].ravel()
    flat["signed_average"] = ave.ravel()
    wr("all_points", flat)
    rank = pd.DataFrame({"feature": F})
    by = {
        "all_classes": abs(sh).mean(axis=(0, 1)),
        "signed_average": abs(ave).mean(axis=0),
    }
    for j in range(5):
        by["class_" + str(j + 1)] = abs(sh[:, j, :]).mean(axis=0)
    for name, v in by.items():
        rank[name] = v
        rank["rank_" + name] = (
            pd.Series(v).rank(method="min", ascending=False).astype(int)
        )
    wr("importance", rank.sort_values("rank_all_classes"))
    valid = Y[test]
    conf = confusion_matrix(valid, prob.argmax(1))
    p = prob / prob.sum(axis=1, keepdims=True)
    info = dict(
        sha256=sha,
        python=sys.version.split()[0],
        xgboost=xgb.__version__,
        sklearn=sklearn.__version__,
        jenkspy=jenkspy.__version__,
        params=PAR,
        cutoffs=[float(b) for b in cuts],
        n_train=len(train),
        n_test=len(test),
        shared_cities=len(set(d.id.iloc[train]) & set(d.id.iloc[test])),
        class_counts_test=np.bincount(valid).tolist(),
        max_additivity_error=err.item(),
        accuracy=accuracy_score(valid, prob.argmax(1)),
        macro_F1=f1_score(valid, prob.argmax(1), average="macro"),
        AUC_ovr_macro=roc_auc_score(valid, p, multi_class="ovr", average="macro"),
        AUC_by_class=roc_auc_score(valid, p, multi_class="ovr", average=None).tolist(),
        confusion_matrix=conf.tolist(),
    )
    (DST / "fit.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(info)
    print(rank.sort_values("rank_all_classes").iloc[:10, [0, 2, 4, -1]])
    print(
        "Signed mean order", rank.sort_values("rank_signed_average").feature.to_list()
    )
    print("Class5 order", rank.sort_values("rank_class_5").feature.to_list())
    print(
        flat[flat.feature.isin(MAIN)]
        .groupby("feature")[["x_plot", "shap_5", "signed_average"]]
        .agg(["min", "max"])
        .to_string()
    )


if __name__ == "__main__":
    go()
