import sys
from pathlib import Path
import warnings

HOME = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HOME / "panel/code"))
import validate as panel
import numpy as np
import pandas as pd
import jenkspy
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_selection import RFE
from sklearn.metrics import balanced_accuracy_score
from threadpoolctl import threadpool_limits

OUT = HOME / "grouped/outputs"
MODELS = ["XGB", "RF_script", "RF", "DT", "LGBM", "SVM", "LinearSVC", "RFE27to26", "L1"]


def train(name, d, tr, te, y):


    rfe = name == "RFE27to26"
    a, b, meta = panel.prep(d, tr, te, screen=not rfe)
    if rfe:
        clf = RFE(panel.model("LinearSVC", 0), n_features_to_select=26, step=1)
    elif name == "RF_script":
        clf = panel.model("RF", 1)
    else:
        clf = panel.model(name, 0)
    if name == "LGBM":
        a, b = pd.DataFrame(a), pd.DataFrame(b)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        clf.fit(a, y[tr])
    if rfe:
        meta["drop"] = np.asarray(panel.COLS)[~clf.support_].item()
    pred = clf.predict(b)
    s = (
        clf.decision_function(b)
        if name in {"SVM", "LinearSVC", "RFE27to26"}
        else clf.predict_proba(b)
    )
    if not np.array_equal(clf.classes_, np.arange(5)) or not np.isfinite(s).all():
        raise ValueError(f"{name} produced invalid class scores")
    return pred, s, meta["drop"]


def main():
    raw, _ = panel.load(HOME / "data/source.xlsx")
    d = raw.sort_values(["id", "year"]).reset_index(drop=True)
    ids = d.id.to_numpy()
    years = d.year.to_numpy()
    ix = np.arange(len(d))
    x = d.y.to_numpy()
    groups = panel.groupcv(ix, ids)
    designs = {
        "city_global_jenks": groups,
        "time_train_jenks": [(ix[years <= 2019], ix[years >= 2020])],
    }
    details = []
    records = []
    for design, splits in designs.items():
        for k, (tr, te) in enumerate(splits, 1):
            sample = x if design == "city_global_jenks" else x[tr]
            cuts = jenkspy.jenks_breaks(sample, n_classes=5)[1:-1]
            y = np.searchsorted(cuts, x, side="left")
            if design == "city_global_jenks":
                assert not set(ids[tr]) & set(ids[te])
            else:
                assert years[tr].max() < years[te].min()
            for model in MODELS:
                pred, s, drop = train(model, d, tr, te, y)
                if model != "RFE27to26" and drop != "D1":
                    raise ValueError(f"Screening changed for {design}, fold {k}")
                details.append(
                    dict(
                        design=design,
                        model=model,
                        fold=k,
                        drop=drop,
                        n_train=len(tr),
                        n_test=len(te),
                        n_shared_cities=len(set(ids[tr]) & set(ids[te])),
                        **{f"cut_{j}": v for j, v in enumerate(cuts, 1)},
                        **panel.scores(y[te], pred, s),
                    )
                )
                p = d.iloc[te][["id", "year", "row"]].copy()
                p["design"] = design
                p["model"] = model
                p["fold"] = k
                p["actual"] = y[te] + 1
                p["pred"] = pred + 1
                p[[f"score_{i}" for i in range(1, 6)]] = s
                records.append(p)
            print("Benchmark", design, k, flush=True)
    frame = pd.concat(records, ignore_index=True)
    summary = []
    for (design, model), v in frame.groupby(["design", "model"]):
        assert v.row.is_unique and len(v) == (
            4110 if design.startswith("city") else 822
        )
        y = v.actual.to_numpy() - 1
        pred = v.pred.to_numpy() - 1
        s = v[[f"score_{j}" for j in range(1, 6)]].to_numpy()
        summary.append(
            dict(
                design=design,
                model=model,
                n=len(v),
                balanced_accuracy=balanced_accuracy_score(y, pred),
                **panel.scores(y, pred, s),
            )
        )
    OUT.mkdir(parents=True, exist_ok=True)
    frame.to_csv(
        OUT / "benchmark_predictions.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )
    pd.DataFrame(details).to_csv(OUT / "benchmark_folds.csv", index=False)
    frame = pd.DataFrame(summary)
    frame.to_csv(OUT / "benchmark_summary.csv", index=False)
    print(
        frame[["design", "model", "accuracy", "macro_f1", "macro_auc"]].to_string(
            index=False
        )
    )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
