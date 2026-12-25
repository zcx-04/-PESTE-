import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)

from validation_models import models, read, tasks_for


def compare(actual, expected, eps=1e-8):
    pd.testing.assert_frame_equal(
        actual.reset_index(drop=True),
        expected.reset_index(drop=True),
        check_dtype=False,
        check_exact=False,
        atol=eps,
        rtol=0.0,
    )


def summarize(df, targets, fold):

    rows = []
    for (tag, label), s in df.groupby(["tag", "model"], sort=False):
        idx = s.idx.to_numpy()
        np.testing.assert_array_equal(idx, np.flatnonzero(fold))
        np.testing.assert_array_equal(s.fold, fold[idx])
        y = s.true.to_numpy() - 1
        yh = s.pred.to_numpy() - 1
        np.testing.assert_array_equal(y, targets[tag][idx])
        if not np.isin(yh, np.arange(5)).all():
            raise ValueError("Predictions outside the class set")
        scores = s[[f"score_{i + 1}" for i in range(5)]].to_numpy()
        if not np.isfinite(scores).all():
            raise ValueError("Non-finite classification scores")
        if label != "SVM":
            np.testing.assert_allclose(scores.sum(axis=1), 1.0, atol=1.0e-6, rtol=0.0)
            np.testing.assert_array_equal(np.argmax(scores, axis=1), yh)
        prec, rec, f1, _ = precision_recall_fscore_support(
            y, yh, average="macro", zero_division=0
        )
        pr, r, f, _ = precision_recall_fscore_support(
            y, yh, average="weighted", zero_division=0
        )
        auc = [roc_auc_score(y == i, scores[:, i]) for i in range(5)]
        rows.append(
            dict(
                measure=tag,
                classifier=label,
                accuracy=accuracy_score(y, yh),
                macro_P=prec,
                macro_R=rec,
                macro_F1=f1,
                macro_AUC=np.mean(auc),
                weight_P=pr,
                weight_R=r,
                weight_F=f,
                correct=(y == yh).sum(),
                **{f"AUC{i + 1}": a for i, a in enumerate(auc)},
            )
        )
    if len(rows) != 2 * len(models):
        raise ValueError(
            "Each design requires six classifiers evaluated against both measures."
        )
    return pd.DataFrame(rows)


def verify_prediction_tables(spec, g, targets, dst, write):
    tasks, audit = tasks_for(spec, g, targets)
    compare(read(dst / "folds.csv"), audit)
    fold = np.zeros(len(g), dtype=np.int64)
    for k, tr, te, _, _, tag, _ in tasks:
        if tag == "SBM":
            if fold[te].any() or np.intersect1d(tr, te).size:
                raise ValueError("Repeated evaluation or split overlap")
            fold[te] = k
    df = read(dst / "predictions.csv.gz")
    np.testing.assert_array_equal(df.citykey, g.id.to_numpy()[df.idx])
    np.testing.assert_array_equal(df.year, g.year.to_numpy()[df.idx])
    table = summarize(df, targets, fold)
    if write:
        table.to_csv(dst / "results.csv", index=False)
    compare(table, read(dst / "results.csv"), 1e-12)
    print(
        f"{spec}: {len(df):,} prediction rows and {len(table)} model summaries verified.",
        flush=True,
    )
    return table


def evaluation(raw, g, targets, cuts, out, *, write):
    cut_table = pd.DataFrame(
        [
            {"measure": k, **{f"cut_{i + 1}": c for i, c in enumerate(v)}}
            for k, v in cuts.items()
        ]
    )
    key = raw[["id", "year", "row", "SBM", "DDF", "label_SBM"]].copy()
    key["label_DDF"] = raw["label_DDF"]
    key["included"] = True
    key["idx"] = np.arange(len(g))
    if write:
        key.to_csv(out / "labels.csv", index=False)
        cut_table.to_csv(out / "cutoffs.csv", index=False)
    compare(read(out / "cutoffs.csv"), cut_table)
    compare(read(out / "labels.csv"), key.astype({"idx": "float64"}), 1.0e-10)
    tables = {
        spec: verify_prediction_tables(spec, g, targets, out / spec, write)
        for spec in ("random", "fix")
    }

    stat = tables["random"]
    xgb = stat[stat.classifier == "XGBoost"].set_index("measure")
    fields = ["AUC1", "AUC2", "AUC3", "AUC4", "AUC5", "macro_AUC"]
    panel = pd.DataFrame(
        {
            "SEPCR class": [f"Class {i}" for i in range(1, 6)] + ["Macro-AUC"],
            "Super-SBM": xgb.loc["SBM", fields].to_numpy(float),
            "DDF": xgb.loc["DDF", fields].to_numpy(float),
        }
    )
    path = out / "Table_D2_Panel_B.csv"
    if write:
        panel.to_csv(path, index=False, float_format="%.4f")
    compare(read(path), panel.round(4), 1.0e-12)
    df = read(out / "fix/predictions.csv.gz")
    part = df[(df.tag == "SBM") & (df.model == "XGBoost")]
    rows = []
    for k, block in part.groupby("fold"):
        p, r, f, _ = precision_recall_fscore_support(
            block.true, block.pred, average="weighted", zero_division=0
        )
        rows.append(
            dict(
                fold=str(k),
                accuracy=accuracy_score(block.true, block.pred),
                weighted_P=p,
                weighted_R=r,
                weighted_F1=f,
            )
        )
    result = pd.DataFrame(rows)
    result.loc[len(result)] = {
        "fold": "mean",
        **result.drop(columns="fold").mean().to_dict(),
    }
    path = out / "Table_D2_Panel_A.csv"
    if write:
        result.to_csv(path, index=False)
    compare(read(path), result, 1e-12)
    print("Jenks validation tables checked against regenerated model predictions.")
    print(panel.round(4).to_string(index=False), flush=True)


def check_curves(out):

    coords = read(out / "Fig7_ROC_coordinates.csv.gz")
    pred = read(out / "random/predictions.csv.gz")
    if set(coords.model) != set(models) or set(coords["class"]) != set(range(1, 6)):
        raise ValueError("Incorrect Figure 7 legend")
    n = 0
    for name in models:
        block = pred[(pred.tag == "SBM") & (pred.model == name)]
        for c in range(5):
            fpr, tpr, th = roc_curve(block.true == c + 1, block[f"score_{c + 1}"])
            arr = coords[(coords.model == name) & (coords["class"] == c + 1)]
            np.testing.assert_allclose(
                arr[["FPR", "TPR", "threshold"]],
                np.column_stack([fpr, tpr, th]),
                atol=1.0e-12,
                rtol=0.0,
            )
            n += len(arr)
    if n != len(coords):
        raise ValueError("Unexpected ROC rows")
    print(f"Figure 7: 30 ROC curves and {n:,} points verified.")
