from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
)

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sepcr_labels import read_panel

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "outputs"
REF = BASE / "reference"


def frame_check(file, other):
    pd.testing.assert_frame_equal(
        pd.read_csv(file),
        pd.read_csv(other),
        check_dtype=False,
        rtol=1e-8,
        atol=1e-9,
        obj=str(file.name),
    )


def describe():
    run = OUT / "ale"
    pred = pd.read_csv(run / "oof_predictions.csv", float_precision="round_trip")
    assert len(pred) == 4110 and pred.groupby("id").fold.nunique().eq(1).all()
    panel = read_panel().sort_values(["id", "year"]).reset_index(drop=True)
    np.testing.assert_array_equal(panel[["id", "year"]], pred[["id", "year"]])
    np.testing.assert_allclose(panel.y, pred.SEPCR, rtol=0, atol=1e-15)
    p = pred[[f"p_{j}" for j in range(1, 6)]].to_numpy()
    np.testing.assert_allclose(p.sum(1), 1, atol=1e-6)
    y = pred.Jenks5.to_numpy()
    yp = p.argmax(1) + 1
    rows = []
    for fold in range(6):
        ix = np.where(pred.fold == fold)[0] if fold else np.arange(len(y))
        auc = [roc_auc_score(y[ix] == k, p[ix, k - 1]) for k in range(1, 6)]
        rows.append(
            dict(
                fold=fold,
                n=len(ix),
                accuracy=accuracy_score(y[ix], yp[ix]),
                balanced_accuracy=balanced_accuracy_score(y[ix], yp[ix]),
                macro_F1=f1_score(y[ix], yp[ix], average="macro"),
                macro_AUC_ovr=np.mean(auc),
                AUC_5=auc[4],
                class5_recall=np.mean(yp[ix][y[ix] == 5] == 5),
            )
        )
    pd.DataFrame(rows).to_csv(run / "metrics.csv", index=False)
    for f in (REF / "ale").glob("*.csv"):
        frame_check(f, run / f.name)
    with np.load(run / "oof.npz") as pack:
        for field in ("year", "id", "fold"):
            np.testing.assert_array_equal(pred[field], pack[field])
        np.testing.assert_array_equal(y, pack["classes"])
        np.testing.assert_array_equal(p, pack["probability"])
        w = pd.DataFrame(np.abs(pack["shap"]).mean(axis=1), columns=pack["features"])
    assert w.shape == (4110, 26) and np.isfinite(w).all().all()
    rank = w.mean().sort_values(ascending=False)
    overall = (
        pd.read_csv(run / "importance.csv")
        .query("fold==0 and level==0")
        .set_index("feature")
    )
    np.testing.assert_allclose(rank, overall.loc[rank.index, "mean_abs"])
    out = panel[["id", "city", "year", "y"]].copy()
    np.testing.assert_array_equal(panel.jenks_class, y)
    out["Jenks5"] = y
    out["fold"] = pred.fold
    out.to_csv(OUT / "labels.csv", index=False, encoding="utf-8-sig")
    levels = pd.crosstab(panel.year, y).reindex(columns=range(1, 6), fill_value=0)
    levels["high_pct"] = 100 * (levels[4] + levels[5]) / levels.sum(axis=1)
    levels["mean_SEPCR"] = panel.groupby("year").y.mean()
    levels.to_csv(OUT / "annual.csv")
    corr = panel[
        [f"{g}{j}" for g, n in zip("ABCDE", [5, 5, 5, 7, 5]) for j in range(1, n + 1)]
    ].corr()
    corr.to_csv(OUT / "pearson_27.csv")
    assert (np.triu(abs(corr.to_numpy()), 1) > 0.8).sum() == 1 and abs(
        corr.loc["D1", "B3"]
    ) > 0.8
    held = pd.read_csv(BASE.parent / "holdout/reference/importance.csv").set_index(
        "feature"
    )
    ref = (100 * held.all_classes / held.all_classes.sum()).to_frame("share_pct")
    assert set(ref.index) == set(rank.index)
    comp = ref.rename(columns={"share_pct": "random_jenks_pct"})
    comp["random_jenks_rank"] = comp.random_jenks_pct.rank(ascending=False).astype(int)
    comp["jenks_oof_pct"] = 100 * rank / rank.sum()
    comp["jenks_oof_rank"] = rank.rank(ascending=False).astype(int)
    comp["change_pp"] = comp.jenks_oof_pct - comp.random_jenks_pct
    comp.to_csv(OUT / "random_jenks_comparison.csv")
    dims = comp.groupby(comp.index.str[0]).jenks_oof_pct.agg(["size", "sum", "mean"])
    dims.columns = ["predictors", "total_pct", "per_predictor_pct"]
    dims.to_csv(OUT / "dimensions.csv")
    np.testing.assert_allclose(dims.total_pct.sum(), 100)
    return pred


def check_models(pred):
    for scheme in ("Jenks",):
        for f in (REF / scheme).glob("*.csv"):
            frame_check(f, OUT / scheme / f.name)
    df = pd.read_csv(OUT / "Jenks/oof_probabilities.csv").query("model=='reference'")
    np.testing.assert_array_equal(df.actual, pred.Jenks5)
    np.testing.assert_array_equal(df.fold, pred.fold)
    np.testing.assert_allclose(
        df[[f"p{i}" for i in range(1, 6)]],
        pred[[f"p_{i}" for i in range(1, 6)]],
        atol=1e-10,
    )
    detail = pd.read_csv(
        OUT / "benchmark_predictions.csv.gz", float_precision="round_trip"
    )
    summary = pd.read_csv(OUT / "benchmark_summary.csv")
    assert len(summary) == 18 and len(detail) == 9 * (4110 + 822)
    for rec in summary.itertuples():
        v = detail[(detail.model == rec.model) & (detail.design == rec.design)]
        assert v["row"].is_unique and len(v) == rec.n
        score = v[[f"score_{i}" for i in range(1, 6)]].to_numpy()
        auc = np.mean(
            [roc_auc_score(v.actual == j, score[:, j - 1]) for j in range(1, 6)]
        )
        np.testing.assert_allclose(
            [
                auc,
                (v.actual == v.pred).mean(),
                f1_score(v.actual, v.pred, average="macro"),
            ],
            [rec.macro_auc, rec.accuracy, rec.macro_f1],
            atol=1e-12,
            rtol=1e-12,
        )
        if rec.design == "city_global_jenks":
            assert v.groupby("id").fold.nunique().eq(1).all()
            vv = v.sort_values(["id", "year"])
            np.testing.assert_array_equal(vv.actual, pred.Jenks5)
            if rec.model == "XGB":
                np.testing.assert_allclose(
                    vv[[f"score_{i}" for i in range(1, 6)]],
                    pred[[f"p_{i}" for i in range(1, 6)]],
                    atol=1e-9,
                )
        else:
            assert v.year.min() == 2020 and v.year.max() == 2022
    checks = json.loads((OUT / "design.json").read_text())
    reference = json.loads((REF / "design.json").read_text())
    for name in reference:
        if name.startswith("B1_B2") or name == "jenks_bounds":
            np.testing.assert_allclose(checks[name], reference[name], atol=1e-12)
        else:
            assert checks[name] == reference[name], name
    r = pd.read_csv(OUT / "ale/profiles.csv")
    sensitivity = pd.read_csv(OUT / "ale/sensitivity.csv").set_index(
        ["feature", "level", "bins"]
    )
    for key, v in r.groupby(["feature", "level", "bins"]):
        assert len(v) == key[2] and v.n.sum() == 4110
        np.testing.assert_allclose(
            spearmanr(v.TreeSHAP, v.ALE_mean_endpoints).statistic,
            sensitivity.loc[key, "rho"],
        )
    print(
        "Verified OOF predictions, 18 classifier comparisons, omissions, and class-specific ALE."
    )


if __name__ == "__main__":
    check_models(describe())
