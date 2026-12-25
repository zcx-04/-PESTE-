import argparse
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import (
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE / "code")]
from sepcr_labels import FEATURES, SOURCE, read_panel
from summarize_checks import summaries

OUT = HERE / "outputs"
REG = OUT / "continuous"
SEEDS = OUT / "seeds"
GROUPED = HERE.parent / "grouped" / "reference" / "ale"
KEYS = ["split_seed", "model_seed", "omitted"]


def fold_numbers(d, seed):
    ids = np.zeros(len(d), dtype=int)
    cv = GroupKFold(n_splits=5, shuffle=True, random_state=seed)
    for fold, (_, te) in enumerate(cv.split(d, groups=d.id), 1):
        ids[te] = fold
    return ids


def same_frame(actual, expected):
    pd.testing.assert_frame_equal(
        actual, expected, check_dtype=False, rtol=1e-8, atol=1e-10
    )


def continuous_check(d, folds):
    for f in ["scores.csv", "importance.csv"]:
        same_frame(pd.read_csv(REG / f), pd.read_csv(HERE / "reference" / f))
    bounds = d.groupby("jenks_class").y.agg(["min", "max", "count"]).reset_index()
    same_frame(pd.read_csv(REG / "class_check.csv"), bounds)
    oof = pd.read_csv(REG / "oof.csv")
    same_frame(
        oof[["id", "year", "SEPCR"]],
        d[["id", "year", "y"]].rename(columns={"y": "SEPCR"}),
    )
    np.testing.assert_array_equal(oof.fold, folds[42])
    for score in pd.read_csv(REG / "scores.csv").itertuples():
        rows = oof if score.fold == "pooled" else oof[oof.fold == int(score.fold)]
        y, pred = rows.SEPCR, rows.prediction
        np.testing.assert_allclose(
            [
                len(rows),
                rows.id.nunique(),
                mean_squared_error(y, pred),
                mean_absolute_error(y, pred),
                r2_score(y, pred),
            ],
            [score.n, score.cities, score.mse, score.mae, score.r2],
            atol=1e-12,
        )


def classification_check(d, folds):
    perf = pd.read_csv(SEEDS / "performance.csv")
    y = d.jenks_class.to_numpy() - 1
    np.testing.assert_array_equal(np.bincount(y), [634, 1533, 1158, 628, 157])
    if len(perf) != 25 or perf.duplicated(KEYS).any():
        raise ValueError("Expected 25 distinct model configurations.")
    with np.load(SEEDS / "oof.npz", allow_pickle=False) as z:
        for key in ["id", "year", "jenks_class"]:
            np.testing.assert_array_equal(z[key], d[key])
        for key in KEYS:
            np.testing.assert_array_equal(z[key], perf[key])
        p, fold = z["probability"], z["fold"]
    if (
        p.shape != (25, len(d), 5)
        or not np.isfinite(p).all()
        or p.min() < 0
        or p.max() > 1
    ):
        raise ValueError("Invalid out-of-fold class probabilities.")
    np.testing.assert_allclose(p.sum(axis=2), 1, atol=1e-12)
    for r in perf.itertuples():
        np.testing.assert_array_equal(fold[r.Index], folds[r.split_seed])
        cols = [c for c in FEATURES if c not in r.omitted.split("+")]
        pred = p[r.Index]
        auc = [roc_auc_score(y == k, pred[:, k]) for k in range(5)]
        np.testing.assert_allclose(
            [
                len(cols),
                np.mean(pred.argmax(1) == y),
                np.mean(auc),
                auc[-1],
                log_loss(y, pred),
            ],
            [r.k, r.accuracy, r.macro_auc, r.auc5, r.logloss],
            rtol=1e-10,
            atol=1e-12,
        )
    base = perf.query(
        "split_seed == 42 and model_seed == 42 and omitted == 'none'"
    ).iloc[0]
    grouped = pd.read_csv(GROUPED / "metrics.csv").query("fold == 0").iloc[0]
    np.testing.assert_allclose(
        [base.accuracy, base.macro_auc, base.auc5],
        [grouped.accuracy, grouped.macro_AUC_ovr, grouped.AUC_5],
        atol=1e-10,
    )


def explanations_check():
    imp = pd.read_csv(SEEDS / "importance.csv")
    np.testing.assert_allclose(imp.groupby("omitted").share.sum(), 1, atol=1e-10)
    base = imp[imp.omitted == "none"].set_index("feature").loc[FEATURES]
    other = pd.read_csv(GROUPED / "importance.csv").query("fold == 0")
    for level, column in [(0, "importance"), (5, "importance5")]:
        reference = other[other.level == level].set_index("feature")
        np.testing.assert_allclose(
            base[column], reference.loc[FEATURES, "mean_abs"], atol=1e-10
        )
    key = KEYS + ["feature", "pct"]
    grid = pd.read_csv(SEEDS / "profiles.csv")
    curves = grid.pivot(index=key, columns="cls", values="ALE_pp")
    np.testing.assert_array_equal(curves.columns, np.arange(1, 6))
    np.testing.assert_allclose(curves.sum(axis=1, skipna=False), 0, atol=1e-8)

    baseline = grid.query(
        "split_seed == 42 and model_seed == 42 and omitted == 'none'"
    ).set_index(["feature", "cls", "pct"])
    reference = (
        pd.read_csv(GROUPED / "ALE.csv")
        .query("bins == 10")
        .set_index(["feature", "level", "percentile"])
    )
    np.testing.assert_allclose(
        baseline.loc[reference.index, ["x", "ALE_pp", "ALE_margin"]],
        reference[["x", "ALE_probability_pp", "ALE_raw"]],
        atol=1e-9,
    )
    shapes = (
        pd.read_csv(SEEDS / "SHAP_ALE.csv")
        .query("omitted == 'none'")
        .set_index(["feature", "cls", "decile"])
    )
    reference = (
        pd.read_csv(GROUPED / "profiles.csv")
        .query("bins == 10")
        .set_index(["feature", "level", "group"])
    )
    np.testing.assert_allclose(
        shapes.loc[
            reference.index, ["n", "SHAP_mean_margin", "ALE_avg_endpoints_margin"]
        ],
        reference[["n", "TreeSHAP", "ALE_mean_endpoints"]],
        atol=1e-9,
    )
    for name, frame in summaries().items():
        same_frame(pd.read_csv(SEEDS / (name + ".csv")), frame)
        if name == "method_comparison" and not frame.n.eq(4110).all():
            raise ValueError("Incomplete SHAP/ALE profiles.")
        if name == "seed_comparison" and not frame.n.eq(5).all():
            raise ValueError("Incomplete seed runs.")


def audit():
    d = read_panel(SOURCE).sort_values(["id", "year"]).reset_index(drop=True)
    folds = {seed: fold_numbers(d, seed) for seed in range(42, 47)}
    continuous_check(d, folds)
    classification_check(d, folds)
    explanations_check()
    print(
        "Verified 25 Jenks classification runs, city folds, SHAP/ALE and continuous regression."
    )


def run(name, *args):
    subprocess.run(
        [sys.executable, str(HERE / "code" / (name + ".py")), *map(str, args)],
        check=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Run or verify the Jenks classification sensitivity analyses and continuous regression.')
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if not args.check_only:
        run("continuous", SOURCE, "--out", REG)
        run("recheck", SOURCE, args.workers)
        run("summarize_checks")
    audit()
