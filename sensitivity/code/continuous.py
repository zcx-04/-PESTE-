import os

for key in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[key] = "1"
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sepcr_labels import FEATURES, read_panel


def run(path, out):
    out.mkdir(exist_ok=True, parents=True)
    d = read_panel(path).rename(columns={"y": "SEPCR"})
    d.groupby("jenks_class").SEPCR.agg(["min", "max", "count"]).reset_index().to_csv(
        out / "class_check.csv", index=False
    )

    xnames = FEATURES
    d = d.sort_values(["id", "year"]).reset_index(drop=True)
    y = d.SEPCR.to_numpy()
    X = d[xnames].to_numpy()
    g = d.id.to_numpy()
    corr = d[xnames].corr("spearman")
    corr.to_csv(out / "predictors_spearman.csv")
    focus = ["B4", "A1", "E3", "E5"]
    pairs = [(a, corr[a].drop(a).abs().idxmax()) for a in focus]
    print(
        "Selected pairs for supplementary joint permutations",
        [(a, b, round(corr.loc[a, b], 4)) for a, b in pairs],
    )
    blocks = [[j] for j in xnames] + [list(p) for p in pairs]
    repeats = 20
    seed = 42
    splitter = GroupKFold(n_splits=5, shuffle=True, random_state=seed)
    pred = np.full(len(g), np.nan)
    fold_ids = np.zeros(len(g), dtype=int)
    rows = []
    scores = []
    ny = d.year.nunique()
    for f, (tr, te) in enumerate(splitter.split(X, y, groups=g), 1):
        assert len(set(g[tr]) & set(g[te])) == 0
        tr, te = np.sort(tr), np.sort(te)
        mdl = HistGradientBoostingRegressor(
            loss="squared_error",
            learning_rate=0.07,
            max_iter=150,
            max_leaf_nodes=15,
            min_samples_leaf=20,
            l2_regularization=1.0,
            early_stopping=False,
            random_state=seed,
        )
        mdl.fit(X[tr], y[tr])
        base = mdl.predict(X[te])
        pred[te] = base
        fold_ids[te] = f
        err = mean_squared_error(y[te], base)
        scores.append(
            [
                f,
                len(te),
                len(te) // ny,
                err,
                mean_absolute_error(y[te], base),
                r2_score(y[te], base),
            ]
        )
        rng = np.random.default_rng(1000 + f)

        loc = np.arange(len(te)).reshape(-1, ny)
        shuf = np.stack(
            [loc[rng.permutation(len(loc))].ravel() for _ in range(repeats)]
        )
        assert (d.year.to_numpy()[te][shuf] == d.year.to_numpy()[te]).all()
        xt = X[te]
        for group in blocks:
            pos = [xnames.index(c) for c in group]
            z = np.tile(xt, (repeats, 1))
            z[:, pos] = xt[shuf.ravel()][:, pos]
            yp = mdl.predict(z).reshape(repeats, -1)
            delta = np.mean((y[te][None, :] - yp) ** 2, axis=1) - err
            for m, change in enumerate(delta, 1):
                rows.append((f, m, len(te), "+".join(group), len(pos), change))
        print("fold", f, scores[-1], flush=True)
    assert np.isfinite(pred).all()
    d[["id", "year", "SEPCR"]].assign(fold=fold_ids, prediction=pred).to_csv(
        out / "oof.csv", index=False
    )
    score = pd.DataFrame(scores, columns=["fold", "n", "cities", "mse", "mae", "r2"])
    score.loc[len(score)] = [
        "pooled",
        len(y),
        d.id.nunique(),
        mean_squared_error(y, pred),
        mean_absolute_error(y, pred),
        r2_score(y, pred),
    ]
    score.to_csv(out / "scores.csv", index=False)
    detail = pd.DataFrame(
        rows, columns=["fold", "repeat", "n", "variable", "size", "mse_increase"]
    )
    detail.to_csv(out / "permutation_repeats.csv", index=False)
    summary = (
        detail.groupby(["variable", "size", "fold"])
        .mse_increase.mean()
        .unstack()
        .reset_index()
    )
    summary["delta_mse"] = np.average(
        summary[[1, 2, 3, 4, 5]], axis=1, weights=score.n.iloc[:5]
    )
    summary["pct_mse_increase"] = summary.delta_mse * 100 / score.mse.iloc[-1]
    summary["folds_positive"] = (summary[[1, 2, 3, 4, 5]] > 0).sum(axis=1)
    summary["rank_single"] = summary.delta_mse.where(summary["size"] == 1).rank(
        ascending=False
    )
    summary = summary.sort_values(["size", "delta_mse"], ascending=[True, False])
    summary.to_csv(out / "importance.csv", index=False)
    print(score)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("workbook", type=Path)
    ap.add_argument("--out", type=Path, default=Path("results"))
    args = ap.parse_args()
    run(args.workbook, args.out)
