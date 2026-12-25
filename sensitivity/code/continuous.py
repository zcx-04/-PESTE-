import os

for key in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[key] = "1"
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn import __version__ as sklearn_version
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold


def fisher_jenks(v, k=5):

    v = np.sort(v)
    n = len(v)
    s = np.r_[0.0, v.cumsum()]
    q = np.r_[0.0, (v * v).cumsum()]
    best = np.full((k + 1, n + 1), np.inf)
    best[0, 0] = 0
    prev = np.full((k + 1, n + 1), -1, int)
    for g in range(1, k + 1):
        for j in range(g, n + 1):
            i = np.arange(g - 1, j)
            loss = best[g - 1, i] + q[j] - q[i] - (s[j] - s[i]) ** 2 / (j - i)
            t = np.argmin(loss)
            best[g, j] = loss[t]
            prev[g, j] = i[t]
    j = n
    end = []
    for g in range(k, 0, -1):
        end.append(j)
        j = prev[g, j]
    cuts = v[np.array(sorted(end))[:-1] - 1]
    label = np.searchsorted(cuts, v, side="left")
    sse = sum(((v[label == a] - v[label == a].mean()) ** 2).sum() for a in range(k))
    assert np.isclose(sse, best[k, n])
    return cuts


def run(path, out):
    out.mkdir(exist_ok=True, parents=True)
    d = pd.read_excel(path, sheet_name=0)
    assert list(d.columns[:6]) == ["year", "id", "city", "y", "y.1", "y.2"]
    d = d.rename(columns={"y": "SEPCR", "y.1": "level", "y.2": "copy"})
    assert (d.SEPCR == d["copy"]).all()
    assert not d.duplicated(["id", "year"]).any()
    assert (d.groupby("id").size() == d.year.nunique()).all()
    xnames = [c for c in d.columns[6:] if c != "D1"]
    assert len(xnames) == 26
    y = d.SEPCR.to_numpy()
    v = d.level.notna().to_numpy()
    print("versions", np.__version__, pd.__version__, sklearn_version)
    print(
        "panel size, cities, duplicate y, known classes",
        len(d),
        d.id.nunique(),
        (d.SEPCR == d["copy"]).sum(),
        v.sum(),
    )
    print("missing label at Excel row(s)", list(d.index[~v] + 2))
    print("observed class bounds")
    print(d.groupby("level").SEPCR.agg(["min", "max", "count"]))
    checks = []
    for name, b, side in [
        ("printed_figure3", [0.35, 0.40, 0.44, 0.51], "right"),
        ("one_compatible_set", [0.354, 0.396, 0.444, 0.510], "right"),
        ("pooled_fisher_jenks", fisher_jenks(y), "left"),
    ]:
        pred = np.searchsorted(b, y, side=side) + 1
        errors = np.sum(pred[v] != d.level.values[v])
        print(name, b, errors)
        checks.append([name, *b, side, errors, *np.bincount(pred[v], minlength=6)[1:]])
    pd.DataFrame(
        checks,
        columns=[
            "rule",
            "break1",
            "break2",
            "break3",
            "break4",
            "searchsorted_side",
            "disagreements",
            "n1",
            "n2",
            "n3",
            "n4",
            "n5",
        ],
    ).to_csv(out / "class_check.csv", index=False)
    print("candidate empirical quintiles", np.quantile(y, [0.2, 0.4, 0.6, 0.8]))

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
