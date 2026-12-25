import os

for key in [
    "OMP_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
]:
    os.environ[key] = "1"
import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sepcr_labels import read_panel, jenks_breaks
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.special import softmax
from scipy.stats import spearmanr
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import MinMaxScaler

ROOT = Path(__file__).resolve().parents[1]
FEATURES = [
    g + str(i)
    for g, n in zip("ABCDE", [5, 5, 5, 7, 5])
    for i in range(1, n + 1)
    if g + str(i) != "D1"
]
FOCUS = ["A1", "B4", "E3", "E5"]
PARAMS = dict(
    n_estimators=500,
    learning_rate=0.1,
    max_depth=6,
    min_child_weight=2,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    n_jobs=1,
    objective="multi:softprob",
)


def fit(task):
    number, tr, te, X, y, ids, edges = task
    assert not set(ids[tr]).intersection(ids[te])
    scaler = MinMaxScaler().fit(X[tr])
    clf = xgb.XGBClassifier(**PARAMS).fit(scaler.transform(X[tr]), y[tr])
    assert list(clf.classes_) == list(range(5))
    Z = scaler.transform(X[te])
    margin = clf.predict(Z, output_margin=True).astype(float)
    S = (
        clf.get_booster()
        .predict(
            xgb.DMatrix(Z, nthread=1),
            pred_contribs=True,
            approx_contribs=False,
            strict_shape=True,
        )
        .astype(float)
    )
    P = clf.predict_proba(Z).astype(float)
    err = np.abs(S.sum(axis=2) - margin).max()
    assert S.shape == (len(te), 5, 27) and err < 2e-4
    np.testing.assert_allclose(softmax(margin, axis=1), P, atol=1e-6)
    diff = {}
    for key, grid in edges.items():
        j = FEATURES.index(key[0])
        bins = np.searchsorted(grid[1:-1], X[te, j], side="left")
        A = np.vstack([X[te], X[te]])
        A[:, j] = np.r_[grid[bins], grid[bins + 1]]
        scores = clf.predict(scaler.transform(A), output_margin=True).astype(float)
        vals = np.c_[scores, 100 * softmax(scores, axis=1)]
        delta = vals[len(te) :] - vals[: len(te)]
        assert np.max(np.abs(delta[:, 5:].sum(1))) < 1e-9
        diff[key] = delta
    return number, te, S[:, :, :-1], P, err, diff


def main(args):
    out = Path(args.out)
    out.mkdir(exist_ok=True, parents=True)

    def write(name, df):
        pd.DataFrame(df).to_csv(
            out / (name + ".csv"), encoding="utf-8-sig", index=False
        )

    file = Path(args.input)
    print("input sha256", hashlib.sha256(file.read_bytes()).hexdigest(), flush=True)
    d = read_panel(file).sort_values(["id", "year"]).reset_index(drop=True)
    assert (
        d.id.nunique() == 274
        and len(d) == 4110
        and not d.duplicated(["id", "year"]).any()
    )
    X = d[FEATURES].to_numpy(float)
    ids = d.id.to_numpy()
    score = d.y.to_numpy(float)
    assert np.isfinite(X).all() and np.isfinite(score).all() and len(FEATURES) == 26

    br = np.r_[score.min(), jenks_breaks(score), score.max()]
    y = d.jenks_class.to_numpy() - 1
    print("Jenks", br, np.bincount(y), flush=True)
    write(
        "classes",
        [
            dict(
                level=c + 1,
                lower=br[c] if c else 0,
                upper=br[c + 1] if c < 4 else 1,
                n=sum(y == c),
                share=np.mean(y == c),
            )
            for c in range(5)
        ],
    )
    splits = list(
        GroupKFold(n_splits=5, shuffle=True, random_state=42).split(X, y, groups=ids)
    )
    edges = {
        (f, k): np.quantile(d[f], np.linspace(0, 1, k + 1))
        for f in FOCUS
        for k in [8, 10, 15, 20]
    }
    assert all(np.min(np.diff(v)) > 0 for v in edges.values())
    effect = {key: np.full((len(d), 10), np.nan) for key in edges}
    shap = np.full((len(d), 5, 26), np.nan)
    P = np.zeros((len(d), 5))
    fold = np.zeros(len(d), int)
    checks = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, te, S, pr, err, diff in pool.map(
            fit, [(i, tr, te, X, y, ids, edges) for i, (tr, te) in enumerate(splits, 1)]
        ):
            assert not fold[te].any()
            fold[te] = i
            shap[te] = S
            P[te] = pr
            for key, a in diff.items():
                effect[key][te] = a
            checks.append(
                dict(
                    fold=i,
                    validation_cities=len(set(ids[te])),
                    n=len(te),
                    train_city_overlap=0,
                    max_SHAP_error=err,
                    **{f"n_class_{k + 1}": sum(y[te] == k) for k in range(5)},
                )
            )
            print("Fold", i, "complete", flush=True)
    assert np.isfinite(shap).all() and (fold > 0).all()
    write("folds", checks)
    pred = d[["year", "id"]].copy()
    pred["SEPCR"] = score
    pred["Jenks5"] = y + 1
    pred["fold"] = fold
    for c in range(5):
        pred[f"p_{c + 1}"] = P[:, c]
    write("oof_predictions", pred)
    np.savez_compressed(
        out / "oof.npz",
        id=ids,
        year=d.year.to_numpy(),
        fold=fold,
        classes=y + 1,
        features=np.array(FEATURES),
        shap=shap,
        probability=P,
    )

    imp = []
    for i in range(6):
        mask = fold == i if i else fold > 0
        a = np.abs(shap[mask]).mean(axis=0)
        for c, m in enumerate([a.mean(0), *list(a)]):
            ranks = pd.Series(m).rank(ascending=False, method="min").astype(int)
            for j, f in enumerate(FEATURES):
                imp.append(
                    dict(fold=i, level=c, feature=f, mean_abs=m[j], rank=ranks[j])
                )
    write("importance", imp)
    diag = []
    profiles = []
    points = []
    for (f, k), delta in effect.items():
        grid = edges[f, k]
        j = FEATURES.index(f)
        b = np.searchsorted(grid[1:-1], X[:, j], side="left")
        n = np.bincount(b, minlength=k)
        assert n.min() > 0 and np.isfinite(delta).all()
        avg = np.stack([delta[b == g].mean(0) for g in range(k)])
        acc = np.vstack([np.zeros(10), avg.cumsum(0)])
        h = acc - np.average(acc[1:], axis=0, weights=n)
        assert np.max(np.abs(h[:, 5:].sum(1))) < 1e-9
        np.testing.assert_allclose(np.average(h[1:], axis=0, weights=n), 0, atol=1e-10)
        for c in range(5):
            mu = np.array([shap[b == g, c, j].mean() for g in range(k)])
            z = (h[1:, c] + h[:-1, c]) / 2
            rho = spearmanr(mu, z).statistic
            diag.append(
                dict(
                    feature=f, level=c + 1, bins=k, rho=rho, min_n=min(n), max_n=max(n)
                )
            )
            for q in range(k):
                profiles.append(
                    dict(
                        feature=f,
                        level=c + 1,
                        bins=k,
                        group=q + 1,
                        n=n[q],
                        left=grid[q],
                        right=grid[q + 1],
                        TreeSHAP=mu[q],
                        ALE_mean_endpoints=z[q],
                    )
                )
            for q in range(k + 1):
                points.append(
                    dict(
                        feature=f,
                        level=c + 1,
                        bins=k,
                        percentile=100 * q / k,
                        x=grid[q],
                        ALE_probability_pp=h[q, c + 5],
                        ALE_raw=h[q, c],
                    )
                )
    write("sensitivity", diag)
    write("profiles", profiles)
    write("ALE", points)
    ds = pd.DataFrame(diag)
    r = ds.query("bins==10").pivot(index="feature", columns="level", values="rho")
    print("Main results\n", r.to_string())
    write("Table_C1", r.add_prefix("Class_").reset_index())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, default=ROOT.parent / "data" / "source.xlsx")
    p.add_argument("--out", type=Path, default=ROOT / "outputs" / "ale")
    p.add_argument("--workers", type=int, default=3)
    main(p.parse_args())
