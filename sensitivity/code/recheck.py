import os

for k in [
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
]:
    os.environ[k] = "1"
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import MinMaxScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sepcr_labels import FEATURES as COLS, read_panel

OUT = Path(__file__).resolve().parents[1] / "outputs" / "seeds"
PARAM = dict(
    n_estimators=500,
    max_depth=6,
    learning_rate=0.1,
    min_child_weight=2,
    subsample=0.8,
    colsample_bytree=0.8,
    objective="multi:softprob",
    n_jobs=1,
)
FOCUS = ["A1", "A4", "B3", "B4", "C5", "C4", "D7", "D2", "E3", "E5"]
MAIN = ["A1", "B4", "E3", "E5"]


def write(df, n):
    df.to_csv(OUT / (n + ".csv"), index=False, encoding="utf-8-sig")


def fit(q):
    mo, tr, te, V, y, js, cols, grid, doshap = q
    sc = MinMaxScaler().fit(V[tr])
    m = xgb.XGBClassifier(**PARAM, random_state=mo).fit(sc.transform(V[tr]), y[tr])
    assert list(m.classes_) == list(range(5))
    W = V[te]
    Z = sc.transform(W)
    p = m.predict_proba(Z)
    a = {}
    for j in js:
        idx = cols.index(j)
        edges = grid[j]
        b = np.searchsorted(edges[1:-1], W[:, idx], side="left")
        x = np.vstack([W, W])
        x[:, idx] = np.r_[edges[b], edges[b + 1]]
        r = m.predict(sc.transform(x), output_margin=True).astype("float64")
        t = np.exp(r - r.max(axis=1, keepdims=True))
        t /= t.sum(axis=1, keepdims=True)
        h = np.c_[t * 100, r]
        diff = h[len(te) :] - h[: len(te)]
        a[j] = np.c_[b, diff]
    sv = None
    if doshap:
        sh = m.get_booster().predict(
            xgb.DMatrix(Z, nthread=1), pred_contribs=True, strict_shape=True
        )
        np.testing.assert_allclose(
            sh.sum(axis=2), m.predict(Z, output_margin=True), atol=0.0002
        )
        sv = sh[:, :, :-1]
    return te, p, a, sv


def main(path, workers):
    OUT.mkdir(exist_ok=True, parents=True)
    d = read_panel(path).sort_values(["id", "year"]).reset_index(drop=True)
    assert len(d) == 4110 and d.id.nunique() == 274 and np.isfinite(d[COLS]).all().all()
    ids = d.id.to_numpy()
    y = d["jenks_class"].to_numpy(dtype=int) - 1
    np.testing.assert_array_equal(np.bincount(y), [634, 1533, 1158, 628, 157])

    grid = {f: np.quantile(d[f], np.linspace(0, 1, 11)) for f in FOCUS}
    rho = d[COLS].corr("spearman")
    r = d[COLS].corr()
    write(
        pd.DataFrame(
            [
                dict(x=i, y=j, Pearson=r.at[i, j], Spearman=rho.at[i, j])
                for i in COLS
                for j in COLS
                if i < j
            ]
        ),
        "correlations",
    )


    variants = [
        "none",
        "B3+C5",
        "B3",
        "B2",
        "B5",
        "E4",
        "B4",
        "B3+C4+C5+E4",
        "B5+C2+C4+E5",
    ]
    tasks = [(42, 42, o) for o in variants] + [
        (a, b, o)
        for seed in [43, 44, 45, 46]
        for a, b in [(seed, 42), (42, seed)]
        for o in ["none", "B3+C5"]
    ]
    start = time.time()
    perf = []
    curves = []
    ranks = []
    shapes = []
    probas = []
    fold_ids = []
    with ProcessPoolExecutor(max_workers=workers) as pool:

        queued = []
        for sp, mo, omit in tasks:
            cols = [f for f in COLS if f not in omit.split("+")]
            if len(cols) == 22:
                assert (
                    rho.loc[cols, cols] - np.eye(len(cols))
                ).abs().to_numpy().max() <= 0.8
            doshap = sp == 42 and mo == 42
            js = [f for f in (FOCUS if doshap else MAIN) if f in cols]
            V = d[cols].to_numpy(float)
            cv = list(
                GroupKFold(5, shuffle=True, random_state=sp).split(d, y, groups=ids)
            )
            assert all(not set(ids[tr]).intersection(ids[te]) for tr, te in cv)
            split_ids = np.zeros(len(d), dtype=np.uint8)
            futures = []
            for fold, (tr, te) in enumerate(cv, 1):
                split_ids[te] = fold
                futures.append(
                    pool.submit(fit, (mo, tr, te, V, y, js, cols, grid, doshap))
                )
            assert split_ids.min() == 1
            fold_ids.append(split_ids)
            queued.append((sp, mo, omit, cols, js, doshap, futures))
        for sp, mo, omit, cols, js, doshap, futures in queued:
            p = np.full((len(d), 5), np.nan)
            sv = np.full((len(d), 5, len(cols)), np.nan)
            raw = {j: np.full((len(d), 11), np.nan) for j in js}
            for future in futures:
                te, z, a, s = future.result()
                p[te] = z
                if doshap:
                    sv[te] = s
                for j in js:
                    raw[j][te] = a[j]
            assert np.isfinite(p).all()
            p /= p.sum(axis=1, keepdims=True)
            probas.append(p)
            info = dict(split_seed=sp, model_seed=mo, omitted=omit)
            perf.append(
                dict(
                    **info,
                    k=len(cols),
                    accuracy=accuracy_score(y, p.argmax(1)),
                    macro_auc=roc_auc_score(y, p, multi_class="ovr", average="macro"),
                    auc5=roc_auc_score(y == 4, p[:, 4]),
                    logloss=log_loss(y, p),
                    max_abs_spearman=(rho.loc[cols, cols] - np.eye(len(cols)))
                    .abs()
                    .to_numpy()
                    .max(),
                )
            )
            if doshap:
                assert np.isfinite(sv).all()
                ia = np.abs(sv).mean(axis=(0, 1))
                ic = np.abs(sv[:, 4]).mean(axis=0)
                z = pd.DataFrame(
                    dict(
                        **info,
                        feature=cols,
                        importance=ia,
                        share=ia / ia.sum(),
                        importance5=ic,
                    )
                )
                z["rank_all"] = z.importance.rank(ascending=False, method="min").astype(
                    int
                )
                z["rank5"] = z.importance5.rank(ascending=False, method="min").astype(
                    int
                )
                ranks.append(z)
            for j in js:
                a = raw[j]
                assert np.isfinite(a).all()
                b = a[:, 0].astype(int)
                n = np.bincount(b)
                assert len(n) == 10 and n.min() > 0
                diffs = np.stack([a[b == g, 1:].mean(axis=0) for g in range(10)])
                cum = np.vstack([np.zeros(10), diffs.cumsum(axis=0)])
                h = cum - np.average(cum[1:], weights=n, axis=0)
                assert np.abs(h[:, :5].sum(1)).max() < 1e-7
                for k in range(5):
                    curves.append(
                        pd.DataFrame(
                            dict(
                                **info,
                                feature=j,
                                cls=k + 1,
                                pct=np.arange(11) * 10,
                                x=grid[j],
                                ALE_pp=h[:, k],
                                ALE_margin=h[:, k + 5],
                            )
                        )
                    )
                    if doshap:
                        s = sv[:, k, cols.index(j)]
                        sm = np.array([s[b == g].mean() for g in range(10)])
                        shapes.append(
                            pd.DataFrame(
                                dict(
                                    **info,
                                    feature=j,
                                    cls=k + 1,
                                    decile=np.arange(1, 11),
                                    n=n,
                                    SHAP_mean_margin=sm,
                                    ALE_avg_endpoints_margin=(
                                        h[:-1, k + 5] + h[1:, k + 5]
                                    )
                                    / 2,
                                )
                            )
                        )
            write(pd.DataFrame(perf), "performance")
            write(pd.concat(curves, ignore_index=True), "profiles")
            if doshap:
                write(pd.concat(ranks, ignore_index=True), "importance")
                write(pd.concat(shapes, ignore_index=True), "SHAP_ALE")
            print(
                "elapsed",
                round(time.time() - start, 2),
                info,
                "AUC5",
                round(perf[-1]["auc5"], 4),
                flush=True,
            )

    np.savez_compressed(
        OUT / "oof.npz",
        id=ids,
        year=d.year.to_numpy(),
        jenks_class=y + 1,
        split_seed=np.array([s for s, _, _ in tasks]),
        model_seed=np.array([m for _, m, _ in tasks]),
        omitted=np.array([o for _, _, o in tasks]),
        fold=np.stack(fold_ids),
        probability=np.stack(probas),
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 3)
