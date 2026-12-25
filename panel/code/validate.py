import os

for k in (
    "OMP_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLAS_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
):
    os.environ[k] = "1"
import argparse
import hashlib
import json
import platform
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from time import time

import jenkspy
import lightgbm
import numpy as np
import openpyxl
import pandas as pd
import scipy
import sklearn
import xgboost
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold, train_test_split
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1] / "outputs"
OUT = ROOT / "results"
AUD = ROOT / "audit"
OUT.mkdir(exist_ok=True, parents=True)
AUD.mkdir(exist_ok=True)
COLS = [f"{g}{i}" for g, n in zip("ABCDE", [5, 5, 5, 7, 5]) for i in range(1, n + 1)]
SEED = 42

G = {
    "XGB": [
        dict(
            n_estimators=n,
            max_depth=d,
            learning_rate=lr,
            min_child_weight=m,
            subsample=0.8,
            colsample_bytree=0.8,
        )
        for n, d, lr, m in [
            (500, 6, 0.1, 2),
            (100, 3, 0.05, 5),
            (200, 4, 0.05, 2),
            (200, 6, 0.1, 5),
        ]
    ],
    "RF": [
        dict(
            n_estimators=n,
            max_depth=d,
            min_samples_split=5,
            min_samples_leaf=leaf,
            max_features=mf,
        )
        for n, d, leaf, mf in [
            (500, 20, 2, 0.5),
            (500, 30, 3, 0.5),
            (250, 10, 5, "sqrt"),
            (250, 15, 2, "sqrt"),
        ]
    ],
    "DT": [
        dict(max_depth=d, min_samples_split=s, min_samples_leaf=l)
        for d, s, l in [(20, 5, 2), (5, 10, 5), (10, 10, 5), (15, 5, 3)]
    ],
    "LGBM": [
        dict(
            n_estimators=n,
            max_depth=d,
            learning_rate=lr,
            num_leaves=leaves,
            min_child_samples=m,
            subsample=0.8,
            subsample_freq=f,
            colsample_bytree=0.8,
        )
        for n, d, lr, leaves, m, f in [
            (200, 3, 0.1, 31, 20, 0),
            (100, 3, 0.05, 7, 30, 1),
            (200, 5, 0.05, 15, 20, 1),
            (300, 6, 0.05, 31, 30, 1),
        ]
    ],
    "SVM": [
        dict(kernel="rbf", C=c, gamma=g)
        for c, g in [(1.0, "scale"), (0.1, "scale"), (10.0, "scale"), (1.0, 0.1)]
    ],
    "L1": [dict(C=c) for c in (1.0, 0.1, 0.5, 5.0)],
    "LinearSVC": [dict(kernel="linear", C=1.0)],
}


def model(k, i):
    p = G[k][i]
    if k == "RF":
        return RandomForestClassifier(**p, random_state=42, n_jobs=1)
    if k == "DT":
        return DecisionTreeClassifier(**p, random_state=42)
    if k == "XGB":
        return XGBClassifier(**p, objective="multi:softprob", n_jobs=1, random_state=42)
    if k == "LGBM":
        return LGBMClassifier(
            **p,
            verbosity=-1,
            n_jobs=1,
            random_state=42,
            deterministic=True,
            force_col_wise=True,
        )
    if k in ("SVM", "LinearSVC"):
        return SVC(**p, random_state=42, decision_function_shape="ovr")
    if k == "L1":
        return OneVsRestClassifier(
            LogisticRegression(
                **p, l1_ratio=1.0, solver="saga", max_iter=5000, random_state=42
            ),
            n_jobs=1,
        )
    raise KeyError(k)


def scores(y, p, s):
    assert sorted(np.unique(y).tolist()) == [0, 1, 2, 3, 4]
    v = dict(accuracy=accuracy_score(y, p))
    for av in ["macro", "weighted"]:
        m = precision_recall_fscore_support(y, p, average=av, zero_division=0)
        for a, b in zip(["precision", "recall", "f1"], m):
            v[av + "_" + a] = b
    aa = [roc_auc_score(y == i, s[:, i]) for i in range(5)]
    v["macro_auc"] = np.mean(aa)
    for j, a in enumerate(aa):
        v[f"auc_{j + 1}"] = a
    return v


def groupcv(ix, groups, n=5):
    return [
        (ix[a], ix[b])
        for a, b in GroupKFold(n, shuffle=True, random_state=SEED).split(
            ix, groups=groups[ix]
        )
    ]


def load(path):
    a = pd.read_excel(path, sheet_name="Sheet1")
    a["row"] = np.arange(len(a)) + 2
    assert (
        len(a) == 4110
        and a.id.nunique() == 274
        and not a.duplicated(["id", "year"]).any()
    )
    assert a.iloc[:, 3].equals(a.iloc[:, 5]) and list(a.columns[6:-1]) == COLS
    b = a.dropna(subset=["y.1"]).copy()
    assert len(b) == 4109 and b["y.1"].isin([1, 2, 3, 4, 5]).all()
    d = b.sort_values(["id", "year"]).reset_index(drop=True)
    return a, d


def csv(d, name, where=OUT):
    pd.DataFrame(d).to_csv(
        where / (name + ".csv"), index=False, encoding="utf-8-sig", float_format="%.17g"
    )


def design(d):
    ids = d.id.to_numpy()
    yr = d.year.to_numpy()
    ix = np.arange(len(d))

    tr, te = train_test_split(
        np.argsort(d.row.to_numpy()), test_size=0.3, random_state=SEED
    )
    z = {("random", 1): (tr, te)}
    for j, (tr, te) in enumerate(groupcv(ix, ids), 1):
        z["city", j] = tr, te
        z["joint", j] = tr[yr[tr] <= 2019], te[yr[te] >= 2020]
    z["time", 1] = ix[yr <= 2019], ix[yr >= 2020]
    return z


def prep(d, tr, te, screen=True):

    x = d[COLS].to_numpy(float)
    imp = SimpleImputer(strategy="mean").fit(x[tr])
    a, b = imp.transform(x[tr]), imp.transform(x[te])
    r = np.abs(np.corrcoef(a.T))
    np.fill_diagonal(r, 0)
    count = (r >= 0.70).sum(axis=1)
    order = sorted(range(len(COLS)), key=lambda i: (-count[i], -r[i].sum(), COLS[i]))
    j = order[0]
    keep = np.arange(27) != j if screen else np.ones(27, dtype=bool)
    ss = MinMaxScaler().fit(a[:, keep])
    A = ss.transform(a[:, keep])
    B = ss.transform(b[:, keep])
    return (
        A,
        B,
        dict(
            drop=COLS[j] if screen else "",
            degree=count[j],
            runner=COLS[order[1]],
            runner_degree=count[order[1]],
            d1_degree=count[COLS.index("D1")],
            d1_b3=r[COLS.index("D1"), COLS.index("B3")],
            D1_neighbors="|".join(np.array(COLS)[r[COLS.index("D1")] >= 0.70]),
        ),
    )


def info(d, tr, te, s, k, inn):
    a = d.iloc[tr]
    b = d.iloc[te]
    ol = len(set(a.id) & set(b.id))
    if s in ["city", "joint"]:
        assert ol == 0
    if s in ["time", "joint"]:
        assert a.year.max() < b.year.min()
    return dict(
        design=s,
        fold=k,
        inner=inn,
        n_train=len(a),
        n_eval=len(b),
        train_cities=a.id.nunique(),
        eval_cities=b.id.nunique(),
        overlap=ol,
        train_start=a.year.min(),
        train_end=a.year.max(),
        test_start=b.year.min(),
        test_end=b.year.max(),
    )


def inner(d, tr, s):
    if s == "city":
        return groupcv(tr, d.id.to_numpy(), 3)
    yr = d.year.to_numpy()
    if s == "time":
        return [
            (tr[yr[tr] <= cut], tr[(yr[tr] > cut) & (yr[tr] <= cut + 2)])
            for cut in (2013, 2015, 2017)
        ]
    return []


def pack(d):
    y = d["y.1"].to_numpy().astype(int) - 1
    packs = {}
    audit = []
    splits = design(d)
    for (s, k), (tr, te) in splits.items():
        for j, (u, v) in enumerate([(tr, te)] + inner(d, tr, s)):
            A, B, det = prep(d, u, v)
            audit.append({**info(d, u, v, s, k, j), **det})
            packs[s, k, j] = (A, B, y[u], y[v], v)
    return packs, audit, splits


def run(task):
    key, pack, keep_pred = task
    s, k, j, m, c = key
    A, B, Y, y, v = pack
    md = model(m, c)
    with warnings.catch_warnings(record=True) as msgs:
        warnings.simplefilter("always", ConvergenceWarning)
        md.fit(A, Y)
        pred = md.predict(B)
        raw = (
            md.decision_function(B)
            if m in ("SVM", "LinearSVC")
            else md.predict_proba(B)
        )
    assert np.array_equal(md.classes_, np.arange(5))
    stat = dict(
        design=s,
        fold=k,
        inner=j,
        model=m,
        candidate=c,
        warnings=sum(issubclass(w.category, ConvergenceWarning) for w in msgs),
        **scores(y, pred, raw),
    )
    if m == "L1":
        stat["max_iter_used"] = max(e.n_iter_[0] for e in md.estimators_)
    return key, stat, ((v, y, pred, raw) if keep_pred else None)


def dispatch(tasks, n):
    with ProcessPoolExecutor(max_workers=n) as ex:
        fut = [ex.submit(run, t) for t in tasks]
        out = {}
        for i, ff in enumerate(as_completed(fut), 1):
            key, st, val = ff.result()
            out[key] = st, val
            if i % 15 == 0 or i == len(fut):
                print("jobs", i, len(fut), "elapsed", round(time() - t0, 1), flush=True)
    return out


def report(d, items, tag):
    stats = []
    pr = []
    summary = []
    cf = []
    for (s, k, j, m, c), (st, (v, y, pred, raw)) in sorted(items.items()):
        stats.append(st)
        f = d.iloc[v][["row", "id", "year"]].copy()
        f["design"] = s
        f["model"] = m
        f["fold"] = k
        f["candidate"] = c
        f["true"] = y + 1
        f["pred"] = pred + 1
        f[[f"score_{i}" for i in range(1, 6)]] = raw
        pr.append(f)
    p = pd.concat(pr, ignore_index=True)
    tab = pd.DataFrame(stats)
    for (s, m), g in p.groupby(["design", "model"]):
        assert g.row.is_unique
        assert len(g) == dict(random=1233, city=4109, time=821, joint=821)[s]
        yy = g.true.to_numpy() - 1
        pp = g.pred.to_numpy() - 1
        sc = g[[f"score_{i}" for i in range(1, 6)]].to_numpy()
        ms = scores(yy, pp, sc)
        tmp = tab[(tab.design == s) & (tab.model == m)]
        summary.append(
            dict(
                design=s,
                model=m,
                n=len(g),
                **ms,
                fold_mean_auc=tmp.macro_auc.mean(),
                fold_sd_auc=tmp.macro_auc.std(),
                fold_mean_accuracy=tmp.accuracy.mean(),
                fold_sd_accuracy=tmp.accuracy.std(),
            )
        )
        for i, row in enumerate(confusion_matrix(yy, pp)):
            cf.append(
                dict(
                    design=s,
                    model=m,
                    true=i + 1,
                    **{f"pred_{j + 1}": v for j, v in enumerate(row)},
                )
            )
    csv(tab, tag + "_folds")
    csv(p, tag + "_predictions")
    csv(summary, tag + "_summary")
    csv(cf, tag + "_confusion")
    print(
        pd.DataFrame(summary)[
            [
                "design",
                "model",
                "accuracy",
                "weighted_f1",
                "macro_f1",
                "macro_auc",
                "fold_mean_auc",
            ]
        ]
        .round(5)
        .to_string(index=False),
        flush=True,
    )


def main():
    global t0
    t0 = time()
    parser = argparse.ArgumentParser()
    parser.add_argument("workbook")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--stage", choices=("all", "fixed", "nested", "extras"), default="all"
    )
    ar = parser.parse_args()
    data, d = load(ar.workbook)
    packages, aud, sp = pack(d)
    if ar.stage in ("fixed", "all"):
        csv(aud, "splits_and_features", AUD)
        csv(
            data.loc[data["y.1"].isna(), ["row", "id", "city", "year", "y"]],
            "omitted_label",
            AUD,
        )
        csv(
            d.groupby("y.1").y.agg(["size", "min", "max"]).reset_index(),
            "label_ranges",
            AUD,
        )
        dd = d[["row", "id", "year", "y.1"]].copy()
        for (s, k), (tr, te) in sp.items():
            dd.loc[te, s] = k
            if s in ("city", "time"):
                for j, (u, v) in enumerate(inner(d, tr, s), 1):
                    dd.loc[v, f"{s}_{k}_inner_{j}"] = 1
        csv(dd.fillna(0).astype(int), "test_membership", AUD)
        (OUT / "candidates.json").write_text(json.dumps(G, indent=2))
        (AUD / "versions.json").write_text(
            json.dumps(
                dict(
                    sha256=hashlib.sha256(Path(ar.workbook).read_bytes()).hexdigest(),
                    python=platform.python_version(),
                    **{
                        p.__name__: p.__version__
                        for p in [
                            pd,
                            np,
                            scipy,
                            openpyxl,
                            sklearn,
                            lightgbm,
                            xgboost,
                            jenkspy,
                        ]
                    },
                ),
                indent=2,
            )
        )
        tasks = [((s, k, 0, m, 0), packages[s, k, 0], True) for s, k in sp for m in G]
        tasks.sort(key=lambda t: list(G).index(t[0][3]))
        out = dispatch(tasks, ar.workers)
        report(d, out, "fixed")
    if ar.stage in ("nested", "all"):
        work = [
            ((s, k, j, m, c), v, False)
            for (s, k, j), v in packages.items()
            if j
            for m in G
            if m != "LinearSVC"
            for c in range(len(G[m]))
        ]
        work.sort(key=lambda t: (t[0][4], list(G).index(t[0][3])))
        innerstats = dispatch(work, ar.workers)
        tbl = pd.DataFrame([innerstats[t][0] for t in sorted(innerstats)])
        csv(tbl, "inner_metrics")
        av = (
            tbl.groupby(["design", "fold", "model", "candidate"], as_index=False)
            .macro_auc.mean()
            .rename(columns={"macro_auc": "inner_mean_auc"})
        )
        sel = av.sort_values(
            ["design", "fold", "model", "inner_mean_auc", "candidate"],
            ascending=[True, True, True, False, True],
        ).drop_duplicates(["design", "fold", "model"])
        csv(av, "candidate_means")
        csv(sel, "winners")
        tasks = [
            (
                (r.design, r.fold, 0, r.model, r.candidate),
                packages[r.design, r.fold, 0],
                True,
            )
            for r in sel.itertuples()
        ]
        out = dispatch(tasks, ar.workers)
        report(d, out, "nested")
        best = sel.sort_values(
            ["design", "fold", "inner_mean_auc", "model"],
            ascending=[True, True, False, True],
        ).drop_duplicates(["design", "fold"])
        csv(best, "inner_family_winners")
        combined = {}
        for r in best.itertuples():
            key = (r.design, r.fold, 0, r.model, r.candidate)
            stat, v = out[key]
            combined[r.design, r.fold, 0, "InnerWinner", r.candidate] = (
                {**stat, "model": "InnerWinner", "chosen": r.model},
                v,
            )
        report(d, combined, "selection")
    if ar.stage in ("extras", "all"):
        tasks = []
        br = []
        cont = d.y.to_numpy()
        orig = d["y.1"].to_numpy(int) - 1
        for (s, k), (u, v) in sp.items():
            if s not in ("city", "time"):
                continue
            A, B, Y, y, _ = packages[s, k, 0]
            A0, B0, _ = prep(d, u, v, screen=False)
            for m in list(G)[:6]:
                tasks.append(((s, k, 0, m, 0), (A0, B0, Y, y, v), True))
            cuts = jenkspy.jenks_breaks(cont[u], n_classes=5)[1:-1]
            yy = np.searchsorted(cuts, cont, side="left")
            br.append(
                dict(
                    design=s,
                    fold=k,
                    **{f"cut_{j + 1}": q for j, q in enumerate(cuts)},
                    n_test=len(v),
                    changed=(yy[v] != orig[v]).sum(),
                )
            )
            for m in list(G)[:6]:
                tasks.append(((s, k, 0, m, 0), (A, B, yy[u], yy[v], v), True))
        csv(br, "train_jenks_cutpoints", AUD)
        for i, tag in enumerate(["all27", "trainjenks"]):
            sub = [t for j, t in enumerate(tasks) if (j // 6) % 2 == i]
            report(d, dispatch(sub, ar.workers), tag)
        cuts = jenkspy.jenks_breaks(data.y.to_numpy(), n_classes=5)[1:-1]
        csv(
            [
                dict(
                    **{f"cut_{i + 1}": v for i, v in enumerate(cuts)},
                    mismatches=((np.searchsorted(cuts, cont)) != orig).sum(),
                )
            ],
            "global_jenks_diagnostic",
            AUD,
        )


if __name__ == "__main__":
    main()
