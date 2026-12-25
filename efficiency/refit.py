import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import jenkspy
import numpy as np
import pandas as pd
import sklearn
import xgboost as xgb
from scipy.stats import spearmanr
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import MinMaxScaler

F = [
    f"{g}{j}"
    for g, n in zip("ABCDE", [5, 5, 5, 7, 5])
    for j in range(1, n + 1)
    if g + str(j) != "D1"
]
ROOT = Path(__file__).resolve().parent
REFERENCE = ROOT / "reference"
BASE = pd.read_csv(REFERENCE / "fig8_order.csv").sort_values("rank").feature.to_list()
if len(BASE) != len(F) or set(BASE) != set(F):
    raise ValueError("Incomplete Figure 8 reference")
MODEL = {
    "n_estimators": 500,
    "max_depth": 6,
    "learning_rate": 0.1,
    "min_child_weight": 2,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "random_state": 42,
    "n_jobs": 1,
    "objective": "multi:softprob",
}


def read(wpath, dp):
    a = pd.read_excel(wpath, sheet_name="Sheet1")
    a["row"] = np.arange(2, len(a) + 2)
    d = pd.read_csv(dp, float_precision="round_trip")
    g = a.merge(
        d[["year", "city", "SEPCR"]],
        on=["year", "city"],
        how="inner",
        validate="one_to_one",
    )
    assert len(g) == len(a) == 4110 and a.y.equals(a["y.2"])
    g["SBM"] = g.y
    g["DDF"] = g.SEPCR
    if not np.isfinite(g[F + ["SBM", "DDF"]].to_numpy(dtype=float)).all():
        raise ValueError("Expected complete feature and outcome columns.")
    missing = g.loc[g["y.1"].isna(), ["id", "year"]].to_numpy().tolist()
    if missing != [[321200, 2022]]:
        raise ValueError("Unexpected incomplete historical label")
    return g.sort_values(["id", "year"]).reset_index(drop=True)


def eligible(g, case):
    if case == "end2021":
        return (g.year <= 2021).to_numpy()
    if case == "start2011":
        return (g.year >= 2011).to_numpy()
    if case == "no4cities":
        return ~g.city.isin(["北京市", "天津市", "上海市", "重庆市"]).to_numpy()
    return np.ones(len(g), dtype=bool)


def designs(g):
    ix = np.arange(len(g))
    ids = g.id.to_numpy()
    blocks = [
        te
        for _, te in GroupKFold(5, shuffle=True, random_state=42).split(ix, groups=ids)
    ]
    for case in (
        "base",
        "ddf",
        "end2021",
        "no4cities",
        "start2011",
        "train20",
        "train60",
    ):
        keep = eligible(g, case)
        target = "DDF" if case == "ddf" else "SBM"
        for k in range(5):
            if case in ["train20", "train60"]:
                num = 1 if case == "train20" else 3
                tr = np.sort(np.concatenate([blocks[(k + t) % 5] for t in range(num)]))
                te = np.setdiff1d(ix, tr)
            else:
                te = blocks[k][keep[blocks[k]]]
                tr = np.setdiff1d(ix[keep], te)
            if set(ids[tr]) & set(ids[te]):
                raise ValueError("City leakage")
            yield case, target, k + 1, tr, te


def run(job):
    case, tgt, k, tr, te, g, folder = job
    tag = case + "_Jenks"
    raw = g[tgt].to_numpy()
    cuts = np.array(jenkspy.jenks_breaks(raw[tr], n_classes=5)[1:-1])
    y = np.searchsorted(cuts, raw, side="left")
    assert len(np.unique(y[tr])) == 5
    X = g[F].to_numpy(float)
    imp = SimpleImputer(strategy="mean").fit(X[tr])
    a, b = imp.transform(X[tr]), imp.transform(X[te])
    scale = MinMaxScaler().fit(a)
    atr, ate = scale.transform(a), scale.transform(b)
    md = xgb.XGBClassifier(**MODEL)
    md.fit(atr, y[tr])
    proba = md.predict_proba(ate)
    dm = xgb.DMatrix(ate, nthread=1)
    booster = md.get_booster()
    scores = booster.predict(dm, output_margin=True, strict_shape=True)
    c = booster.predict(
        dm, pred_contribs=True, approx_contribs=False, strict_shape=True
    )
    assert c.shape == (len(te), 5, len(F) + 1)
    err = np.max(abs(c.sum(axis=2, dtype=float) - scores))
    assert err < 1e-4 and np.isfinite(c).all()
    np.savez_compressed(
        folder / f"{tag}_{k}.npz",
        test=te,
        train=tr,
        y=y[te] + 1,
        values=c[:, :, :-1],
        bias=c[:, :, -1],
        score=scores,
        proba=proba,
        features=F,
        cuts=cuts,
    )
    return dict(
        case=case,
        target=tgt,
        rule="Jenks",
        fold=k,
        ntrain=len(tr),
        ntest=len(te),
        train_cities=g.iloc[tr].id.nunique(),
        test_cities=g.iloc[te].id.nunique(),
        overlap=len(set(g.iloc[tr].id) & set(g.iloc[te].id)),
        max_error=err,
        **{f"cut{n + 1}": h for n, h in enumerate(cuts)},
    )


def performance(y, p):
    return {
        "accuracy": accuracy_score(y, p.argmax(axis=1) + 1),
        "macro_F1": f1_score(y, p.argmax(axis=1) + 1, average="macro"),
        "macro_AUC": np.mean([roc_auc_score(y == j + 1, p[:, j]) for j in range(5)]),
    }


def compare(order, ref):
    assert set(order) == set(ref) == set(F)
    a, b = ([u.index(f) + 1 for f in F] for u in [order, ref])
    s2 = sum((i - j) ** 2 for i, j in zip(a, b))
    rho = spearmanr(a, b).statistic
    assert np.isclose(rho, 1 - 6 * s2 / (26 * 675))
    comm = [f for f in order[:5] if f in ref[:5]]
    return {
        "rho": rho,
        "overlap": len(comm) / 5,
        "common": " ".join(comm),
        "sum_d2": s2,
    }


def write(df, p):
    df.to_csv(p, index=False, encoding="utf-8-sig", float_format="%.17g")


def summarize(g, folder, res):
    summ = []
    fi = []
    folds = []
    rank = {}
    for tag in sorted({f.stem.rsplit("_", 1)[0] for f in folder.glob("*.npz")}):
        counts = np.zeros(len(g), int)
        sums = np.zeros((len(g), 5, len(F)), float)
        for file in sorted(folder.glob(tag + "_*.npz")):
            with np.load(file) as d:
                te = d["test"]
                assert list(d["features"]) == F
                counts[te] += 1
                a = np.abs(d["values"].astype(np.float64))
                sums[te] += a
                fv = a.mean(axis=(0, 1))
                rr = np.argsort(-fv)
                folds.append(
                    dict(
                        model=tag,
                        fold=int(file.stem.split("_")[-1]),
                        **{
                            f + "_rank": list(rr).index(F.index(f)) + 1
                            for f in ["B4", "A1", "E3"]
                        },
                    )
                )
        ok = counts > 0
        if not np.array_equal(ok, eligible(g, tag.split("_")[0])):
            raise ArithmeticError("Incomplete test coverage")
        expect = (
            4
            if tag.startswith("train20_")
            else (2 if tag.startswith("train60_") else 1)
        )
        assert (counts[ok] == expect).all()
        means = (sums[ok] / counts[ok, None, None]).mean(axis=0)


        v = means.mean(axis=0)
        s = v / v.sum()
        order = [F[i] for i in np.argsort(-v)]
        rank[tag] = order
        assert len(np.unique(v)) == 26
        row = dict(
            model=tag,
            n=int(ok.sum()),
            cities=g[ok].id.nunique(),
            appearances=expect,
            **{f: order.index(f) + 1 for f in ["B4", "A1", "E3"]},
            top5=" ".join(order[:5]),
        )
        for f in order:
            j = F.index(f)
            fi.append(
                dict(
                    model=tag,
                    feature=f,
                    rank=order.index(f) + 1,
                    **{f"mean_abs_class_{k + 1}": means[k, j] for k in range(5)},
                    mean_abs=v[j],
                    share=s[j],
                    **{
                        f"rank_class_{k + 1}": int(
                            np.count_nonzero(means[k] > means[k, j]) + 1
                        )
                        for k in range(5)
                    },
                )
            )
        if expect == 1:
            ys = []
            ps = []
            for f in sorted(folder.glob(tag + "_*.npz")):
                with np.load(f) as obj:
                    ys.extend(obj["y"])
                    ps.extend(obj["proba"])
            row.update(performance(np.asarray(ys), np.asarray(ps)))
        summ.append(row)
    comparisons = []
    for row in summ:
        tag = row["model"]
        rd = tag.split("_")[-1]
        for base in ["paper", "base_" + rd]:
            if base != "paper" and base not in rank:
                continue
            comparisons.append(
                {
                    **row,
                    "baseline": base,
                    **compare(rank[tag], BASE if base == "paper" else rank[base]),
                }
            )
    for name, x in [
        ("importance", fi),
        ("comparison", comparisons),
        ("overview", summ),
        ("fold_ranks", folds),
    ]:
        write(pd.DataFrame(x), res / (name + ".csv"))
    print(
        pd.DataFrame(comparisons)[
            [
                "model",
                "baseline",
                "n",
                "B4",
                "A1",
                "E3",
                "top5",
                "rho",
                "overlap",
                "common",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )


def refit(features, detail, out, workers=2):

    folder = out / "artifacts"
    res = out / "results"
    folder.mkdir(parents=True, exist_ok=True)
    res.mkdir(parents=True, exist_ok=True)
    panel = read(features, detail)
    subsets = [("2008-2022", panel), ("2008-2021", panel[panel.year < 2022])]
    subsets.extend((str(year), df) for year, df in panel.groupby("year"))
    comparisons = []
    for period, df in subsets:
        means = df.groupby("id")[["SBM", "DDF"]].mean()
        comparisons.append(
            {
                "period": period,
                "n": len(df),
                "n_cities": len(means),
                "SBM_mean": df.SBM.mean(),
                "DDF_mean": df.DDF.mean(),
                "Spearman_city_year": spearmanr(df.SBM, df.DDF).statistic,
                "Spearman_city_means": spearmanr(means.SBM, means.DDF).statistic,
            }
        )
    write(pd.DataFrame(comparisons), res / "continuous_comparison.csv")
    g = panel[panel["y.1"].notna()].reset_index(drop=True)
    write(
        g[["row", "id", "city", "year", "SBM", "DDF", "y.1"]].assign(index_0=g.index),
        res / "keys.csv",
    )
    jobs = [
        (case, target, k, tr, te, g, folder) for case, target, k, tr, te in designs(g)
    ]
    start = time.monotonic()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        fs = [ex.submit(run, j) for j in jobs]
        rows = []
        for i, f in enumerate(as_completed(fs), 1):
            rr = f.result()
            rows.append(rr)
            print(
                f"{i}/{len(fs)} {rr['case']} fold {rr['fold']} ({time.monotonic() - start:.1f} s)",
                flush=True,
            )
    write(pd.DataFrame(rows).sort_values(["case", "rule", "fold"]), res / "folds.csv")
    (res / "specification.json").write_text(
        json.dumps(
            {
                "model": MODEL,
                "features": F,
                "original_baseline": BASE,
                "features_sha256": hashlib.sha256(features.read_bytes()).hexdigest(),
                "detail_sha256": hashlib.sha256(detail.read_bytes()).hexdigest(),
                "versions": {
                    k.__name__: k.__version__ for k in [pd, np, sklearn, xgb, jenkspy]
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    summarize(g, folder, res)
