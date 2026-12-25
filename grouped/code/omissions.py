import argparse
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for k in [
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
]:
    os.environ[k] = "1"
import jenkspy
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import MinMaxScaler

PARAMS = dict(
    n_estimators=500,
    random_state=42,
    n_jobs=1,
    objective="multi:softprob",
    max_depth=6,
    learning_rate=0.1,
    min_child_weight=2,
    subsample=0.8,
    colsample_bytree=0.8,
)
SPEC = {"reference": None, "omit_B1": "B1", "omit_B2": "B2"}
F = [
    g + str(j)
    for g, n in zip("ABCDE", [5, 5, 5, 7, 5])
    for j in range(1, n + 1)
    if g + str(j) != "D1"
]
DIGEST = "530622941d6c8f742d5eb5c6ff8ba817ed5e29fd5e82ea9a253c9705127a21e8"


def fit(t):
    label, spec, k, df, tr, te = t
    cols = [x for x in F if x != SPEC[spec]]
    X = df[cols].to_numpy(dtype=float)
    y = df[label].to_numpy(dtype=int) - 1
    assert not set(df.id.iloc[tr]) & set(df.id.iloc[te])
    scaler = MinMaxScaler().fit(X[tr])
    a, b = scaler.transform(X[tr]), scaler.transform(X[te])
    model = xgb.XGBClassifier(**PARAMS).fit(a, y[tr])
    p = model.predict_proba(b)
    contrib = (
        model.get_booster()
        .predict(
            xgb.DMatrix(b, nthread=1),
            pred_contribs=True,
            approx_contribs=False,
            strict_shape=True,
        )
        .astype(float)
    )
    assert contrib.shape == (len(te), 5, len(cols) + 1)
    err = np.abs(contrib.sum(-1) - model.predict(b, output_margin=True)).max()
    assert err < 1e-4 and np.max(abs(p.sum(1) - 1)) < 1e-6
    avg = np.abs(contrib[:, :, :-1]).mean(axis=1)
    score = pd.Series(avg.mean(0), index=cols)
    print("finished", label, spec, k, flush=True)
    return spec, k, te, p, avg, score, err


def auc_rank(y, p):
    auc = []
    for c in range(5):
        mask = y == c
        n = mask.sum()
        rank = rankdata(p[:, c], method="average")
        a = (rank[mask].sum() - n * (n + 1) / 2) / (n * (len(y) - n))
        assert abs(a - roc_auc_score(mask, p[:, c])) < 1e-12
        auc.append(a)
    return auc


def run(d, label, workers, base):
    df = d.dropna(subset=[label]).sort_values(["id", "year"]).reset_index(drop=True)
    y = df[label].to_numpy(dtype=int) - 1
    cv = list(
        GroupKFold(n_splits=5, shuffle=True, random_state=42).split(df, groups=df.id)
    )
    tasks = [
        (label, spec, k, df, tr, te)
        for k, (tr, te) in enumerate(cv, 1)
        for spec in SPEC
    ]
    output = base / label
    output.mkdir(exist_ok=True, parents=True)

    def dump(name, rows):
        pd.DataFrame(rows).to_csv(
            output / (name + ".csv"),
            index=False,
            encoding="utf-8-sig",
            float_format="%.14g",
        )

    with ProcessPoolExecutor(max_workers=workers) as pool:
        models = list(pool.map(fit, tasks))
    records = []
    summary = []
    scores = {}
    diagnostics = []
    details = []
    predictions = []
    for spec, omit in SPEC.items():
        cols = [x for x in F if x != omit]
        p = np.full((len(y), 5), np.nan)
        shap = np.full((len(y), len(cols)), np.nan)
        folds = np.zeros(len(y), int)
        for s, k, te, prob, imp, fs, err in models:
            if s != spec:
                continue
            assert (folds[te] == 0).all()
            p[te], shap[te], folds[te] = prob, imp, k
            for x, v in fs.items():
                records.append(
                    dict(
                        model=spec,
                        fold=k,
                        feature=x,
                        mean_abs_SHAP=v,
                        rank=int(fs.rank(ascending=False)[x]),
                    )
                )
            diagnostics.append(
                dict(
                    model=spec,
                    fold=k,
                    n_test=len(te),
                    n_test_city=df.id.iloc[te].nunique(),
                    n_overlapping_cities=0,
                    max_margin_error=err,
                )
            )
        assert np.isfinite(shap).all() and np.isfinite(p).all() and (folds > 0).all()
        assert (
            pd.DataFrame({"id": df.id, "fold": folds})
            .groupby("id")
            .fold.nunique()
            .max()
            == 1
        )

        predictions.append(
            pd.DataFrame(
                dict(
                    model=spec,
                    excel_row=df.excel_row.to_numpy(),
                    fold=folds,
                    actual=y + 1,
                    **{f"p{j + 1}": p[:, j] for j in range(5)},
                )
            )
        )
        byclass = auc_rank(y, p)
        scores[spec] = s = pd.Series(shap.mean(0), index=cols).sort_values(
            ascending=False
        )
        ref = scores["reference"].reindex(cols)
        alt = s.reindex(cols)
        assert alt.nunique() == ref.nunique() == len(cols)
        sumsq = ((ref.rank() - alt.rank()) ** 2).sum()
        rho = 1 - (6 * sumsq) / (len(cols) * (len(cols) ** 2 - 1))
        assert abs(rho - spearmanr(ref, alt).statistic) < 1e-12
        summary.append(
            dict(
                model=spec,
                n=len(y),
                cities=df.id.nunique(),
                predictors=len(cols),
                macro_AUC=np.mean(byclass),
                shared_predictors=len(cols),
                sum_d2=int(sumsq),
                rho=rho,
                top6=" ".join(s.index[:6]),
                **{f"AUC{j + 1}": byclass[j] for j in range(5)},
            )
        )
        for rank, (x, v) in enumerate(s.items(), 1):
            details.append(
                dict(
                    model=spec,
                    feature=x,
                    rank=rank,
                    mean_abs_SHAP=v,
                    share_pct=100 * v / s.sum(),
                )
            )
    dump("model_checks", summary)
    dump("global_ranks", details)
    dump("fold_ranks", records)
    dump("fold_checks", diagnostics)
    dump("oof_probabilities", pd.concat(predictions))
    table = (
        pd.DataFrame(records)
        .query('model=="reference"')
        .pivot(index="feature", columns="fold", values="rank")
    )
    table.columns = ["Fold" + str(i) for i in table.columns]
    table["Overall rank"] = scores["reference"].rank(ascending=False).astype(int)
    dump("R2_all", table.sort_values("Overall rank").reset_index())
    dump("R2", table.loc[["B4", "A1", "E3"]].reset_index())
    print(
        label,
        pd.DataFrame(summary).to_string(index=False),
        table.loc[["B4", "A1", "E3"]],
        sep="\n",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("workbook", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--output", type=Path, default=Path(__file__).resolve().parents[1] / "outputs"
    )
    parser.add_argument(
        "--labels",
        nargs="+",
        default=["Jenks", "Workbook"],
        choices=["Jenks", "Workbook"],
    )
    a = parser.parse_args()
    assert hashlib.sha256(a.workbook.read_bytes()).hexdigest() == DIGEST
    d = pd.read_excel(a.workbook, sheet_name="Sheet1")
    assert (
        len(d) == 4110
        and d.id.nunique() == 274
        and not d.duplicated(["id", "year"]).any()
        and d.y.equals(d["y.2"])
    )
    assert np.isfinite(d[F].values).all()
    d["excel_row"] = d.index + 2
    d["Workbook"] = d["y.1"]
    bounds = jenkspy.jenks_breaks(d.y.to_numpy(), n_classes=5)[1:-1]
    d["Jenks"] = np.digitize(d.y.to_numpy(), bounds, right=True) + 1
    mask = d.Workbook.notna()
    meta = dict(
        sha256=DIGEST,
        params=PARAMS,
        group_fold_seed=42,
        jenks_bounds=[float(x) for x in bounds],
        n_labelled=int(mask.sum()),
        n_disagree=int((d.Jenks[mask] != d.Workbook[mask]).sum()),
        B1_B2_all=float(d.B1.corr(d.B2)),
        B1_B2_labelled=float(d.B1[mask].corr(d.B2[mask])),
        jenks_counts=d.Jenks.value_counts().sort_index().tolist(),
        workbook_counts=d.Workbook.value_counts().sort_index().tolist(),
    )
    print(meta, flush=True)
    a.output.mkdir(parents=True, exist_ok=True)
    (a.output / "design.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    for label in a.labels:
        run(d, label, a.workers, a.output)


if __name__ == "__main__":
    main()
