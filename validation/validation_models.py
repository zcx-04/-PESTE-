import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import lightgbm
import numpy as np
import pandas as pd
import xgboost
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, train_test_split
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

warnings.simplefilter("error", ConvergenceWarning)
warnings.filterwarnings(
    "ignore",
    message="X does not have valid feature names, but LGBMClassifier was fitted with feature names",
)
F = [
    "A1",
    "A2",
    "A3",
    "A4",
    "A5",
    "B1",
    "B2",
    "B3",
    "B4",
    "B5",
    "C1",
    "C2",
    "C3",
    "C4",
    "C5",
    "D2",
    "D3",
    "D4",
    "D5",
    "D6",
    "D7",
    "E1",
    "E2",
    "E3",
    "E4",
    "E5",
]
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
root = Path(__file__).resolve().parent

models = {
    "XGBoost": xgboost.XGBClassifier(**MODEL),
    "Random Forest": RandomForestClassifier(
        n_estimators=500,
        max_depth=20,
        min_samples_split=5,
        min_samples_leaf=2,
        max_features=0.5,
        random_state=42,
        warm_start=True,
        n_jobs=1,
    ),
    "LightGBM": lightgbm.LGBMClassifier(
        n_estimators=200,
        max_depth=3,
        learning_rate=0.1,
        num_leaves=31,
        min_child_samples=20,
        subsample=0.8,
        subsample_freq=0,
        colsample_bytree=0.8,
        random_state=42,
        verbosity=-1,
        n_jobs=1,
    ),
    "SVM": SVC(
        C=1.0,
        gamma="scale",
        kernel="rbf",
        decision_function_shape="ovr",
        random_state=42,
    ),
    "L1 logistic": OneVsRestClassifier(
        LogisticRegression(
            l1_ratio=1.0, C=1.0, solver="saga", random_state=42, max_iter=5000
        )
    ),
    "Decision Tree": DecisionTreeClassifier(
        max_depth=20, min_samples_split=5, min_samples_leaf=2, random_state=42
    ),
}


def run(job):
    k, tr, te, xtrain, xtest, target, y = job
    out = []
    for label, model in models.items():
        md = clone(model).fit(xtrain, y[tr])
        yp = md.predict(xtest)
        scores = (
            md.decision_function(xtest) if label == "SVM" else md.predict_proba(xtest)
        )
        assert (md.classes_ == np.arange(5)).all()
        if label == "L1 logistic":
            print(
                target,
                k,
                "L1 max iter",
                max(e.n_iter_[0] for e in md.estimators_),
                flush=True,
            )
        out.append(
            pd.DataFrame(
                dict(
                    tag=target,
                    model=label,
                    fold=k,
                    idx=te,
                    true=y[te],
                    pred=yp,
                    **{f"s{i}": scores[:, i] for i in range(5)},
                )
            )
        )
    return pd.concat(out, ignore_index=True)


ref = root / "reference"
repo = root.parent
cols = [f"{k}{j}" for k, n in zip("ABCDE", [5, 5, 5, 7, 5]) for j in range(1, n + 1)]


def read(file):
    return pd.read_csv(file, float_precision="round_trip")


def prepare():

    a = pd.read_excel(repo / "data/source.xlsx", sheet_name="Sheet1")
    a["row"] = np.arange(2, len(a) + 2)
    ddf = read(repo / "efficiency/outputs/detail.csv")[["year", "city", "SEPCR"]]
    combined = a.merge(ddf, on=["year", "city"], validate="one_to_one", how="left")
    raw = combined.rename(columns={"y": "SBM", "y.1": "label_SBM", "SEPCR": "DDF"})
    raw = (
        raw[["id", "year", "row", "SBM", "DDF", "label_SBM"] + cols]
        .sort_values(["id", "year"])
        .reset_index(drop=True)
    )
    if (
        len(raw) != 4110
        or raw.duplicated(["id", "year"]).any()
        or raw.id.nunique() != 274
    ):
        raise ValueError("Expected 4110 unique city-years from 274 cities")
    if not raw[["DDF", "SBM"] + cols].notna().all().all():
        raise ValueError("Incomplete DDF match or missing input fields.")
    pd.testing.assert_frame_equal(
        raw,
        read(ref / "analysis_inputs.csv.gz"),
        check_dtype=False,
        check_exact=False,
        atol=1.0e-10,
        rtol=0.0,
    )
    cuts = {}
    for measure in ["SBM", "DDF"]:
        cuts[measure] = np.quantile(raw[measure], [0.2, 0.4, 0.6, 0.8]).round(3)
        print(measure, cuts[measure], flush=True)
        raw[measure + "_fixed"] = np.searchsorted(
            cuts[measure], raw[measure], side="left"
        )
    g = raw.dropna(subset=["label_SBM"]).reset_index(drop=True)
    if len(g) != 4109 or not np.all(g.SBM_fixed + 1 == g.label_SBM):
        raise ValueError("Inconsistent archived labels")
    targets = {"SBM": g.label_SBM.to_numpy(int) - 1, "DDF": g.DDF_fixed.to_numpy(int)}
    return raw, g, targets, cuts


def tasks_for(spec, g, targets):
    X = g[cols].to_numpy(float)
    ids = g.id.to_numpy()
    if spec == "random":
        splits = [
            train_test_split(
                np.argsort(g.row.to_numpy()), test_size=0.3, random_state=42
            )
        ]
    elif spec == "fix":
        splits = list(GroupKFold(5, shuffle=True, random_state=42).split(X, groups=ids))
    else:
        raise ValueError("Unknown validation design")
    tasks = []
    audits = []
    for k, (tr, te) in enumerate(splits, 1):
        overlap = len(set(ids[tr]) & set(ids[te]))
        if overlap != (272 if spec == "random" else 0):
            raise ValueError("City overlap differs from the intended design.")
        imp = SimpleImputer(strategy="mean").fit(X[tr])
        A, B = imp.transform(X[tr]), imp.transform(X[te])
        r = np.abs(np.corrcoef(A.T))
        np.fill_diagonal(r, 0)
        omit = min(
            range(27), key=lambda i: (-(r[i] >= 0.70).sum(), -r[i].sum(), cols[i])
        )
        cols_keep = [i for i in range(len(cols)) if i != omit]
        if cols[omit] != "D1" or [cols[i] for i in cols_keep] != F:
            raise ValueError(
                "Training-only correlation screen differs from the archive."
            )
        scale = MinMaxScaler().fit(A[:, cols_keep])
        A = scale.transform(A[:, cols_keep])
        B = scale.transform(B[:, cols_keep])
        audits.append(
            {
                "design": spec,
                "fold": k,
                "train": len(tr),
                "test": len(te),
                "n_train_cities": len(set(ids[tr])),
                "n_test_cities": len(set(ids[te])),
                "overlap": overlap,
                "dropped": cols[omit],
            }
        )
        for tag, y in targets.items():
            tasks.append((k, tr, te, A, B, tag, y))
    return tasks, pd.DataFrame(audits)


def train(spec, g, targets, dst, workers):
    tasks, audit = tasks_for(spec, g, targets)
    dst.mkdir(parents=True, exist_ok=True)
    audit.to_csv(dst / "folds.csv", index=False)
    with ProcessPoolExecutor(max_workers=workers) as proc:
        df = (
            pd.concat(list(proc.map(run, tasks)), ignore_index=True)
            .sort_values(["tag", "model", "idx"], ascending=[False, True, True])
            .reset_index(drop=True)
        )
    df["citykey"] = g.id.to_numpy()[df.idx]
    df["year"] = g.year.to_numpy()[df.idx]
    df.to_csv(
        dst / "predictions.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )
    pd.testing.assert_frame_equal(
        df,
        read(ref / (spec + "_predictions.csv.gz")),
        check_dtype=False,
        check_exact=False,
        atol=1e-8,
        rtol=1e-8,
    )
    print(spec, "verified", len(df), "predictions", flush=True)
