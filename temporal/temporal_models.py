import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sepcr_labels import read_panel, jenks_breaks
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import spearmanr
from sklearn.model_selection import GroupKFold, train_test_split
from sklearn.preprocessing import MinMaxScaler

ROOT = Path(__file__).resolve().parent
FEATURES = [
    f"{letter}{i}"
    for letter, count in zip("ABCDE", (5, 5, 5, 7, 5))
    for i in range(1, count + 1)
    if f"{letter}{i}" != "D1"
]
CUTS = (2015, 2014, 2016)
PHASES = ("early", "late")
N_CLASS = 5


def require(condition, message):

    if not condition:
        raise ValueError(message)


@dataclass
class Panel:
    X: np.ndarray
    labels: np.ndarray
    years: np.ndarray
    cities: np.ndarray
    params: dict

    def folds(self, mode):
        if mode == "saved":
            split = train_test_split(
                np.arange(len(self.X)), test_size=0.30, random_state=42
            )
            tr, te = split
            overlap = np.intersect1d(self.cities[tr], self.cities[te]).size
            require(overlap == 272, "Historical row split changed")
            return [split]
        require(mode == "city5", "Unknown fold scheme")
        cv = GroupKFold(n_splits=5, shuffle=False)
        splits = list(cv.split(self.X, self.labels, groups=self.cities))
        for tr, te in splits:
            require(
                not np.intersect1d(self.cities[tr], self.cities[te]).size,
                "City leakage",
            )
        np.testing.assert_array_equal(
            np.sort(np.concatenate([te for _, te in splits])), np.arange(len(self.X))
        )
        return splits


def load_panel():
    cfg = json.loads((ROOT / "fit.json").read_text(encoding="utf-8"))
    source = ROOT.parent / "data" / "source.xlsx"
    require(
        hashlib.sha256(source.read_bytes()).hexdigest() == cfg["sha256"],
        "Unexpected workbook. Use the original data/source.xlsx.",
    )
    df = read_panel(source)
    require(df.id.nunique() == 274 and len(df) == 4110, "Unexpected panel size")
    require(not df.duplicated(["id", "year"]).any(), "Duplicate city-year")
    require(
        set(df.year) == set(range(2008, 2023)) and df.id.notna().all(),
        "Incomplete panel",
    )
    X = df[FEATURES].to_numpy(dtype=float)
    y = df.y.to_numpy(dtype=float)
    require(np.isfinite(X).all() and np.isfinite(y).all(), "Nonfinite inputs")

    breaks = jenks_breaks(y)
    np.testing.assert_array_equal(breaks, cfg["cutoffs"])
    labels = df.jenks_class.to_numpy() - 1
    np.testing.assert_array_equal(np.bincount(labels), [634, 1533, 1158, 628, 157])
    return Panel(
        X, labels, df.year.to_numpy(dtype=int), df.id.to_numpy(), cfg["params"]
    )


def explain(panel, tr, te):

    require(not np.intersect1d(tr, te).size, "Overlapping row indices")
    require(np.unique(panel.labels[tr]).size == N_CLASS, "Training fold misses a class")
    scaler = MinMaxScaler().fit(panel.X[tr])
    model = (
        xgb.XGBClassifier(**panel.params)
        .fit(scaler.transform(panel.X[tr]), panel.labels[tr])
        .get_booster()
    )

    def predict(values):
        return model.inplace_predict(
            scaler.transform(values), predict_type="margin", strict_shape=True
        ).astype(float)

    matrix = xgb.DMatrix(scaler.transform(panel.X[te]), nthread=1)
    shap = model.predict(
        matrix, pred_contribs=True, approx_contribs=False, strict_shape=True
    ).astype(float)
    require(
        shap.shape == (len(te), N_CLASS, len(FEATURES) + 1), "Unexpected SHAP shape"
    )
    error = np.max(np.abs(shap.sum(axis=2) - predict(panel.X[te])))
    require(error < 1e-4, f"TreeSHAP failed additivity check: {error:g}")
    require(np.ptp(shap[:, :, -1], axis=0).max() < 1e-6, "Variable SHAP intercept")
    return shap[:, :, :-1], predict, error


def refit_periods(panel, out, workers):

    folds = panel.folds("city5")
    masks = {
        (c, p): (panel.years <= c if p == "early" else panel.years > c)
        for c in CUTS
        for p in PHASES
    }

    def fit(job):
        cut, phase, fold = job
        tr, te = folds[fold]
        keep = masks[cut, phase]
        tr, te = tr[keep[tr]], te[keep[te]]
        shap, _, error = explain(panel, tr, te)
        log = (cut, phase, fold, len(tr), len(te), error)
        return log, te, np.abs(shap).mean(axis=1)

    values = {cut: np.full_like(panel.X, np.nan) for cut in CUTS}
    audit = []
    jobs = [(c, p, k) for k in range(len(folds)) for c in CUTS for p in PHASES]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, (log, rows, impact) in enumerate(pool.map(fit, jobs), start=1):
            target = values[log[0]]
            require(np.isnan(target[rows]).all(), "Duplicated contribution")
            target[rows] = impact
            audit.append(log)
            if i % 6 == 0:
                print(f"Independent period fits {i}/{len(jobs)}", flush=True)

    out.mkdir(exist_ok=True, parents=True)
    pd.DataFrame(
        audit,
        columns=["cut", "period", "fold_0based", "n_train", "n_heldout", "max_error"],
    ).to_csv(out / "fit_log.csv", index=False)

    periods, stats = {}, []
    for (cut, phase), keep in masks.items():
        scores = values[cut][keep].mean(axis=0)
        require(np.isfinite(scores).all() and scores.sum() > 0, "Invalid importance")
        part = pd.DataFrame(
            {
                "cut": cut,
                "period": phase,
                "feature": FEATURES,
                "mean_abs": scores,
                "pct": 100 * scores / scores.sum(),
            }
        ).set_index("feature")
        pct = part["pct"]
        part["rank"] = pct.rank(ascending=False, method="min").astype(int)
        part["within_dim_pct"] = (
            100 * pct / pct.groupby(part.index.str[0]).transform("sum")
        )
        periods[cut, phase] = part
        base = periods[2015, phase]
        top_ten = set(part.nlargest(10, "pct").index) & set(
            base.nlargest(10, "pct").index
        )
        stats.append(
            [
                cut,
                phase,
                keep.sum(),
                spearmanr(pct, base["pct"]).statistic,
                len(top_ten),
                pct[part.index.str.startswith("C")].sum(),
                part.loc["C2", "within_dim_pct"],
                *part.loc[["C2", "C4", "C5", "E3", "E5"], "rank"],
            ]
        )
    pd.concat(list(periods.values())).reset_index().to_csv(
        out / "period_weights.csv", index=False
    )
    pd.DataFrame(
        stats,
        columns=[
            "cut",
            "period",
            "n",
            "rho_vs_2015",
            "n_top10_vs_2015",
            "technology_pct",
            "C2_in_C_pct",
            "C2_rank",
            "C4_rank",
            "C5_rank",
            "E3_rank",
            "E5_rank",
        ],
    ).to_csv(out / "summary.csv", index=False)
