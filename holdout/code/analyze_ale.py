import os

for k in [
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
]:
    os.environ[k] = "1"
import json
from hashlib import sha256
from pathlib import Path

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sepcr_labels import read_panel
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.special import softmax
from scipy.stats import spearmanr
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

ROOT = Path(__file__).resolve().parents[1] / "outputs"
RES = ROOT / "results"
OUT = ROOT / "analysis"
OUT.mkdir(exist_ok=True)
FOCUS = "A1 B4 E3 E5".split()
TEXT = "A1 A4 B3 B4 C5 C4 D7 D2 E3 E5".split()


def save(t, name):
    t.to_csv(OUT / (name + ".csv"), index=False, encoding="utf-8-sig")


def rank(a, b):
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return np.nan
    return float(spearmanr(a, b).statistic)


def aggregate(A, k, count):
    return np.stack([np.mean(A[k == i], axis=0) for i in range(len(count))])


def endpoints(delta, weights):

    values = np.cumsum(np.vstack([np.zeros((1, delta.shape[1])), delta]), axis=0)
    return values - np.average(values[1:], axis=0, weights=weights)


def gap(X, Y):
    return float(np.max(np.abs(X - Y)))


def main():
    a = np.load(RES / "TreeSHAP.npz")
    orig = np.load(ROOT.parent / "reference/TreeSHAP.npz")
    for key in orig.files:
        np.testing.assert_array_equal(a[key], orig[key], err_msg=key)
    b = sha256((RES / "model.ubj").read_bytes()).hexdigest()
    original_digest = "dff3157960bd0dd5b8cfb018eeb9fc2e0d46c17dd7802b49c0ca2e6e9447e311"
    df = read_panel()
    f = a["features"].tolist()
    tr, te = train_test_split(np.arange(len(df)), test_size=0.3, random_state=42)
    np.testing.assert_array_equal(a["excel_row"], te + 2)
    X = df[f].values.astype(float)
    scale = MinMaxScaler().fit(X[tr])
    test = X[te]
    np.testing.assert_array_equal(test, a["X"])
    bst = xgb.Booster(params={"nthread": 1})
    bst.load_model(RES / "model.ubj")
    bst.set_param({"nthread": 1})
    raw = lambda x: bst.inplace_predict(
        scale.transform(x), predict_type="margin", strict_shape=True
    ).astype(np.float64)
    np.testing.assert_array_equal(raw(test), a["raw_score"])
    shap = a["shap"]
    smean = shap.mean(1)
    figdata = pd.read_csv(
        ROOT.parent / "reference/layout.csv.gz", float_precision="round_trip"
    )
    assert len(figdata) == len(te) * len(f)
    for j, name in enumerate(f):
        sheet = figdata.loc[figdata.feature == name].set_index("excel_row").loc[te + 2]
        np.testing.assert_array_equal(sheet.x_source, test[:, j])
        np.testing.assert_array_equal(sheet.signed_mean, smean[:, j])
    audit = {
        "model_sha256": b,
        "model_byte_identical": b == original_digest,
        "n_test": len(te),
        "figures_9_10_values_exact": smean.size,
        "refit_matches_saved_arrays": True,
        "features": len(f),
        "n_cities": df.id.nunique(),
        "shared_cities": len(set(df.id.iloc[tr]) & set(df.id.iloc[te])),
    }
    err = {
        "mean_ALE_vs_ALE_of_mean_raw": 0,
        "mean_ALE_probability_pp": 0,
        "weighted_mean_upper_ALE_raw": 0,
        "matched_group_SHAP": 0,
        "centered_class_mean": 0,
        "softmax_after_output_centering": 0,
    }
    edges_rows = []
    profiles = []
    summary = []
    class_rows = []
    for j, name in enumerate(f):
        x = test[:, j]
        for B in [10, 20]:

            q = np.unique(np.quantile(x, np.linspace(0, 1, B + 1), method="linear"))
            ix = np.searchsorted(q[1:-1], x, side="left")
            counts = np.bincount(ix, minlength=len(q) - 1)
            if np.any(counts == 0):
                q = np.delete(q, np.flatnonzero(counts == 0) + 1)
                ix = np.searchsorted(q[1:-1], x, side="left")
                counts = np.bincount(ix, minlength=len(q) - 1)
            K = len(counts)
            assert (
                counts.min() > 0
                and counts.sum() == len(x)
                and np.all(q[ix] <= x)
                and np.all(x <= q[ix + 1])
            )
            if name in TEXT:
                assert K == B
            low = test.copy()
            high = test.copy()
            low[:, j] = q[ix]
            high[:, j] = q[ix + 1]
            zl, zh = np.split(raw(np.concatenate([low, high])), 2)
            lp, hp = softmax(zl, axis=1), softmax(zh, axis=1)


            D = aggregate(
                np.column_stack([zh - zl, zh.mean(1) - zl.mean(1), 100 * (hp - lp)]),
                ix,
                counts,
            )
            full = endpoints(D, counts)
            rawA = full[:, :5]
            avgA = rawA.mean(1)
            pA = full[:, 6:]
            avgP = pA.mean(1)
            err["mean_ALE_vs_ALE_of_mean_raw"] = max(
                err["mean_ALE_vs_ALE_of_mean_raw"], gap(avgA, full[:, 5])
            )
            err["mean_ALE_probability_pp"] = max(
                err["mean_ALE_probability_pp"], float(abs(avgP).max())
            )
            err["weighted_mean_upper_ALE_raw"] = max(
                err["weighted_mean_upper_ALE_raw"],
                float(abs(np.average(rawA[1:], axis=0, weights=counts)).max()),
            )

            S = aggregate(shap[:, :, j], ix, counts)
            A = (rawA[:-1] + rawA[1:]) / 2
            am = A.mean(1)
            sm = S.mean(1)
            err["matched_group_SHAP"] = max(
                err["matched_group_SHAP"], gap(sm, aggregate(smean[:, j], ix, counts))
            )

            cS = S - sm[:, None]
            cA = A - am[:, None]
            err["centered_class_mean"] = max(
                err["centered_class_mean"], abs(cS.mean(1)).max(), abs(cA.mean(1)).max()
            )
            err["softmax_after_output_centering"] = max(
                err["softmax_after_output_centering"],
                gap(hp, softmax(zh - zh.mean(1, keepdims=True), axis=1)),
            )
            inf = dict(feature=name, requested_bins=B, bins=K)
            base_shift = float(np.average(sm - am, weights=counts))
            summary.append(
                dict(
                    **inf,
                    min_count=min(counts),
                    max_count=max(counts),
                    rho_mean=rank(sm, am),
                    rho_upper_edge=rank(sm, avgA[1:]),
                    median_rho_class_raw=np.nanmedian(
                        [rank(S[:, c], A[:, c]) for c in range(5)]
                    ),
                    median_rho_class_contrast=np.nanmedian(
                        [rank(cS[:, c], cA[:, c]) for c in range(5)]
                    ),
                    features_in_text=name in TEXT,
                    focus=name in FOCUS,
                    mean_shap_minus_ale=base_shift,
                )
            )
            for c in range(5):
                class_rows.append(
                    dict(
                        **inf,
                        SEPCR_class=c + 1,
                        rho_by_class_raw=rank(S[:, c], A[:, c]),
                        rho_contrast=rank(cS[:, c], cA[:, c]),
                    )
                )
            for k in range(K + 1):
                row = dict(
                    **inf,
                    edge=k,
                    x=q[k],
                    observations_in_left_bin=counts[k - 1] if k else 0,
                    ale_mean_raw=avgA[k],
                    direct_ale_raw=full[k, 5],
                    mean_probability_ale_pp=avgP[k],
                )
                for c in range(5):
                    row[f"ale_raw_C{c + 1}"] = rawA[k, c]
                    row[f"ale_prob_pp_C{c + 1}"] = pA[k, c]
                edges_rows.append(row)
            for k in range(K):
                row = dict(
                    **inf,
                    bin=k + 1,
                    n=counts[k],
                    x_lower=q[k],
                    x_median=np.median(x[ix == k]),
                    x_upper=q[k + 1],
                    shap_mean_raw=sm[k],
                    ale_mean_raw=am[k],
                    ale_left=avgA[k],
                    ale_right=avgA[k + 1],
                    local_difference=avgA[k + 1] - avgA[k],
                )
                for c in range(5):
                    row[f"shap_C{c + 1}"] = S[k, c]
                    row[f"ale_C{c + 1}"] = A[k, c]
                profiles.append(row)
    assert max(err.values()) < 1.0e-10
    tab = pd.DataFrame(summary)
    edges = pd.DataFrame(edges_rows)
    profiles = pd.DataFrame(profiles)
    byclass = pd.DataFrame(class_rows)
    save(tab, "all_predictors")
    save(byclass, "classwise_spearman")
    save(edges, "edges")
    save(profiles, "profiles")
    stats = tab.pivot(index="feature", columns="requested_bins", values="rho_mean").loc[
        TEXT
    ]
    stats.columns = ["rho_10", "rho_20"]
    save(stats.reset_index(), "Table_R1")
    print(stats.round(4))
    print("10- and 20-bin medians for ten predictors:", stats.median().round(4))
    print("Class-specific results, raw margins and class contrasts")
    for t in ["rho_by_class_raw", "rho_contrast"]:
        print(
            byclass[byclass.requested_bins == 10]
            .pivot(index="feature", columns="SEPCR_class", values=t)
            .loc[FOCUS]
            .round(4)
        )
    audit["max_abs_errors"] = err
    (OUT / "audit.json").write_text(
        json.dumps(audit, indent=2, default=float), encoding="utf-8"
    )
    print(audit)


if __name__ == "__main__":
    main()
