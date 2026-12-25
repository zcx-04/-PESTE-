import os

for k in [
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
]:
    os.environ[k] = "1"
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.special import softmax
from scipy.stats import spearmanr

P = Path(__file__).resolve().parents[1] / "outputs"
F = "A1 B4 E3 E5 A4 B3 C5 C4 D7 D2".split()
XGB = xgb.Booster({"nthread": 1})
XGB.load_model(P / "results/model.ubj")
XGB.set_param({"nthread": 1})
d = np.load(P / "results/TreeSHAP.npz")
s = pd.read_csv(P / "results/training_scaler.csv", float_precision="round_trip")
assert s.feature.tolist() == list(d["features"])
X = d["X"]
n = len(X)


def predict(a):
    scaled = a * s.scale.to_numpy() + s.offset.to_numpy()
    return XGB.predict(xgb.DMatrix(scaled, nthread=1), output_margin=True).astype(float)


np.testing.assert_array_equal(predict(X), d["raw_score"])
jobs = []
inputs = []
for nbins in (10, 20):
    for f in F:
        j = s.feature.tolist().index(f)
        ranks, edges = pd.qcut(X[:, j], nbins, labels=False, retbins=True)
        assert len(edges) == nbins + 1
        jobs.append((f, j, nbins, ranks, edges))
        for z in (0, 1):
            a = X.copy()
            a[:, j] = edges[ranks + z]
            inputs.append(a)
y = predict(np.vstack(inputs)).reshape(len(jobs), 2, n, 5)
export = []
prob = 0
for (f, j, k, r, e), m in zip(jobs, y):
    direct = pd.Series(m[1].mean(1) - m[0].mean(1)).groupby(r).mean().cumsum()
    v = np.r_[0, direct.to_numpy()]
    v -= np.average(v[1:], weights=np.bincount(r))
    shap = pd.Series(d["shap"][:, :, j].mean(1)).groupby(r).mean().to_numpy()
    z = softmax(m, axis=2)
    diffprob = pd.DataFrame(z[1] - z[0]).groupby(r).mean().cumsum().mean(1)
    prob = max(prob, abs(diffprob).max())
    export.append(
        pd.DataFrame(
            {
                "feature": f,
                "bin": np.arange(1, k + 1),
                "s_alt": shap,
                "a_alt": (v[:-1] + v[1:]) / 2,
                "bins": k,
            }
        )
    )
q = pd.concat(export)
orig = pd.read_csv(P / "analysis/profiles.csv", float_precision="round_trip")
cmp = q.merge(orig, on=["feature", "bins", "bin"], validate="one_to_one")
assert len(cmp) == 300
stats = pd.read_csv(
    P / "analysis/all_predictors.csv", float_precision="round_trip"
).set_index(["feature", "requested_bins"])
diff = max(
    abs(spearmanr(t.s_alt, t.a_alt).statistic - stats.loc[key, "rho_mean"])
    for key, t in cmp.groupby(["feature", "bins"])
)
report = {
    "pairs": len(cmp),
    "max_abs_shap_error": abs(cmp.s_alt - cmp.shap_mean_raw).max(),
    "max_abs_ale_error": abs(cmp.a_alt - cmp.ale_mean_raw).max(),
    "max_abs_rho_error": diff,
    "max_unscaled_class_mean_probability_error": prob,
}
assert max(list(report.values())[1:]) < 1e-12
(P / "analysis/check.json").write_text(json.dumps(report, indent=2, default=float))
print(report)
