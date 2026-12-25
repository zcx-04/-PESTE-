import hashlib
import json
from pathlib import Path

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sepcr_labels import read_panel, jenks_breaks
import numpy as np
import pandas as pd
from scipy.special import softmax

R = Path(__file__).resolve().parents[1] / "outputs" / "figures"
a = np.load(R.parent / "results/TreeSHAP.npz")
checks = []


def report(s):
    checks.append(s)
    print(s)


with np.load(R.parents[1] / "reference/TreeSHAP.npz") as ref:
    for key in ref.files:
        np.testing.assert_array_equal(a[key], ref[key])
info = json.loads((R.parent / "results/fit.json").read_text(encoding="utf-8"))
w = R.parents[2] / "data/source.xlsx"
assert hashlib.sha256(w.read_bytes()).hexdigest() == info["sha256"]
sheet = read_panel(w)
np.testing.assert_array_equal(jenks_breaks(sheet.y), info["cutoffs"])
f = a["features"].tolist()
X, s, b, z = (a[key] for key in ("X", "shap", "bias", "raw_score"))
n, k, p = s.shape
assert (n, k, p) == (1233, 5, 26)
test = sheet.iloc[a["excel_row"] - 2]
np.testing.assert_array_equal(X, test[f].to_numpy(float))
np.testing.assert_array_equal(a["y"], test.jenks_class)
report(
    f"Input SHA256 verified. {n} test rows, {p} features, {k} classes. Test predictors and labels verified."
)
m = s.mean(axis=1)
assert np.max(abs(s.sum(2) + b - z)) < 1e-4
assert np.max(abs(softmax(z, axis=1) - a["probability"])) < 1e-6
err = abs(m.sum(1) + b.mean(1) - z.mean(1)).max()
assert err < 1e-4
report(f"Max error reconstructing the mean raw score with mean baseline: {err:.10g}.")
center = z - z.mean(1, keepdims=True)
dp = np.max(abs(softmax(z, axis=1) - softmax(center, axis=1)))
dc = np.count_nonzero(z.argmax(1) != center.argmax(1))
assert dp < 1e-12 and dc == 0
report(
    f"After subtracting each row mean from all five margins: max probability delta {dp:.6g}, changed predictions {dc}/{n}."
)
layout = pd.read_csv(R / "layout.csv", float_precision="round_trip")
pair = layout.set_index(["excel_row", "feature"])
for j, feat in enumerate(f):
    d = pair.xs(feat, level="feature").loc[a["excel_row"]]
    np.testing.assert_array_equal(d.signed_mean, m[:, j])
    np.testing.assert_array_equal(d.x_source, X[:, j])
report(
    "All 32,058 plotted pairs in layout.csv match the input features and signed means."
)
ranking = pd.DataFrame(
    {
        "feature": f,
        "mean_absolute_SHAP": np.abs(s).mean((0, 1)),
        "mean_abs_of_signed_mean": np.abs(m).mean(0),
    }
)
for field in ["mean_absolute_SHAP", "mean_abs_of_signed_mean"]:
    ranking["rank_" + field] = (
        ranking[field].rank(ascending=False, method="min").astype(int)
    )
ranking.sort_values("rank_mean_absolute_SHAP").to_csv(
    R / "importance_comparison.csv", index=False, encoding="utf-8-sig"
)
report(ranking.loc[ranking.feature == "B4"].to_string(index=False))


def group(feat, mask, label):
    j = f.index(feat)
    u = X[mask, j]
    v = m[mask, j]
    by_class = s[mask, :, j].mean(0)
    return {
        "feature": feat,
        "group": label,
        "n": len(v),
        "x_min": u.min(),
        "x_median": np.median(u),
        "x_max": u.max(),
        "signed_mean": v.mean(),
        "n_positive": int(sum(v > 0)),
        "n_negative": int(sum(v < 0)),
        "min_signed": v.min(),
        "max_signed": v.max(),
        **{f"mean_C{i + 1}": y for i, y in enumerate(by_class)},
    }


groups = []
for jcode in "A1 A4 B3 B4 C4 C5 D2 D7 E3 E5".split():

    bins = pd.qcut(X[:, f.index(jcode)], 20, labels=False, duplicates="drop")
    for q in np.unique(bins):
        groups.append(group(jcode, bins == q, f"Q{q + 1:02d}"))
g = pd.DataFrame(groups)
g.to_csv(R / "profiles.csv", index=False, encoding="utf-8-sig")
report(
    "A1 groups with negative signed average: %d/%d."
    % ((g.loc[g.feature == "A1", "signed_mean"] < 0).sum(), (g.feature == "A1").sum())
)
main = []
for feat, edges in [
    ("A1", [-np.inf, 50, 60, 70, np.inf]),
    ("E5", [-np.inf, 5, 10, 17, 22, np.inf]),
]:
    x = X[:, f.index(feat)]
    for lo, hi in zip(edges[:-1], edges[1:]):
        main.append(group(feat, (x >= lo) & (x < hi), f"[{lo:g}, {hi:g})"))
out = pd.DataFrame(main)
out.to_csv(R / "A1_E5.csv", index=False, encoding="utf-8-sig")
report(out.round(5).to_string(index=False))
(R / "validation.txt").write_text("\n".join(checks) + "\n", encoding="utf-8")
