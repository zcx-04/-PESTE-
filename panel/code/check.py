from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1] / "outputs"


def read(name, folder="results"):
    return pd.read_csv(ROOT / folder / (name + ".csv"), float_precision="round_trip")


def same(a, b):
    np.testing.assert_allclose(a, b, rtol=1e-11, atol=1e-11)


t = read("test_membership", "audit").set_index("row")
assert len(t) == 4109 and t.id.nunique() == 274 and t.index.is_unique
assert t.groupby("id").city.nunique().eq(1).all()
assert (
    set(t[t.random == 1].id).issubset(set(t[t.random == 0].id))
    and t[t.random == 1].id.nunique() == 272
)
assert ((t.year >= 2020) == t.time.eq(1)).all() and t.joint.eq(t.time * t.city).all()
for k in range(1, 6):
    inner = t[[f"city_{k}_inner_{i}" for i in range(1, 4)]]
    assert inner.sum(axis=1).eq(t.city != k).all()
    assert inner.groupby(t.id).nunique().eq(1).all().all()
for j, end in enumerate([2013, 2015, 2017], 1):
    assert t[f"time_1_inner_{j}"].eq(t.year.between(end + 1, end + 2)).all()
a = read("splits_and_features", "audit")
assert a[a.design.isin(["city", "joint"])].overlap.eq(0).all()
g = a[a.design.isin(["time", "joint"])]
assert (g.train_end < g.test_start).all()
assert a.query("design=='city' and inner==0").D1_neighbors.eq("B3|C1|C2|C5|D4").all()
m = read("inner_metrics")
assert len(m) == 432 and m.warnings.sum() == 0
key = ["design", "fold", "model"]
q = m.groupby(key + ["candidate"], as_index=False).macro_auc.mean()
sel = (
    q.sort_values(["macro_auc", "candidate"], ascending=[False, True])
    .drop_duplicates(key)
    .set_index(key)
    .sort_index()
)
w = read("winners").set_index(key).sort_index()
assert sel.index.equals(w.index)
same(sel.candidate, w.candidate)
same(sel.macro_auc, w.inner_mean_auc)
checks = 0
for name in [
    "fixed",
    "nested",
    "selection",
    "rf_script",
    "all27",
    "trainjenks",
    "trainquintile",
]:
    p = read(name + "_predictions")
    s = read(name + "_summary").set_index(["design", "model"])
    assert len(s) == p.groupby(["design", "model"]).ngroups
    assert read(name + "_folds").warnings.sum() == 0
    for (design, model), g in p.groupby(["design", "model"]):
        r = s.loc[(design, model)]
        h = t.loc[g.row]
        assert g.row.is_unique and len(g) == r.n == t[design].gt(0).sum()
        same(h[design], g.fold)
        same(h.id, g.id)
        same(h.year, g.year)
        if name not in ("trainjenks", "trainquintile"):
            same(h["y.1"], g.true)
        if name == "nested":
            for k, f in g.groupby("fold"):
                assert f.candidate.eq(w.loc[(design, k, model), "candidate"]).all()
        same((g.true == g.pred).mean(), r.accuracy)
        same(r.accuracy, r.weighted_recall)
        for method in ["macro", "weighted"]:
            same(f1_score(g.true, g.pred, average=method), r[method + "_f1"])
        auc = []
        for c in range(1, 6):
            pos = g.true.to_numpy() == c
            n = pos.sum()
            stat = (rankdata(g["score_" + str(c)])[pos].sum() - n * (n + 1) / 2) / (
                n * (len(g) - n)
            )
            same(stat, r["auc_" + str(c)])
            auc.append(stat)
        same(np.mean(auc), r.macro_auc)
        checks += 1
    if name in ["fixed", "nested"]:
        for v in read("paired_city_bootstrap").itertuples():
            if v.setting == name:
                same(
                    v.diff,
                    s.loc[(v.design, "XGB"), "macro_auc"]
                    - s.loc[(v.design, "RF"), "macro_auc"],
                )
print(
    "PASS:",
    checks,
    "pooled comparisons, all panel splits, 432 inner fits and 36 parameter selections.",
)
