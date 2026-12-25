import hashlib
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

import validate as v
from sepcr_labels import CANDIDATES, SOURCE, jenks_breaks

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE / "outputs"
SCORES = [f"score_{i}" for i in range(1, 6)]
MODELS = list(v.G)
TUNED = [model for model in MODELS if model != "LinearSVC"]
DESIGNS = ["random", "city", "time", "joint"]
BENCHMARK = ["city", "time"]


def read(name, folder="results"):
    return pd.read_csv(ROOT / folder / (name + ".csv"), float_precision="round_trip")


def same(a, b):
    np.testing.assert_allclose(a, b, rtol=1e-11, atol=1e-11)


def check_splits():
    raw, d = v.load(SOURCE)
    versions = json.loads((ROOT / "audit/versions.json").read_text())
    assert versions["sha256"] == hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    cuts = read("global_jenks_cutpoints", "audit")
    assert cuts.n.tolist() == [4110] and v.COLS == CANDIDATES
    breaks = cuts[[f"cut_{i}" for i in range(1, 5)]].to_numpy()[0]
    np.testing.assert_array_equal(breaks, jenks_breaks(raw.y))

    expected = (raw.y.to_numpy()[:, None] > breaks).sum(axis=1) + 1
    np.testing.assert_array_equal(raw.jenks_class, expected)
    ranges = raw.groupby("jenks_class").y.agg(["size", "min", "max"])
    pd.testing.assert_frame_equal(
        ranges, read("label_ranges", "audit").set_index("jenks_class"), check_exact=True
    )
    t = read("test_membership", "audit").set_index("row")
    assert t.index.is_unique and set(t.index) == set(raw.row)
    np.testing.assert_array_equal(
        t.loc[raw.row, ["id", "year", "jenks_class"]],
        raw[["id", "year", "jenks_class"]],
    )
    assert t.groupby("id").city.nunique().eq(1).all()
    assert t.loc[t.random == 1, "id"].nunique() == 272
    assert ((t.year >= 2020) == t.time.eq(1)).all()
    assert t.joint.eq(t.time * t.city).all()
    details = read("splits_and_features", "audit").set_index(
        ["design", "fold", "inner"]
    )
    assert len(details) == 30 and details.index.is_unique
    matrices = []
    links = read("Fig6_D1_pairs_by_fold", "audit").set_index(["fold", "paired_with"])
    for (design, k), (tr, test) in v.design(d).items():
        np.testing.assert_array_equal(
            np.sort(t.index[t[design] == k]), np.sort(d.row.iloc[test])
        )
        for j, (u, w) in enumerate([(tr, test)] + v.inner(d, tr, design)):
            if j:
                assert set(u).union(w) <= set(tr)
                selected = t[f"{design}_{k}_inner_{j}"].eq(1)
                np.testing.assert_array_equal(
                    np.sort(t.index[selected]), np.sort(d.row.iloc[w])
                )
            assert set(u).isdisjoint(w)
            a, b = d.iloc[u], d.iloc[w]
            assert a.jenks_class.nunique() == b.jenks_class.nunique() == 5
            row = details.loc[(design, k, j)]
            assert (row.n_train, row.n_eval) == (len(u), len(w))
            assert (row.train_cities, row.eval_cities) == (
                a.id.nunique(),
                b.id.nunique(),
            )
            assert row.overlap == len(set(a.id) & set(b.id))
            if design in ("city", "joint"):
                assert row.overlap == 0
            if design in ("time", "joint"):
                assert a.year.max() < b.year.min()

            corr = a[CANDIDATES].corr()
            abs_r = corr.abs()
            np.fill_diagonal(abs_r.values, 0.0)
            counts = abs_r.ge(0.70).sum()
            order = sorted(CANDIDATES, key=lambda c: (-counts[c], -abs_r[c].sum(), c))
            assert row["drop"] == order[0] and row.degree == counts[order[0]]
            assert row.runner == order[1] and row.runner_degree == counts[order[1]]
            neighbours = counts.index[abs_r["D1"] >= 0.70]
            assert row.D1_neighbors == "|".join(neighbours)
            if design == "city" and j == 0:
                matrices.append(corr.to_numpy())
                assert set(links.loc[k].index) == set(neighbours)
                same(
                    links.loc[k].loc[neighbours, "Pearson_r"],
                    corr.loc[neighbours, "D1"],
                )
    stored = read("Fig6_mean_train_pearson", "audit").set_index("feature")
    assert list(stored.index) == list(stored.columns) == CANDIDATES
    same(np.mean(matrices, axis=0), stored.to_numpy())
    return t


def check_tuning():
    assert json.loads((ROOT / "results/candidates.json").read_text()) == v.G
    m = read("inner_metrics")
    key = ["design", "fold", "model"]
    assert len(m) == 432 and m.warnings.eq(0).all()
    candidates = key + ["candidate"]
    assert not m.duplicated(candidates + ["inner"]).any()
    assert set(m.inner) == {1, 2, 3} and set(m.model) == set(TUNED)
    assert set(m.candidate) == {0, 1, 2, 3} and m.macro_auc.between(0, 1).all()
    q = (
        m.groupby(candidates, as_index=False)
        .macro_auc.mean()
        .rename(columns={"macro_auc": "inner_mean_auc"})
    )
    assert len(q) == 144
    expected = q.sort_values(
        ["inner_mean_auc", "candidate"], ascending=[False, True]
    ).drop_duplicates(key)
    family = expected.sort_values(
        ["inner_mean_auc", "model"], ascending=[False, True]
    ).drop_duplicates(key[:2])
    for name, table, cols in (
        ("candidate_means", q, candidates),
        ("winners", expected, key),
        ("inner_family_winners", family, key[:2]),
    ):
        pd.testing.assert_frame_equal(
            table.set_index(cols).sort_index(),
            read(name).set_index(cols).sort_index(),
            rtol=1e-12,
            atol=1e-12,
        )
    return expected.set_index(key), family.set_index(key[:2])


def check_metrics(g, r):

    truth, pred = g.true.to_numpy(), g.pred.to_numpy()
    assert np.isfinite(g[SCORES]).all().all() and set(pred) <= set(range(1, 6))
    cm = np.zeros((5, 5), dtype=int)
    np.add.at(cm, (truth - 1, pred - 1), 1)
    actual, predicted = cm.sum(axis=1), cm.sum(axis=0)
    assert (actual > 0).all()
    same(cm.trace() / len(g), r.accuracy)
    for metric, score in {
        "precision": cm.diagonal() / np.maximum(1, predicted),
        "recall": cm.diagonal() / actual,
        "f1": 2 * cm.diagonal() / (actual + predicted),
    }.items():
        same(score.mean(), r["macro_" + metric])
        same(np.average(score, weights=actual), r["weighted_" + metric])
    auc = []
    for level, col in enumerate(SCORES, 1):
        pos = truth == level
        n = pos.sum()
        stat = (rankdata(g[col])[pos].sum() - n * (n + 1) / 2) / (n * (len(g) - n))
        same(stat, r[f"auc_{level}"])
        auc.append(stat)
    same(np.mean(auc), r.macro_auc)
    return cm


def check_predictions(t, winners, family):
    settings = {
        "fixed": (DESIGNS, MODELS),
        "nested": (BENCHMARK, TUNED),
        "selection": (BENCHMARK, ["InnerWinner"]),
        "all27": (BENCHMARK, TUNED),
        "rf_script": (DESIGNS, ["RF"]),
    }
    nested = read("nested_predictions")
    lookup = nested.set_index(["design", "model", "fold"]).sort_index()
    checks = 0
    folds_checked = 0
    for name, (designs, models) in settings.items():
        p = nested if name == "nested" else read(name + "_predictions")
        s = read(name + "_summary").set_index(["design", "model"])
        folds = (
            read(name + "_folds").set_index(["design", "model", "fold"]).sort_index()
        )
        cm = (
            read(name + "_confusion")
            .set_index(["design", "model", "true"])
            .sort_index()
        )
        assert s.index.is_unique and set(s.index) == set(product(designs, models))
        assert set(s.index) == set(p.groupby(["design", "model"]).groups)
        assert folds.index.is_unique and folds.warnings.eq(0).all()
        assert len(folds) == p.groupby(["design", "model", "fold"]).ngroups
        assert len(cm) == len(s) * 5 and cm.index.is_unique
        for (design, model), g in p.groupby(["design", "model"]):
            r = s.loc[(design, model)]
            h = t.loc[g.row]
            assert g.row.is_unique and len(g) == r.n == t[design].gt(0).sum()
            np.testing.assert_array_equal(
                h[[design, "id", "year", "jenks_class"]],
                g[["fold", "id", "year", "true"]],
            )
            expected = check_metrics(g, r)
            np.testing.assert_array_equal(
                expected, cm.loc[(design, model)].sort_index()
            )
            checks += 1
            for k, f in g.groupby("fold"):
                record = folds.loc[(design, model, k)]
                if name == "nested":
                    candidate = winners.loc[(design, k, model), "candidate"]
                elif name == "selection":
                    choice = family.loc[(design, k)]
                    assert record.chosen == choice.model
                    candidate = choice.candidate
                    match = (
                        lookup.loc[(design, choice.model, k)]
                        .set_index("row")
                        .sort_index()
                    )
                    same(
                        f.set_index("row").sort_index()[["pred", *SCORES]],
                        match[["pred", *SCORES]],
                    )
                else:
                    candidate = 1 if name == "rf_script" else 0
                assert record.candidate == candidate and f.candidate.eq(candidate).all()
                check_metrics(f, record)
                folds_checked += 1
            for measure, col in [("auc", "macro_auc"), ("accuracy", "accuracy")]:
                x = folds.loc[(design, model), col]
                same(
                    [x.mean(), x.std()],
                    [r["fold_mean_" + measure], r["fold_sd_" + measure]],
                )
    return checks, folds_checked


def check_comparisons():
    paired = read("paired_city_bootstrap")
    assert len(paired) == 5 and not paired.duplicated(["setting", "design"]).any()
    assert paired.n_cities.eq(274).all() and paired.n_resamples.eq(2000).all()
    assert paired.n_valid.between(1, 2000).all()
    for r in paired.itertuples():
        s = read(r.setting + "_summary").set_index(["design", "model"])
        same(
            [r.xgb, r.rf, r.diff],
            [
                s.loc[(r.design, "XGB"), "macro_auc"],
                s.loc[(r.design, "RF"), "macro_auc"],
                r.xgb - r.rf,
            ],
        )
        assert r.xgb_lo <= r.xgb_hi and r.rf_lo <= r.rf_hi and r.diff_lo <= r.diff_hi
    old = pd.read_csv(
        HERE / "reference/jenks_benchmarks.csv", float_precision="round_trip"
    ).set_index(["design", "model"])
    current = pd.concat(
        [read("fixed_summary"), read("rf_script_summary").assign(model="RF_script")]
    ).set_index(["design", "model"])
    assert len(old) == 9 and old.index.is_unique
    pd.testing.assert_frame_equal(
        current.loc[old.index, old.columns], old, rtol=1e-8, atol=1e-9
    )
    for stem, ext in product(
        ["Fig6_training_correlations", "Fig7_grouped_ROC", "FigS_validation_designs"],
        ["png", "pdf"],
    ):
        assert (ROOT / "figures" / f"{stem}.{ext}").stat().st_size > 0


if __name__ == "__main__":
    membership = check_splits()
    n_total, n_fold = check_predictions(membership, *check_tuning())
    check_comparisons()
    print(
        f"PASS: 4110 Jenks levels, 30 splits, 432 inner fits, 36 parameter selections, {n_fold} held-out and {n_total} pooled evaluations, 9 prior benchmarks."
    )
