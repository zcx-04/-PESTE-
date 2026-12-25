import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from temporal_models import CUTS, FEATURES, PHASES, ROOT, require

REF = ROOT / "reference"
NAMES = ("C2", "C4", "C5", "E3", "E5")
YEARS = sorted(CUTS)


def close(x, y):
    np.testing.assert_allclose(x, y, rtol=1e-10, atol=1e-10)


def rho(x, y):

    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return np.nan
    result = np.corrcoef(rankdata(x), rankdata(y))[0, 1]
    close(result, spearmanr(x, y).statistic)
    return result


def compare_files(actual, archived):
    pd.testing.assert_frame_equal(
        pd.read_csv(actual),
        pd.read_csv(archived),
        check_exact=False,
        rtol=1e-10,
        atol=1e-10,
        obj=actual.name,
    )


def check_rows(panel, source, mode):

    path = source / mode
    folds = panel.folds(mode)
    rows = np.concatenate([te for _, te in folds])
    fold_ids = np.concatenate(
        [np.full(len(te), k) for k, (_, te) in enumerate(folds, 1)]
    )
    years, x = panel.years[rows], panel.X[rows]
    grid = pd.read_csv(path / "grid.csv", float_precision="round_trip")
    coefs = pd.read_csv(path / "spearman.csv").set_index(["bins", "last_early_year"])
    imp = pd.read_csv(path / "importance.csv").set_index(
        ["bins", "last_early_year", "feature"]
    )
    profiles = pd.read_csv(path / "curve_pairs.csv").groupby(
        ["bins", "period", "feature"]
    )
    curves = pd.read_csv(path / "curve_rho.csv")
    require(
        len(curves) == 156 and len(imp) == 260 and len(coefs) == 10, "Incomplete tables"
    )

    for r in curves.itertuples():
        t = profiles.get_group((r.bins, r.period, r.feature))
        close([r.actual_bins, r.min_count], [len(t), t.n.min()])
        close(r.rho, rho(t.signed_mean_SHAP, t.signed_mean_ALE))

    data = {}
    for bins in (10, 20):
        v = pd.read_csv(path / f"values_{bins}.csv")
        np.testing.assert_array_equal(v.excel_row, rows + 2)
        np.testing.assert_array_equal(v.fold, fold_ids)
        np.testing.assert_array_equal(v.year, years)
        for j, name in enumerate(FEATURES):
            g = grid[(grid.feature == name) & (grid.bins == bins)]
            close(g.lower.to_numpy()[1:], g.upper.to_numpy()[:-1])
            close([g.lower.iloc[0], g.upper.iloc[-1]], [x[:, j].min(), x[:, j].max()])
            idx = np.digitize(x[:, j], g.upper.to_numpy()[:-1], right=True)
            close(np.bincount(idx, minlength=len(g)), g.n)
            close(np.bincount(idx[years <= 2015], minlength=len(g)), g.n_pre)
            curve = g[["ALE1", "ALE2", "ALE3", "ALE4", "ALE5"]].to_numpy()
            close(np.average(curve, axis=0, weights=g.n), np.zeros(5))
            close(np.abs(curve).mean(axis=1)[idx], v["ALE_" + name])

        for cut in range(2013, 2018):
            row = coefs.loc[bins, cut]
            close([row.n_pre, row.n_post], [(years <= cut).sum(), (years > cut).sum()])
            part = imp.xs((bins, cut), level=[0, 1]).loc[FEATURES]
            for m, prefix in (("S", "SHAP_"), ("A", "ALE_")):
                scores = v[[prefix + f for f in FEATURES]]
                require(
                    np.isfinite(scores).all().all() and (scores >= 0).all().all(),
                    "Invalid absolute contributions",
                )
                means = scores.groupby(years > cut).mean().to_numpy()
                share = 100 * means / means.sum(axis=1, keepdims=True)
                for k, p in enumerate(["pre", "post"]):
                    key = f"{m}_{p}"
                    close(means[k], part[key])
                    close(share[k], part[key + "_pct"])
                    close(rankdata(-share[k], method="min"), part[key + "_rank"])
                delta = share[1] - share[0]
                close(delta, part[m + "_change_pp"])
                data[bins, cut, m] = np.vstack([share, delta])
            s, a = data[bins, cut, "S"], data[bins, cut, "A"]
            close(
                [
                    *map(rho, s, a),
                    rho(s[0], s[1]),
                    rho(a[0], a[1]),
                    (s[2] * a[2] > 0).sum(),
                ],
                [
                    row.rho_pre,
                    row.rho_post,
                    row.rho_delta,
                    row.rho_SHAP_time,
                    row.rho_ALE_time,
                    row.same_sign,
                ],
            )
    return data


def write_checked(out, name, rows, columns):
    target = out / (name + ".csv")
    frame = pd.DataFrame(rows, columns=columns.split())
    frame.to_csv(target, index=False, encoding="utf-8-sig")
    compare_files(target, REF / "results" / target.name)


def response_tables(data, out):
    archived = pd.read_csv(REF / "rank_checks.csv").set_index("first_period_end")
    r1, r2, bins_check = [], [], []
    for bins in (10, 20):
        for year in YEARS:
            s, a = data[bins, year, "S"], data[bins, year, "A"]
            metrics = [*map(rho, s, a), rho(s[0], s[1]), rho(a[0], a[1])]
            count = (s[2] * a[2] > 0).sum()
            r2.append(
                [
                    bins,
                    year,
                    *metrics,
                    count,
                    *a[2, [FEATURES.index(f) for f in ("C2", "C5", "C4")]],
                ]
            )
            if bins == 10:
                z = archived.loc[year]
                close(
                    [*metrics, count],
                    [
                        z.SHAP_vs_ALE_pre_pct,
                        z.SHAP_vs_ALE_post_pct,
                        z.SHAP_vs_ALE_change_pp,
                        z.S_pre_vs_post,
                        z.A_pre_vs_post,
                        z.n_same_sign,
                    ],
                )
                sr = list(map(rho, s, data[10, 2015, "S"]))
                ar = list(map(rho, a, data[10, 2015, "A"]))
                close(
                    sr,
                    [z.S_pre_vs_baseline, z.S_post_vs_baseline, z.S_change_vs_baseline],
                )
                close(
                    ar,
                    [z.A_pre_vs_baseline, z.A_post_vs_baseline, z.A_change_vs_baseline],
                )
                if year != 2015:
                    r1.append([year, *sr])
                bins_check.append([year, *map(rho, a, data[20, year, "A"])])
    write_checked(
        out,
        "R6_1",
        r1,
        "first_period_end pre_vs_baseline post_vs_baseline change_vs_baseline",
    )
    write_checked(
        out,
        "R6_2",
        r2,
        "bins first_period_end SHAP_ALE_pre SHAP_ALE_post "
        "SHAP_ALE_change SHAP_interperiod ALE_interperiod same_direction_count "
        "ALE_C2_change_pp ALE_C5_change_pp ALE_C4_change_pp",
    )
    write_checked(
        out,
        "ALE_bins",
        bins_check,
        "first_period_end ALE_pre_10_vs_20 ALE_post_10_vs_20 ALE_change_10_vs_20",
    )

    tech = []

    def describe(label, year, values):
        for period, vector in zip(("pre", "post"), values):
            x = pd.Series(vector, index=FEATURES)
            total = x[x.index.str.startswith("C")].sum()
            rank = x.rank(ascending=False)
            tech.append(
                [
                    label,
                    year,
                    period,
                    total,
                    100 * x.C2 / total,
                    100 * (x.C4 + x.C5) / total,
                    *rank.loc[list(NAMES)],
                ]
            )

    for (bins, year, method), values in data.items():
        if year in YEARS and (method == "A" or bins == 10):
            describe("SHAP" if method == "S" else f"ALE{bins}", year, values[:2])
    write_checked(
        out,
        "technology",
        tech,
        "method first_period_end period tech_total_pct "
        "C2_within_tech_pct C4_C5_within_tech_pct rank_C2 rank_C4 rank_C5 rank_E3 rank_E5",
    )


def check_separate(panel, path, out):
    logs = pd.read_csv(path / "fit_log.csv").set_index(["cut", "period", "fold_0based"])
    require(
        len(logs) == 30 and logs.index.is_unique and (logs.max_error < 1e-4).all(),
        "Invalid independent fit checks",
    )
    weights = pd.read_csv(path / "period_weights.csv")
    summary = pd.read_csv(path / "summary.csv").set_index(["cut", "period"])
    shares = {}
    for cut in CUTS:
        for period in PHASES:
            mask = panel.years <= cut if period == "early" else panel.years > cut
            for k, (tr, te) in enumerate(panel.folds("city5")):
                log = logs.loc[cut, period, k]
                close([log.n_train, log.n_heldout], [mask[tr].sum(), mask[te].sum()])
            part = weights[(weights.cut == cut) & (weights.period == period)].set_index(
                "feature"
            )
            score = part.mean_abs
            close(part.pct, 100 * score / score.sum())
            close(part["rank"], rankdata(-score, method="min"))
            close(
                part.within_dim_pct,
                100 * score / score.groupby(part.index.str[0]).transform("sum"),
            )
        x = weights[weights.cut == cut].pivot(
            index="feature", columns="period", values="pct"
        )
        shares[cut] = x.loc[FEATURES, list(PHASES)]

    rows = []
    base = shares[2015]
    for cut in YEARS:
        x = shares[cut]
        change = x.late - x.early
        coeff = [rho(x[p], base[p]) for p in PHASES]
        close(coeff, [summary.loc[(cut, p), "rho_vs_2015"] for p in PHASES])
        ranks = x.rank(ascending=False)
        rows.append(
            [
                cut,
                *coeff,
                rho(change, base.late - base.early),
                *change.loc[["C2", "C5", "C4"]],
                *ranks.loc["C2"],
                *ranks.loc["C5"],
            ]
        )
    write_checked(
        out,
        "independent_tests",
        rows,
        "last_early_year early_vs_baseline "
        "late_vs_baseline change_vs_baseline C2_change_pp "
        "C5_change_pp C4_change_pp C2_rank_pre C2_rank_post C5_rank_pre C5_rank_post",
    )


def verify(panel, source, out):
    out.mkdir(parents=True, exist_ok=True)
    if source != REF:
        files = (
            "curve_pairs",
            "curve_rho",
            "grid",
            "importance",
            "spearman",
            "values_10",
            "values_20",
        )
        for group in ("city5", "saved"):
            for name in files:
                compare_files(
                    source / group / f"{name}.csv", REF / group / f"{name}.csv"
                )
            log = pd.read_csv(source / group / "fit_log.csv")
            splits = panel.folds(group)
            close(log.fold, np.arange(1, len(splits) + 1))
            close(log.n_train, [len(tr) for tr, _ in splits])
            close(log.n_heldout, [len(te) for _, te in splits])
            require(
                ((log.max_error >= 0) & (log.max_error < 1e-4)).all(),
                "Invalid pooled additivity check",
            )
        for name in ("fit_log", "period_weights", "summary"):
            compare_files(
                source / "independent" / f"{name}.csv",
                REF / "independent" / f"{name}.csv",
            )
    grouped = check_rows(panel, source, "city5")
    check_rows(panel, source, "saved")
    response_tables(grouped, out)
    check_separate(panel, source / "independent", out)
    print("Temporal checks passed. Summary tables:", out)
