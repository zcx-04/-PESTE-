import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from temporal_models import FEATURES, N_CLASS, explain, require

BINS = (10, 20)
END_YEARS = range(2013, 2018)


def groups(x, count):

    edges = np.unique(np.quantile(x, np.linspace(0, 1, count + 1), method="linear"))
    require(len(edges) >= 2, "Constant input has no identifiable ALE differences")
    while True:
        index = np.searchsorted(edges[1:-1], x, side="left")
        frequency = np.bincount(index, minlength=len(edges) - 1)
        if frequency.min() > 0:
            break
        edges = np.delete(edges, np.flatnonzero(frequency == 0) + 1)
    require(
        ((edges[index] <= x) & (x <= edges[index + 1])).all(), "Bin coverage failed"
    )
    return index, frequency, edges


def profile(data, fold_ids, models, shap, j, count):

    index, freq, edges = groups(data[:, j], count)

    def average(values):
        return np.stack([values[index == b].mean(axis=0) for b in range(len(freq))])

    require(
        len(fold_ids) == len(data)
        and np.isin(fold_ids, np.arange(1, len(models) + 1)).all(),
        "Unknown fold in ALE inputs",
    )
    diff = np.empty((len(data), N_CLASS))
    for k, predict in enumerate(models, start=1):
        mask = fold_ids == k
        if not mask.any():
            continue
        low = data[mask].copy()
        high = low.copy()
        low[:, j], high[:, j] = edges[index[mask]], edges[index[mask] + 1]
        diff[mask] = predict(high) - predict(low)
    delta = average(diff)
    curve = np.cumsum(np.vstack([np.zeros((1, N_CLASS)), delta]), axis=0)


    curve -= np.average(curve[1:], axis=0, weights=freq)
    mid = (curve[1:] + curve[:-1]) / 2
    signed_shap = average(shap).mean(axis=1)
    signed_ale = mid.mean(axis=1)


    centered = mid - np.average(mid, axis=0, weights=freq)
    require(np.max(np.abs(centered[index].mean(axis=0))) < 1e-8, "ALE centering failed")
    return index, freq, edges, signed_shap, signed_ale, centered


def rho(a, b):
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return np.nan
    return float(spearmanr(a, b).statistic)


def summarize(psi, ale, years, bins, correlations, importance):

    for cut in END_YEARS:
        early = years <= cut
        means = [v[keep].mean(axis=0) for v in (psi, ale) for keep in (early, ~early)]
        require(all(v.sum() > 0 for v in means), "Zero or invalid total importance")
        shares = [100 * v / v.sum() for v in means]
        ranks = [
            pd.Series(v).rank(ascending=False, method="min").astype(int) for v in shares
        ]
        s1, s2, a1, a2 = shares
        ds, da = s2 - s1, a2 - a1
        correlations.append(
            [
                bins,
                cut,
                early.sum(),
                (~early).sum(),
                rho(s1, a1),
                rho(s2, a2),
                rho(ds, da),
                (ds * da > 0).sum(),
                rho(s1, s2),
                rho(a1, a2),
            ]
        )
        for j, name in enumerate(FEATURES):
            importance.append(
                [
                    bins,
                    cut,
                    name,
                    means[0][j],
                    means[1][j],
                    s1[j],
                    s2[j],
                    ds[j],
                    ranks[0][j],
                    ranks[1][j],
                    means[2][j],
                    means[3][j],
                    a1[j],
                    a2[j],
                    da[j],
                    ranks[2][j],
                    ranks[3][j],
                ]
            )


def pooled(panel, out, mode):
    folds = panel.folds(mode)
    rows = np.concatenate([te for _, te in folds])
    years, data = panel.years[rows], panel.X[rows]
    fold_ids, pieces, models, diagnostics = [], [], [], []
    for k, (tr, te) in enumerate(folds, start=1):
        contributions, predict, error = explain(panel, tr, te)
        fold_ids.extend([k] * len(te))
        pieces.append(contributions)
        models.append(predict)
        diagnostics.append([k, len(tr), len(te), error])
        print(f"{mode} fit {k}/{len(folds)}", flush=True)
    fold_ids = np.asarray(fold_ids)
    shap = np.concatenate(pieces, axis=0)
    psi = np.abs(shap).mean(axis=1)
    out.mkdir(exist_ok=True, parents=True)

    def write(name, values, names):
        pd.DataFrame(values, columns=names.split()).to_csv(
            out / (name + ".csv"), index=False, encoding="utf-8-sig"
        )

    write("fit_log", diagnostics, "fold n_train n_heldout max_error")
    correlations, importance, curves, profiles, grid = [], [], [], [], []
    subsets = {
        "pooled": np.ones(len(rows), dtype=bool),
        "2008-2015": years <= 2015,
        "2016-2022": years > 2015,
    }
    for bins in BINS:
        ale = np.empty_like(psi)
        records = {"excel_row": rows + 2, "fold": fold_ids, "year": years}
        for j, name in enumerate(FEATURES):
            for period, keep in subsets.items():
                index, freq, edges, sm, am, centered = profile(
                    data[keep], fold_ids[keep], models, shap[keep, :, j], j, bins
                )
                if period == "pooled":
                    ale[:, j] = np.abs(centered[index]).mean(axis=1)
                    counts = np.bincount(index[years <= 2015], minlength=len(freq))
                    for b, n in enumerate(freq):
                        grid.append(
                            [
                                bins,
                                name,
                                b + 1,
                                edges[b],
                                edges[b + 1],
                                n,
                                counts[b],
                                *centered[b],
                            ]
                        )
                curves.append([bins, period, name, len(freq), freq.min(), rho(sm, am)])
                for b, n in enumerate(freq):
                    profiles.append(
                        [
                            bins,
                            period,
                            name,
                            b + 1,
                            n,
                            edges[b],
                            edges[b + 1],
                            sm[b],
                            am[b],
                        ]
                    )
            records["SHAP_" + name] = psi[:, j]
            records["ALE_" + name] = ale[:, j]
        pd.DataFrame(records).to_csv(out / f"values_{bins}.csv", index=False)
        summarize(psi, ale, years, bins, correlations, importance)
        print(f"{mode} ALE bins={bins}", flush=True)

    write(
        "spearman",
        correlations,
        "bins last_early_year n_pre n_post rho_pre rho_post "
        "rho_delta same_sign rho_SHAP_time rho_ALE_time",
    )
    write(
        "importance",
        importance,
        "bins last_early_year feature S_pre S_post S_pre_pct "
        "S_post_pct S_change_pp S_pre_rank S_post_rank A_pre A_post A_pre_pct A_post_pct "
        "A_change_pp A_pre_rank A_post_rank",
    )
    write("curve_rho", curves, "bins period feature actual_bins min_count rho")
    write(
        "curve_pairs",
        profiles,
        "bins period feature bin n x_min x_max signed_mean_SHAP signed_mean_ALE",
    )
    write("grid", grid, "bins feature bin lower upper n n_pre ALE1 ALE2 ALE3 ALE4 ALE5")
