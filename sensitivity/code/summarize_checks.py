from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

base = Path(__file__).resolve().parents[1] / "outputs" / "seeds"


def read(s):
    return pd.read_csv(base / (s + ".csv"))


def rho(x, y):
    return spearmanr(x, y).statistic


def compare_methods(m):
    rows = []
    for (o, f, c), s in m.groupby(["omitted", "feature", "cls"]):
        s = s.sort_values("decile")
        x = s.SHAP_mean_margin.values
        y = s.ALE_avg_endpoints_margin.values
        rows.append(
            dict(
                omitted=o,
                feature=f,
                cls=c,
                n=int(s.n.sum()),
                rho_10=rho(x, y),
                rho_interior8=rho(x[1:-1], y[1:-1]),
                signed_steps_agree=int(
                    (np.sign(np.diff(x)) == np.sign(np.diff(y))).sum()
                ),
                shap_last_minus_first=x[-1] - x[0],
                ale_last_minus_first=y[-1] - y[0],
            )
        )
    return pd.DataFrame(rows)


def compare_specs(a):
    rows = []
    for (s, r, f, c), u in a.query("pct>=10 and pct<=90").groupby(
        ["split_seed", "model_seed", "feature", "cls"]
    ):
        p = u.pivot(index="pct", columns="omitted", values="ALE_pp")
        xp = u.pivot(index="pct", columns="omitted", values="x")
        for o in p.columns:
            v = p[o]
            q = p["none"]
            assert np.allclose(xp[o], xp["none"])
            assert len(v) == 9 and np.isfinite(v).all()
            rows.append(
                dict(
                    split_seed=s,
                    model_seed=r,
                    feature=f,
                    cls=c,
                    omitted=o,
                    delta_90_10=v[90] - v[10],
                    delta_50_10=v[50] - v[10],
                    delta_90_50=v[90] - v[50],
                    delta_50_30=v[50] - v[30],
                    direction_switches=int(
                        (np.sign(np.diff(v)) != np.sign(np.diff(q))).sum()
                    ),
                    rho_vs_full=rho(v, q),
                    mae_vs_full=float(np.abs(v - q).mean()),
                    maxgap_vs_full=float(np.abs(v - q).max()),
                )
            )
    return pd.DataFrame(rows)


def compare_ranks(imp):
    rows = []
    b = imp.query('omitted=="none"').set_index("feature")
    for o, u in imp.groupby("omitted", sort=False):
        u = u.set_index("feature")
        common = b.loc[u.index]
        vals = {
            j: int(u.at[j, "rank_all"]) if j in u.index else np.nan
            for j in ["B4", "A1", "E3", "B3", "B5", "C5", "E5"]
        }
        ht = set(common.nsmallest(5, "rank_all").index)
        hu = set(u.nsmallest(5, "rank_all").index)
        row = dict(
            omitted=o,
            n_shared=len(u),
            rank_rho_common=rho(common.rank_all, u.rank_all),
            top5_common_overlap=len(ht.intersection(hu)),
            top5_in_refit=",".join(u.nsmallest(5, "rank_all").index),
            **vals,
        )
        rows.append(row)
    return pd.DataFrame(rows)


def seeds(z):
    z = z.query(
        'cls==5 and feature in ["A1","B4","E3","E5"] and omitted in ["none","B3+C5"]'
    )
    rows = []
    for which, keep in [("model", z.split_seed == 42), ("split", z.model_seed == 42)]:
        for (f, o), q in z[keep].groupby(["feature", "omitted"]):
            r = dict(
                varied=which,
                feature=f,
                omitted=o,
                n=len(q),
                negative=int((q.delta_90_10 < 0).sum()),
                positive=int((q.delta_90_10 > 0).sum()),
                both_ends_above_p50=int(
                    ((q.delta_50_10 < 0) & (q.delta_90_50 > 0)).sum()
                ),
            )
            for v in ["delta_90_10", "delta_50_30", "rho_vs_full", "mae_vs_full"]:
                r.update(
                    {
                        v + "_min": q[v].min(),
                        v + "_median": q[v].median(),
                        v + "_max": q[v].max(),
                    }
                )
            rows.append(r)
    return pd.DataFrame(rows)


def summaries():
    features = compare_specs(read("profiles"))
    return {
        "feature_comparison": features,
        "method_comparison": compare_methods(read("SHAP_ALE")),
        "rank_comparison": compare_ranks(read("importance")),
        "seed_comparison": seeds(features),
    }


if __name__ == "__main__":
    reports = summaries()
    for name, frame in reports.items():
        frame.to_csv(base / (name + ".csv"), index=False, encoding="utf-8-sig")
    sp, mc, rr, ss = reports.values()
    print("Method check")
    print(mc.query('omitted=="none" and cls==5').round(4).to_string(index=False))
    print("Ranks")
    print(rr.round(4).to_string(index=False))
    print("Feature omission")
    print(
        sp.query(
            'split_seed==42 and model_seed==42 and feature in ["A1","B4","E3","E5","B3"] and cls==5'
        )
        .round(4)
        .to_string(index=False)
    )
    print("Seeds")
    print(ss.round(4).to_string(index=False))
