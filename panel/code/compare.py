import sys
from time import time

import numpy as np
import pandas as pd
import validate as v
from validate import OUT, csv, dispatch, load, pack, report, scores


def paired(g, mc1, mc2, B=2000):
    a, b = (g[g.model == m].sort_values("row") for m in (mc1, mc2))
    assert np.array_equal(
        a[["row", "id", "true", "fold"]].values, b[["row", "id", "true", "fold"]].values
    )
    cities, ii = np.unique(a.id.to_numpy(), return_inverse=True)
    counts = np.random.default_rng(42).multinomial(
        len(cities), np.ones(len(cities)) / len(cities), size=B
    )

    present = np.zeros((len(cities), 5), dtype=np.int32)
    present[ii, a.true.to_numpy() - 1] = 1
    valid = (counts @ present > 0).all(axis=1)
    if not valid.any():
        raise ValueError("No resample retained every Jenks level.")
    counts = np.vstack([np.ones((1, len(cities)), int), counts[valid]])

    def auc(m):
        probs = m[[f"score_{j}" for j in range(1, 6)]].to_numpy()
        Y = m.true.to_numpy()
        vals = []
        for k in range(5):
            order = np.argsort(probs[:, k])
            start = np.r_[0, np.flatnonzero(np.diff(probs[order, k])) + 1]
            pos = Y[order] == k + 1
            ans = []
            for block in range(0, len(counts), 120):
                w = counts[block : block + 120, ii[order]].astype(float)
                wp = np.add.reduceat(w * pos, start, axis=1)
                wn = np.add.reduceat(w * (~pos), start, axis=1)

                ans.append(
                    (wp * (wn.cumsum(axis=1) - 0.5 * wn)).sum(axis=1)
                    / (wp.sum(axis=1) * wn.sum(axis=1))
                )
            vals.append(np.concatenate(ans))
        val = np.mean(vals, axis=0)
        assert (
            abs(val[0] - scores(Y - 1, m.pred.to_numpy() - 1, probs)["macro_auc"])
            < 1e-10
        )
        return val

    x, y = auc(a), auc(b)
    ans = {"n_cities": len(cities), "n_resamples": B, "n_valid": int(valid.sum())}
    for n, p in [("xgb", x), ("rf", y), ("diff", x - y)]:
        ans[n] = p[0]

        ans[n + "_lo"], ans[n + "_hi"] = np.quantile(p[1:], [0.025, 0.975])
    return ans


if __name__ == "__main__":
    v.t0 = time()
    data, d = load(sys.argv[1])
    pp, au, sp = pack(d)
    out = dispatch(
        [((s, k, 0, "RF", 1), pp[s, k, 0], True) for (s, k) in sp],
        int(sys.argv[2]) if len(sys.argv) > 2 else 2,
    )
    report(d, out, "rf_script")
    rows = []
    for t in ["fixed", "nested"]:
        if not (OUT / (t + "_predictions.csv")).exists():
            raise FileNotFoundError(t)
        p = pd.read_csv(OUT / (t + "_predictions.csv"), float_precision="round_trip")
        for s in ["city", "time", "joint"]:
            g = p[p.design == s]
            if g.empty:
                continue
            rows.append(dict(setting=t, design=s, **paired(g, "XGB", "RF")))
    csv(rows, "paired_city_bootstrap")
    print(pd.DataFrame(rows))
