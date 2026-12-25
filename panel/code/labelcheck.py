import sys

import jenkspy
import numpy as np
import validate as v

if __name__ == "__main__":
    v.t0 = v.time()
    raw, d = v.load(sys.argv[1])
    x = d.y.to_numpy()
    obs = d["y.1"].to_numpy(int) - 1
    rec = []
    for desc, a in [("all", raw), ("labelled", d)]:
        q = a.y.quantile([0.2, 0.4, 0.6, 0.8]).to_numpy()
        for name, cuts in [
            ("unrounded_quintiles", q),
            ("rounded_quintiles", q.round(3)),
            ("fisher_jenks", jenkspy.jenks_breaks(a.y.to_numpy(), n_classes=5)[1:-1]),
        ]:
            pred = np.searchsorted(cuts, x, side="left")
            rec.append(
                dict(
                    source=desc,
                    method=name,
                    n_source=len(a),
                    n_labels=len(x),
                    mismatches=int((pred != obs).sum()),
                    **{f"cut_{i + 1}": b for i, b in enumerate(cuts)},
                )
            )
    v.csv(rec, "label_diagnostic", v.AUD)
    tasks = []
    br = []
    for (s, k), (u, w) in v.design(d).items():
        if s not in ("city", "time"):
            continue
        A, B, _ = v.prep(d, u, w)
        cuts = np.quantile(x[u], [0.2, 0.4, 0.6, 0.8]).round(3)
        yy = np.searchsorted(cuts, x, side="left")
        br.append(
            dict(
                design=s,
                fold=k,
                **{f"cut_{i + 1}": a for i, a in enumerate(cuts)},
                n_test=len(w),
                changed=int((yy[w] != obs[w]).sum()),
            )
        )
        for m in list(v.G)[:6]:
            tasks.append(((s, k, 0, m, 0), (A, B, yy[u], yy[w], w), True))
    v.csv(br, "trainquintile_cutpoints", v.AUD)
    v.report(
        d,
        v.dispatch(tasks, int(sys.argv[2]) if len(sys.argv) > 2 else 4),
        "trainquintile",
    )
