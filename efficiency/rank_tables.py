from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from refit import F, write

ROOT = Path(__file__).resolve().parent
MODELS = {
    "SBM": "base_Jenks",
    "a": "end2021_Jenks",
    "b": "no4cities_Jenks",
    "c": "train20_Jenks",
    "d": "ddf_Jenks",
    "e": "start2011_Jenks",
}


def tables(root):
    results = root / "results"
    scores = pd.read_csv(results / "importance.csv", float_precision="round_trip")
    comparison = pd.read_csv(results / "comparison.csv").set_index(
        "model", verify_integrity=True
    )
    orders = pd.DataFrame(index=pd.Index(F, name="Feature"))
    rows = []
    for spec, model in MODELS.items():
        fit = scores.loc[scores.model == model].set_index(
            "feature", verify_integrity=True
        )
        if set(fit.index) != set(F) or not np.isfinite(fit.mean_abs).all():
            raise ValueError(f"Invalid feature set for {model}")
        ranks = fit.mean_abs.rank(ascending=False)
        np.testing.assert_array_equal(ranks, fit["rank"])
        orders[spec] = ranks.astype(int)
        rank = orders[spec]
        delta = int(((rank - orders.SBM) ** 2).sum())
        rho = spearmanr(orders.SBM, rank).statistic
        overlap = int(((rank <= 5) & (orders.SBM <= 5)).sum()) / 5
        np.testing.assert_allclose(
            rho, 1 - 6 * delta / (26 * (26**2 - 1)), atol=1e-12, rtol=0
        )
        check = comparison.loc[model]
        assert check.baseline == MODELS["SBM"]
        np.testing.assert_allclose(
            [rho, delta, overlap],
            [check.rho, check.sum_d2, check.overlap],
            atol=1e-12,
            rtol=0,
        )
        rows.append(
            dict(
                spec=spec,
                source=model,
                rho_vs_baseline=rho,
                sum_d2=delta,
                top5_overlap=overlap,
                B4=rank["B4"],
                A1=rank["A1"],
                E3=rank["E3"],
            )
        )
    return {
        "results/Table_D1_ranks.csv": orders.reset_index(),
        "results/Table_D1.csv": pd.DataFrame(rows),
    }


def audit(root=ROOT / "outputs"):
    reports = tables(root)
    for name, frame in reports.items():
        write(frame, root / name)
    print("D1 compares five specifications with the full-panel Jenks baseline.")
    print(reports["results/Table_D1.csv"].round(4).to_string(index=False))


if __name__ == "__main__":
    audit()
