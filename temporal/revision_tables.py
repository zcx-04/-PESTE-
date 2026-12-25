from pathlib import Path
import pandas as pd
import numpy as np
from scipy.stats import spearmanr

BASE = Path(__file__).resolve().parent
CUTOFFS = (2014, 2015, 2016)
FEATURES = ["B4", "A1", "B3", "C5", "C4", "C2", "E3", "E5"]


def period_tables(source, out):
    metrics = pd.read_csv(source / "city5/importance.csv", float_precision="round_trip")
    data = metrics[metrics.bins.eq(10) & metrics.last_early_year.isin(CUTOFFS)]
    ranks = pd.DataFrame(index=pd.Index(FEATURES, name="feature"))
    periods = {}
    overlap = []
    for end in CUTOFFS:
        frame = (
            data[data.last_early_year.eq(end)]
            .set_index("feature", verify_integrity=True)
            .sort_index()
        )
        assert len(frame) == 26 and frame.notna().all().all()
        periods[end] = frame
        for period in ("pre", "post"):
            shap = frame[f"S_{period}_pct"]
            ale = frame[f"A_{period}_pct"]
            np.testing.assert_allclose([shap.sum(), ale.sum()], 100, rtol=0, atol=1e-8)
            order = shap.rank(ascending=False)
            np.testing.assert_array_equal(order, frame[f"S_{period}_rank"])
            ranks[f"{end}_{period}"] = order.loc[FEATURES].astype(int)
            common = sorted(set(shap.nlargest(5).index) & set(ale.nlargest(5).index))
            overlap.append(
                [end, period, len(common), len(common) / 5, " ".join(common)]
            )
    sensitivity = []
    methods = []

    def values(frame, method):
        pre = frame[f"{method}_pre_pct"]
        post = frame[f"{method}_post_pct"]
        np.testing.assert_allclose(post - pre, frame[f"{method}_change_pp"], atol=1e-10)
        return (pre, post, post - pre)

    def compare(x, y):
        return [spearmanr(i, j).statistic for i, j in zip(x, y)]

    for cutoff, d in periods.items():
        pd.testing.assert_index_equal(d.index, periods[2015].index)
        a = values(d, "S")
        if cutoff != 2015:
            sensitivity.append([cutoff, *compare(a, values(periods[2015], "S"))])
        methods.append([cutoff, *compare(a, values(d, "A"))])
    columns = ["last_early_year", "pre", "post", "change_pp_rank_correlation"]
    tables = {
        "Table_R1_2a": pd.DataFrame(sensitivity, columns=columns),
        "Table_R1_2b": ranks.reset_index(),
        "Table_R6_2": pd.DataFrame(methods, columns=columns),
    }
    for stem, frame in tables.items():
        ref = pd.read_csv(BASE / "reference/revision" / f"{stem}.csv")
        pd.testing.assert_frame_equal(frame.round(4), ref, check_exact=True, obj=stem)
        frame.to_csv(out / f"{stem}.csv", index=False, float_format="%.4f")
    pd.DataFrame(
        overlap,
        columns=["last_early_year", "period", "common_count", "share", "features"],
    ).to_csv(out / "R6_2_top5_overlap.csv", index=False)
    print("R1.2a, R1.2b and R6.2 agree with the author tables at printed precision.")


if __name__ == "__main__":
    period_tables(BASE / "outputs", BASE / "outputs/results")
