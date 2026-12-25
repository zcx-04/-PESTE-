from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog


def _score(matrix, index, exclude):

    ratios = (matrix / matrix[index]).T
    if exclude:
        ratios = np.delete(ratios, index, axis=1)
    n = ratios.shape[1]

    direction = -1.0 if exclude else 1.0
    objective = np.r_[np.zeros(n), np.repeat(-direction / 3, 3), 0.0, 0.0, 1.0]
    norm = np.r_[np.zeros(n + 3), direction / 2, direction / 2, 1.0]
    signs = np.array([1.0, 1.0, 1.0, -1.0, 1.0])


    production = np.c_[signs[:, None] * ratios, direction * np.eye(5), -signs]
    if exclude:
        eq = norm[None]
        rhs = [1.0]
        ub = production
        cap = np.zeros(5)
    else:
        eq = np.vstack((production, norm))
        rhs = np.r_[np.zeros(5), 1.0]
        ub, cap = None, None
    lp = linprog(
        objective,
        A_ub=ub,
        b_ub=cap,
        A_eq=eq,
        b_eq=rhs,
        method="highs-ds",
        options={
            "primal_feasibility_tolerance": 1e-9,
            "dual_feasibility_tolerance": 1e-9,
        },
    )
    if not lp.success:
        raise ArithmeticError(lp.message)
    t = lp.x[-1]
    if t <= 0 or np.min(lp.x) < -1e-7 or np.max(np.abs(eq @ lp.x - rhs)) > 1e-7:
        raise ArithmeticError("Invalid scaled solution")
    if exclude and np.max(ub @ lp.x) > 1e-7:
        raise ArithmeticError("Super-SBM inequality violation")
    sx, sg, sb = lp.x[n : n + 3] / t, lp.x[n + 3] / t, lp.x[n + 4] / t
    denominator = 1 + direction * (sg + sb) / 2
    if denominator <= 0 or not np.isclose(
        (1 - direction * sx.mean()) / denominator, lp.fun, atol=1e-7, rtol=0
    ):
        raise ArithmeticError("Fractional objective mismatch")
    if (
        lp.fun <= 0
        or (exclude and lp.fun < 1 - 1e-7)
        or (not exclude and lp.fun > 1 + 1e-7)
    ):
        raise ArithmeticError("SBM score outside expected range")
    return 1.0 if abs(lp.fun - 1.0) < 1e-8 else lp.fun


def scores(matrix):

    matrix = np.asarray(matrix, dtype=float)
    if (
        matrix.ndim != 2
        or matrix.shape[1] != 5
        or len(matrix) < 2
        or not (np.isfinite(matrix) & (matrix > 0)).all()
    ):
        raise ValueError(
            "Expected positive [K,E,L,GDP,bad_output] rows for at least two cities."
        )
    regular = np.array([_score(matrix, i, False) for i in range(len(matrix))])
    extra = regular.copy()
    for i in np.flatnonzero(regular == 1.0):
        extra[i] = _score(matrix, i, True)
    return regular, extra


def diagnostic(detail, features, out):

    from measure import coordinate

    out.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(detail, float_precision="round_trip")
    target = pd.read_excel(features, sheet_name="Sheet1", usecols=["year", "city", "y"])
    df = data[data.year >= 2008].merge(
        target, on=["year", "city"], validate="one_to_one"
    )
    if len(df) != 4110:
        raise ValueError("Incomplete panel match")
    for yr, part in df.groupby("year"):
        for name, bad in [("PRE", "PM25"), ("CRE", "CO2")]:
            matrix = part[["K", "E", "L", "GDP", bad]].to_numpy()
            a, b = scores(matrix)
            df.loc[part.index, "ordinary_" + name] = a
            df.loc[part.index, "super_" + name] = b
        print("SBM diagnostic", yr, flush=True)
    df["ordinary_SEPCR"] = coordinate(df.ordinary_PRE, df.ordinary_CRE)[2]
    df["super_outside_domain"] = (df.super_PRE > 1) | (df.super_CRE > 1)
    df["ordinary_delta"] = df.ordinary_SEPCR - df.y
    fields = [
        "year",
        "city",
        "y",
        "ordinary_PRE",
        "ordinary_CRE",
        "ordinary_SEPCR",
        "ordinary_delta",
        "super_PRE",
        "super_CRE",
        "super_outside_domain",
    ]
    df[fields].to_csv(
        out / "independent_sbm.csv",
        index=False,
        encoding="utf-8-sig",
        float_format="%.17g",
    )
    print(
        f"Outside the coupling domain: {df.super_outside_domain.sum()} out of {len(df)}. No conversion assumed."
    )
    print(
        "Ordinary SBM diagnostic vs. y", df.ordinary_delta.abs().describe().to_string()
    )


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    diagnostic(
        here / "outputs/detail.csv",
        here.parent / "data/source.xlsx",
        here / "outputs/diagnostic",
    )
