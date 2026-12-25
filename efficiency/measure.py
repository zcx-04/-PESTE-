import hashlib
import json
import platform

import numpy as np
import openpyxl
import pandas as pd
import scipy
from openpyxl import load_workbook
from scipy.optimize import linprog

X = ["K", "E", "L"]
common = ["year", "city"] + X + ["GDP"]
key = ["year", "city"]
five = X + ["GDP", "CO2"]


def coordinate(pre, cre):

    x, y = np.broadcast_arrays(
        np.asarray(pre, dtype=float), np.asarray(cre, dtype=float)
    )
    low, high = np.minimum(x, y), np.maximum(x, y)
    if not (
        np.isfinite(low) & np.isfinite(high) & (low >= 0) & (high <= 1) & (high > 0)
    ).all():
        raise ValueError(
            "Coupling requires PRE and CRE in [0,1] with positive maximum."
        )
    c = np.sqrt((1.0 - np.abs(x - y)) * low / high)
    t = (x + y) / 2
    return c, t, np.sqrt(c * t)


def read(path):
    t = load_workbook(path, read_only=True, data_only=False)
    if t["Sheet1"]["A4660"].value != "=SUM(A2:A4659)":
        raise ValueError("Recheck the source layout or total row.")
    t.close()
    a, b = pd.read_excel(path, sheet_name=["Sheet1", "Sheet2"]).values()
    assert a.shape == (4659, 7) and b.shape == (4658, 7)
    headers = [
        "年份",
        "城市",
        "固定资本存量（万元）",
        "能源消耗总量（万吨标准煤）",
        "从业人员数（万人）",
        "实际GDP（万元）",
    ]
    if list(a.columns) != headers + ["CO2排放量（万吨）"] or list(
        b.columns
    ) != headers + ["PM2.5"]:
        raise ValueError("Unexpected source workbook fields.")
    a.columns = common + ["CO2"]
    b.columns = common + ["PM25"]
    total = a.iloc[-1]
    assert pd.isna(total.city)
    a = a.iloc[:-1].copy()
    assert np.allclose(
        a[["year"] + five].sum(), total[["year"] + five].to_numpy(float), rtol=1e-8
    )
    for d in (a, b):
        assert not d.duplicated(key).any() and not d.isna().any().any()
        assert set(d.year) == set(range(2006, 2023)) and d.city.nunique() == 274
        assert d.groupby("year").size().eq(274).all()
        z = d.iloc[:, 2:].to_numpy(float)
        assert np.isfinite(z).all() and (z > 0).all()
    d = a.merge(b, on=common, how="inner", validate="one_to_one")
    assert len(d) == len(a) == len(b)
    d["src1"] = (
        d.merge(a.reset_index()[key + ["index"]], on=key, sort=False)["index"] + 2
    )
    d["src2"] = (
        d.merge(b.reset_index()[key + ["index"]], on=key, sort=False)["index"] + 2
    )
    return d.sort_values(key, kind="stable").reset_index(drop=True)


def solve(dat, bad):


    m = dat[X + ["GDP", bad]].to_numpy(float)
    n = len(m)
    c = np.r_[np.zeros(n), -1.0]
    rhs = np.array([1.0, 1.0, 1.0, -1.0])
    distances = []
    errors = []
    refs = []
    for row, own in enumerate(m):
        r = (m / own).T
        A = np.column_stack(
            (r[:4] * np.array([1.0, 1.0, 1.0, -1.0])[:, None], [0.0, 0.0, 0.0, 1.0])
        )
        B = np.r_[r[4], 1.0][None, :]
        sol = linprog(
            c,
            A_ub=A,
            b_ub=rhs,
            A_eq=B,
            b_eq=[1.0],
            bounds=(0, None),
            method="highs-ds",
            options={
                "primal_feasibility_tolerance": 1e-9,
                "dual_feasibility_tolerance": 1e-9,
            },
        )
        if not sol.success:
            raise RuntimeError((dat.iloc[row].city, bad, sol.message))
        z = sol.x
        beta = z[-1]
        err = max(
            0.0, float((A @ z - rhs).max()), float(abs((B @ z)[0] - 1)), float(-z.min())
        )
        if err > 1e-7 or beta < -1e-9 or beta > 1 + 1e-9:
            raise ValueError((row, beta, err))
        if abs(beta) < 1e-10:
            beta = 0.0
        distances.append(beta)
        errors.append(err)
        for j in np.flatnonzero(z[:-1] > 1.0e-10):
            refs.append(
                (
                    int(dat.year.iloc[row]),
                    dat.city.iloc[row],
                    bad,
                    dat.city.iloc[j],
                    float(z[j]),
                )
            )
    return distances, errors, refs


def save(d, dest):
    d.to_csv(dest, index=False, encoding="utf-8-sig", float_format="%.16g")


def run(src, out):
    out.mkdir(parents=True, exist_ok=True)
    d = read(src)
    report = d[["year", "city", "src1", "src2"]].copy()
    report["n_same_year"] = d.groupby(["year"] + five)["city"].transform("size") - 1
    report["n_all"] = d.groupby(five)["city"].transform("size") - 1
    report["prior_other_cities"] = 0
    report["prior_example"] = ""
    report["in_year_example"] = ""
    for ids in d.groupby(five).indices.values():
        if len(ids) <= 1:
            continue
        group = d.iloc[ids]
        for i in ids:
            year, city = d.at[i, "year"], d.at[i, "city"]
            earlier = group[(group.year < year) & (group.city != city)]
            same = group[(group.year == year) & (group.city != city)]
            report.at[i, "prior_other_cities"] = len(earlier)
            if len(earlier):
                report.at[i, "prior_example"] = (
                    str(earlier.year.iloc[-1]) + " " + earlier.city.iloc[-1]
                )
            if len(same):
                report.at[i, "in_year_example"] = same.city.iloc[0]
    report["flag"] = report.n_all.gt(0).astype(int)
    save(report, out / "source_audit.csv")
    d["flag"] = report.flag
    refs = []
    lp = []
    for yr, part in d.groupby("year", sort=True):
        for bad, dist in [("PM25", "beta_p"), ("CO2", "beta_c")]:
            beta, res, peer = solve(part, bad)
            d.loc[part.index, dist] = beta
            refs.extend(peer)
            lp.append((yr, bad, len(part), max(res), sum(v == 0 for v in beta)))
        print(yr, flush=True)
    d["PRE"] = 1.0 - d.beta_p
    d["CRE"] = 1.0 - d.beta_c
    d["C"], d["T"], d["SEPCR"] = coordinate(d.PRE, d.CRE)
    vals = ["PRE", "CRE", "C", "T", "SEPCR"]
    assert d[vals].ge(0).all().all() and d[vals].le(1).all().all()
    d = d[common + ["CO2", "PM25", "beta_p", "beta_c"] + vals + ["flag"]]
    save(d, out / "detail.csv")
    save(d[d.year >= 2008], out / "paper_2008_2022.csv")
    save(
        pd.DataFrame(
            lp,
            columns=[
                "year",
                "bad",
                "models",
                "max_normalized_violation",
                "n_on_frontier",
            ],
        ),
        out / "LP_diagnostics.csv",
    )
    save(
        pd.DataFrame(refs, columns=["year", "city", "bad", "reference_city", "lambda"]),
        out / "LP_peers.csv",
    )
    rows = []
    for s, e in [(2006, 2022), (2008, 2022), (2008, 2021)] + [
        (yr, yr) for yr in sorted(d.year.unique())
    ]:
        h = d[d.year.between(s, e)]
        rows.append(
            {
                "period": str(s) if s == e else f"{s}-{e}",
                "n": len(h),
                **h[vals].mean().to_dict(),
                "SEPCR_min": h.SEPCR.min(),
                "SEPCR_max": h.SEPCR.max(),
                "n_SEPCR_1": int(h.SEPCR.eq(1).sum()),
                "n_unique_input_GDP_CO2": len(h.drop_duplicates(five)),
            }
        )
    save(pd.DataFrame(rows), out / "year_summary.csv")
    print(pd.DataFrame(rows).round(6).to_string(index=False))
    v = {
        "input_sha256": hashlib.sha256(src.read_bytes()).hexdigest(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "openpyxl": openpyxl.__version__,
    }
    (out / "versions.json").write_text(json.dumps(v, indent=2))
