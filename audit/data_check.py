import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import jenkspy

HOME = Path(__file__).resolve().parents[1]
BOOK = HOME / "data/source.xlsx"
OUT = HOME / "audit/outputs"
SHA = "530622941d6c8f742d5eb5c6ff8ba817ed5e29fd5e82ea9a253c9705127a21e8"
CANDIDATES = [
    f"{l}{n}" for l, size in zip("ABCDE", (5, 5, 5, 7, 5)) for n in range(1, size + 1)
]
FEATURES = [col for col in CANDIDATES if col != "D1"]


def verify_panel(data):
    names = ["year", "id", "city", "y", "y.1", "y.2", *CANDIDATES]
    if list(data.columns) != names:
        raise ValueError(f"Unexpected columns. Expected {names}")
    if (
        len(data) != 4110
        or data.id.nunique() != 274
        or data.duplicated(["id", "year"]).any()
    ):
        raise ValueError("Nonunique or incomplete city-year key")
    if (
        set(data.year) != set(range(2008, 2023))
        or not data.groupby("id").size().eq(15).all()
    ):
        raise ValueError("The study covers 15 consecutive years")
    if data.city.isna().any() or not data.groupby("id").city.nunique().eq(1).all():
        raise ValueError("Invalid city name/identifier mapping")
    if not data.y.equals(data["y.2"]) or not data.y.between(0, 1).all():
        raise ValueError("SEPCR columns disagree or outside [0,1]")
    if not np.isfinite(data[CANDIDATES].to_numpy(dtype=float)).all():
        raise ValueError("Invalid predictor. Inspect the workbook before fitting")
    valid = data["y.1"].notna()
    if (
        data.loc[~valid, ["id", "year"]].values.tolist() != [[321200, 2022]]
        or not data.loc[valid, "y.1"].isin(range(1, 6)).all()
    ):
        raise ValueError("Historical labels changed")
    if not np.isclose(data.loc[~valid, "y"].item(), 1.0, rtol=0, atol=1e-14):
        raise ValueError("Missing-label row no longer matches the study")
    return valid


def classify(values, cuts):

    values = np.asarray(values, dtype=float)
    cuts = np.asarray(cuts, dtype=float)
    if (
        cuts.shape != (4,)
        or not np.isfinite(cuts).all()
        or not (np.diff(cuts) > 0).all()
        or not np.isfinite(values).all()
    ):
        raise ValueError("Need finite scores and four strictly increasing cutoffs")
    return np.searchsorted(cuts, values, side="left") + 1


def main():
    if hashlib.sha256(BOOK.read_bytes()).hexdigest() != SHA:
        raise ValueError(
            "Study input changed. Restore the original XLSX, including its original file bytes."
        )
    data = pd.read_excel(BOOK, sheet_name="Sheet1")
    valid = verify_panel(data)
    thresholds = jenkspy.jenks_breaks(data.y.to_numpy(), n_classes=5)[1:-1]
    classes = classify(data.y, thresholds)
    counts = np.bincount(classes, minlength=6)[1:].tolist()
    mismatch = int((classes[valid] != data.loc[valid, "y.1"]).sum())
    if counts != [634, 1533, 1158, 628, 157] or mismatch != 2196:
        raise ValueError("Label audit failed")
    OUT.mkdir(exist_ok=True, parents=True)
    stats = (
        data[["y", *CANDIDATES]].agg(["count", "mean", "std", "min", "median", "max"]).T
    )
    stats.to_csv(OUT / "source_statistics.csv", index_label="code")
    cross = pd.crosstab(
        data["y.1"].fillna(0).astype(int),
        classes,
        rownames=["workbook_0_missing"],
        colnames=["Jenks"],
    )
    cross.to_csv(OUT / "label_crosstab.csv")
    flags = data.loc[(data.D6 > 100) | (data.D6 < 0), ["year", "id", "city", "D6"]]
    flags.to_csv(OUT / "D6_for_review.csv", index=False, encoding="utf-8-sig")
    summary = dict(
        input_sha256=SHA,
        n=len(data),
        cities=data.id.nunique(),
        year_min=int(data.year.min()),
        year_max=int(data.year.max()),
        features=FEATURES,
        workbook_n=int(valid.sum()),
        missing_excel_row=int(data.index[~valid].item() + 2),
        jenks_bounds=list(map(float, thresholds)),
        jenks_counts=counts,
        disagree=mismatch,
        d6_outside_0_100=len(flags),
    )
    (OUT / "audit.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Source and classification verified.", summary)


if __name__ == "__main__":
    main()
