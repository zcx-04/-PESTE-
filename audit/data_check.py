import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import sys

HOME = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HOME))
from sepcr_labels import (
    CANDIDATES,
    FEATURES,
    SOURCE as BOOK,
    read_panel,
    jenks_breaks,
    classify,
)

OUT = HOME / "audit/outputs"
SHA = "530622941d6c8f742d5eb5c6ff8ba817ed5e29fd5e82ea9a253c9705127a21e8"


def main():
    if hashlib.sha256(BOOK.read_bytes()).hexdigest() != SHA:
        raise ValueError(
            "Input changed. Restore the study workbook from the Jenks release."
        )
    data = read_panel(BOOK)
    thresholds = jenks_breaks(data.y)
    classes = classify(data.y, thresholds)
    counts = np.bincount(classes, minlength=6)[1:].tolist()
    if counts != [634, 1533, 1158, 628, 157]:
        raise ValueError("Class counts do not match the study panel.")
    OUT.mkdir(exist_ok=True, parents=True)
    stats = (
        data[["y", *CANDIDATES]].agg(["count", "mean", "std", "min", "median", "max"]).T
    )
    stats.to_csv(OUT / "source_statistics.csv", index_label="code")
    rows = data[["id", "city", "year", "y", "jenks_class"]].copy()
    rows.insert(0, "excel_row", data.index + 2)
    rows.to_csv(OUT / "jenks_classes.csv", index=False, encoding="utf-8-sig")
    limits = pd.DataFrame(
        dict(
            level=range(1, 6),
            lower=np.r_[0.0, thresholds],
            lower_included=[True, False, False, False, False],
            upper_inclusive=np.r_[thresholds, 1.0],
            n=counts,
            share=np.array(counts) / len(data),
        )
    )
    limits.to_csv(OUT / "jenks_breaks.csv", index=False)
    flags = data.loc[(data.D6 > 100) | (data.D6 < 0), ["year", "id", "city", "D6"]]
    flags.to_csv(OUT / "D6_for_review.csv", index=False, encoding="utf-8-sig")
    summary = dict(
        input_sha256=SHA,
        n=len(data),
        cities=data.id.nunique(),
        year_min=int(data.year.min()),
        year_max=int(data.year.max()),
        features=FEATURES,
        method="Jenks",
        cutpoint_ties="lower_class",
        jenks_bounds=list(map(float, thresholds)),
        jenks_counts=counts,
        disagree=int((data.jenks_class != classes).sum()),
        d6_outside_0_100=len(flags),
    )
    (OUT / "audit.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Source and classification verified.", summary)


if __name__ == "__main__":
    main()
