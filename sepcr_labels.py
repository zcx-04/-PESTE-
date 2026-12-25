from pathlib import Path
import jenkspy
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "data/source.xlsx"
CANDIDATES = [
    f"{g}{j}" for g, n in zip("ABCDE", [5, 5, 5, 7, 5]) for j in range(1, n + 1)
]
FEATURES = [c for c in CANDIDATES if c != "D1"]


def _scores(values):
    a = np.asarray(values, dtype=np.float64)
    if a.ndim != 1 or not a.size or not np.isfinite(a).all():
        raise ValueError("Expected a nonempty, finite vector of SEPCR scores.")
    return a


def jenks_breaks(y):

    y = _scores(y)
    if len(np.unique(y)) < 5:
        raise ValueError(
            "Jenks five-class estimation needs at least five distinct scores."
        )
    return np.asarray(jenkspy.jenks_breaks(y, n_classes=5)[1:-1], dtype=float)


def classify(values, cuts):

    a = _scores(values)
    cuts = np.asarray(cuts, dtype=float)
    if (
        cuts.shape != (4,)
        or not np.isfinite(cuts).all()
        or not (np.diff(cuts) > 0).all()
    ):
        raise ValueError("Four increasing finite boundaries are required.")
    return np.searchsorted(cuts, a, side="left") + 1


def jenks_labels(y):
    return classify(y, jenks_breaks(y))


def checked_panel(df):

    columns = ["year", "id", "city", "y", *CANDIDATES]
    if (
        not df.columns.is_unique
        or set(df.columns) - {"jenks_class"} != set(columns)
        or len(df) != 4110
    ):
        raise ValueError(
            "Unexpected schema or number of records in the study workbook."
        )
    if (
        df.duplicated(["id", "year"]).any()
        or df.id.nunique() != 274
        or set(df.year) != set(range(2008, 2023))
    ):
        raise ValueError("Expected 274 cities and 15 annual records per city.")
    if (
        df[columns].isna().any().any()
        or not np.isfinite(df[CANDIDATES].to_numpy(dtype=float)).all()
    ):
        raise ValueError("Missing or non-finite study input.")
    if (
        not df.y.between(0, 1).all()
        or not df.groupby("id").city.nunique().eq(1).all()
        or df.city.nunique() != 274
    ):
        raise ValueError("Invalid SEPCR score or inconsistent city key.")
    labels = jenks_labels(df.y)
    if "jenks_class" in df and not np.array_equal(labels, df.jenks_class):
        raise ValueError(
            "Stored Jenks levels differ from levels computed from continuous y."
        )
    return df[columns].assign(jenks_class=labels)


def read_panel(path=SOURCE):

    fields = ["year", "id", "city", "y", *CANDIDATES]
    raw = pd.read_excel(path, sheet_name="Sheet1", usecols=fields)
    return checked_panel(raw)
