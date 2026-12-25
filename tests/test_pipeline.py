import hashlib
import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import softmax

BASE = Path(__file__).resolve().parents[1]
sys.path[:0] = [
    str(BASE / "audit"),
    str(BASE / "panel/code"),
    str(BASE / "sensitivity/code"),
]
import data_check as dc
import validate as panel
from continuous import fisher_jenks


class TestPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = pd.read_excel(dc.BOOK)
        cls.d = (
            cls.df.dropna(subset=["y.1"])
            .sort_values(["id", "year"])
            .reset_index(drop=True)
        )
        cls.d["row"] = (
            cls.df.index.to_series()
            .add(2)
            .reindex(cls.df.dropna(subset=["y.1"]).sort_values(["id", "year"]).index)
            .to_numpy()
        )

    def test_raw(self):
        self.assertEqual(hashlib.sha256(dc.BOOK.read_bytes()).hexdigest(), dc.SHA)
        self.assertEqual(dc.verify_panel(self.df).sum(), 4109)
        self.assertEqual(set(dc.FEATURES), set(panel.COLS) - {"D1"})
        self.assertFalse(set(dc.FEATURES) & {"id", "year", "city", "y", "y.1", "y.2"})

    def test_corruption(self):
        for col, val in [("A1", np.inf), ("y.2", -1), ("year", 2021), ("y.1", np.nan)]:
            x = self.df.copy()
            x.loc[0, col] = val
            with self.assertRaises(ValueError, msg=col):
                dc.verify_panel(x)

    def test_right_closed(self):
        self.assertEqual(
            dc.classify([0, 0.1, 0.2, 0.3, 0.4, 1], [0.1, 0.2, 0.3, 0.4]).tolist(),
            [1, 1, 2, 3, 4, 5],
        )
        for edges in [[0, 0, 0.2, 0.3], [0, 0.3, 0.1, 0.4], [0, 0.2, np.nan, 0.3]]:
            with self.assertRaises(ValueError):
                dc.classify([0, 0.2, 0.3], edges)

    def test_independent_breaks(self):
        cuts = fisher_jenks(self.df.y.to_numpy())
        levels = dc.classify(self.df.y, cuts)
        self.assertEqual(np.bincount(levels)[1:].tolist(), [634, 1533, 1158, 628, 157])
        valid = self.df["y.1"].notna()
        self.assertEqual((levels[valid] != self.df.loc[valid, "y.1"]).sum(), 2196)

    def test_disjoint(self):
        seen = []
        for (scheme, _), (a, b) in panel.design(self.d).items():
            self.assertFalse(set(a) & set(b))
            if scheme in ("city", "joint"):
                self.assertFalse(set(self.d.id.iloc[a]) & set(self.d.id.iloc[b]))
            if scheme in ("joint", "time"):
                self.assertLess(self.d.year.iloc[a].max(), self.d.year.iloc[b].min())
            if scheme == "city":
                seen.extend(b)
                for t, v in panel.inner(self.d, a, scheme):
                    self.assertFalse(set(self.d.id.iloc[t]) & set(self.d.id.iloc[v]))
                    self.assertFalse(set(t) & set(b))
        self.assertEqual(sorted(seen), list(range(len(self.d))))

    def test_preprocessing(self):
        a, b = panel.design(self.d)["city", 1]
        A, B, meta = panel.prep(self.d, a, b)
        self.assertEqual(meta["drop"], "D1")
        self.assertEqual(A.shape[1], 26)
        altered = self.d.copy()
        altered.loc[b, "A1"] = 1e8
        altered.loc[:, ["y", "y.1", "y.2"]] = -99.0
        C, D, other = panel.prep(altered, a, b)
        np.testing.assert_array_equal(A, C)
        self.assertEqual(meta, other)
        np.testing.assert_array_equal(B[:, 1:], D[:, 1:])
        self.assertGreater(D[:, 0].min(), 1.0)

    def test_explanations(self):
        with np.load(BASE / "holdout/reference/TreeSHAP.npz") as a:
            self.assertEqual(a["features"].tolist(), dc.FEATURES)
            self.assertEqual(a["shap"].shape, (1233, 5, 26))
            np.testing.assert_array_equal(
                self.df.iloc[a["excel_row"] - 2][dc.FEATURES], a["X"]
            )
            z = a["shap"].sum(2) + a["bias"]
            np.testing.assert_allclose(z, a["raw_score"], atol=1e-4, rtol=0)
            np.testing.assert_allclose(
                softmax(a["raw_score"], axis=1), a["probability"], atol=1e-6
            )
            centered = z - z.mean(axis=1, keepdims=True)
            np.testing.assert_allclose(
                softmax(z, axis=1), softmax(centered, axis=1), atol=1e-12
            )
            signed = np.abs(a["shap"].mean(1)).mean(0)
            magnitude = np.abs(a["shap"]).mean((0, 1))
            self.assertTrue((signed <= magnitude + 1e-12).all())
            self.assertGreater(np.max(magnitude - signed), 0.1)

    def test_archive(self):
        manifest = pd.read_csv(BASE / "original/manifest.csv")
        self.assertEqual(len(manifest), 10)
        for f in manifest.itertuples():
            raw = (BASE / "original" / f.text_copy).read_bytes()
            self.assertEqual(hashlib.sha256(raw).hexdigest(), f.sha256)
            self.assertEqual(len(raw), f.bytes)


if __name__ == "__main__":
    unittest.main(verbosity=2)
