import hashlib
import sys
import unittest
from pathlib import Path
import numpy as np
from scipy.special import softmax

BASE = Path(__file__).resolve().parents[1]
sys.path[:0] = [
    str(BASE / "audit"),
    str(BASE / "panel/code"),
    str(BASE / "sensitivity/code"),
]
import data_check as dc
import validate as panel
from verify_sepcr_labels import natural_breaks
from sepcr_labels import jenks_breaks, jenks_labels, checked_panel, read_panel


class TestPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = read_panel(dc.BOOK)
        cls.d = (
            cls.df.assign(row=cls.df.index + 2)
            .sort_values(["id", "year"])
            .reset_index(drop=True)
        )

    def test_raw(self):
        self.assertEqual(hashlib.sha256(dc.BOOK.read_bytes()).hexdigest(), dc.SHA)
        self.assertEqual(len(checked_panel(self.df)), 4110)
        self.assertEqual(set(dc.FEATURES), set(panel.COLS) - {"D1"})
        self.assertFalse(set(dc.FEATURES) & {"id", "year", "city", "y", "jenks_class"})

    def test_corruption(self):
        for col, val in [
            ("A1", np.inf),
            ("y", -1),
            ("year", 2021),
            ("jenks_class", np.nan),
            ("jenks_class", 0),
        ]:
            x = self.df.copy()
            x.loc[0, col] = val
            with self.assertRaises(ValueError, msg=col):
                checked_panel(x)

    def test_right_closed(self):
        self.assertEqual(
            dc.classify([0, 0.1, 0.2, 0.3, 0.4, 1], [0.1, 0.2, 0.3, 0.4]).tolist(),
            [1, 1, 2, 3, 4, 5],
        )
        for edges in [[0, 0, 0.2, 0.3], [0, 0.3, 0.1, 0.4], [0, 0.2, np.nan, 0.3]]:
            with self.assertRaises(ValueError):
                dc.classify([0, 0.2, 0.3], edges)

    def test_independent_breaks(self):
        cuts = natural_breaks(self.df.y.to_numpy())
        levels = dc.classify(self.df.y, cuts)
        self.assertEqual(np.bincount(levels)[1:].tolist(), [634, 1533, 1158, 628, 157])
        np.testing.assert_array_equal(jenks_breaks(self.df.y), cuts)
        np.testing.assert_array_equal(levels, self.df.jenks_class)
        np.testing.assert_array_equal(dc.classify(cuts, cuts), np.arange(1, 5))
        np.testing.assert_array_equal(
            dc.classify(np.nextafter(cuts, np.inf), cuts), np.arange(2, 6)
        )
        np.testing.assert_array_equal(jenks_labels(self.df.y[::-1]), levels[::-1])
        self.assertEqual(
            self.df.query("id==321200 and year==2022").jenks_class.item(), 5
        )

    def test_bad_scores(self):
        for invalid in (
            [1, 2, 3, 4, 4],
            [0, 1, 2, 3, np.nan],
            [],
            [0, 1, 2, 3, 4, np.inf],
        ):
            with self.assertRaises(ValueError):
                jenks_labels(invalid)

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
        altered.loc[:, ["y", "jenks_class"]] = -99.0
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


if __name__ == "__main__":
    unittest.main(verbosity=2)
