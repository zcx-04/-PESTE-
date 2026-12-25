import unittest

import numpy as np
from temporal_ale import groups, profile
from temporal_checks import rho


class TestTemporal(unittest.TestCase):
    def test_right_closed_bins(self):
        index, freq, edges = groups(np.arange(5.0), 2)
        np.testing.assert_array_equal(edges, [0, 2, 4])
        np.testing.assert_array_equal(index, [0, 0, 0, 1, 1])
        np.testing.assert_array_equal(freq, [3, 2])

    def test_sparse_quantiles(self):
        x = np.array([0, 0, 0, 2, 3, 3, 4], dtype=float)
        index, freq, edges = groups(x, 20)
        self.assertTrue((freq > 0).all())
        self.assertEqual(freq.sum(), len(x))
        self.assertTrue((np.diff(edges) > 0).all())
        np.testing.assert_array_equal(index, np.digitize(x, edges[1:-1], right=True))
        with self.assertRaises(ValueError):
            groups(np.ones(5), 10)

    def test_class_cancellation_and_fold_routing(self):
        slopes = np.array([1.0, -1.0, 0.0, 0.0, 0.0])
        x = np.arange(4.0).reshape(-1, 1)
        models = [lambda matrix: matrix * slopes, lambda matrix: 3 * matrix * slopes]
        index, _, _, signed_shap, signed_ale, centered = profile(
            x, np.array([1, 1, 2, 2]), models, x * slopes, 0, 2
        )
        np.testing.assert_allclose(signed_shap, 0)
        np.testing.assert_allclose(signed_ale, 0)

        np.testing.assert_allclose(centered, np.array([-1.5, 1.5])[:, None] * slopes)
        np.testing.assert_allclose(np.abs(centered[index]).mean(axis=1), 0.6)

    def test_rank_ties(self):
        self.assertAlmostEqual(rho([1, 1, 2], [2, 2, 1]), -1.0)
        self.assertTrue(np.isnan(rho([1, 1, 1], [1, 2, 3])))


if __name__ == "__main__":
    unittest.main()
