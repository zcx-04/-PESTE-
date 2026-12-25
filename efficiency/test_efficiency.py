import unittest

import numpy as np
import pandas as pd
from measure import coordinate, solve
from sbm_diagnostic import scores


class TestEfficiency(unittest.TestCase):
    def setUp(self):
        self.pair = np.array([[1.0, 1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 2.0, 1.0]])

    def test_ddf(self):

        frame = pd.DataFrame(self.pair, columns=["K", "E", "L", "GDP", "PM25"])
        frame["year"] = 2008
        frame["city"] = ["A", "B"]
        beta, errors, _ = solve(frame, "PM25")
        np.testing.assert_allclose(beta, [1.0 / 3.0, 0.0], rtol=0, atol=1e-10)
        self.assertLess(max(errors), 1e-9)

    def test_sbm(self):

        regular, extra = scores(self.pair)
        np.testing.assert_allclose(regular, [0.4, 1.0], rtol=0, atol=1e-10)
        np.testing.assert_allclose(extra, [0.4, 4.0 / 3.0], rtol=0, atol=1e-10)
        np.testing.assert_allclose(
            scores(self.pair * [1e6, 0.1, 10.0, 7.0, 1000.0]), [regular, extra]
        )
        np.testing.assert_allclose(scores(np.ones((2, 5))), np.ones((2, 2)))

    def test_coordinate(self):
        np.testing.assert_allclose(coordinate(0.25, 0.25), [1.0, 0.25, 0.5])
        np.testing.assert_allclose(coordinate(1.0, 0.0), [0.0, 0.5, 0.0])
        np.testing.assert_allclose(
            coordinate(0.8, 0.2), [np.sqrt(0.1), 0.5, np.sqrt(0.5 * np.sqrt(0.1))]
        )
        np.testing.assert_allclose(coordinate(0.8, 0.2), coordinate(0.2, 0.8))

    def test_invalid_domain(self):
        for x, y in [
            (0.0, 0.0),
            (1.01, 1.0),
            (-0.1, 0.2),
            (np.nan, 0.5),
            (np.inf, 0.2),
        ]:
            with self.assertRaises(ValueError):
                coordinate(x, y)
        with self.assertRaises(ValueError):
            scores(np.zeros((2, 5)))


if __name__ == "__main__":
    unittest.main()
