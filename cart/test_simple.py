from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

if __package__:
    from . import cart_simple as cart
else:
    import cart_simple as cart


def test_simple():
    data = pd.DataFrame(
        np.random.default_rng(42).normal(size=(274, 4)), columns=cart.FEATURES
    )
    data["id"] = np.arange(274) + 100000
    with TemporaryDirectory() as tmp:
        loc = Path(tmp)
        f = loc / "example.csv"
        for source in ("kmeans", "provided"):
            if source == "provided":
                data["Cluster"] = np.arange(274) % 5
            data.sample(frac=1, random_state=3).to_csv(f, index=False)
            x, y = cart.load(f)
            for split, n in [("full", 274), ("holdout", 191)]:
                cart.fit(x, y, loc, split == "holdout")
                folder = loc / source / split
                rows = pd.read_csv(folder / "cities.csv")
                leaves = pd.read_csv(folder / "leaves.csv")
                summary = pd.read_csv(folder / "summary.csv").iloc[0]
                assert rows.id.is_unique and len(rows) == 274
                assert leaves.fit_n.sum() == n and leaves.test_n.sum() == 274 - n
                assert leaves.fit_n.min() >= 2 and leaves.shape[0] == summary.leaves
                assert (folder / "tree.pdf").read_bytes()[:4] == b"%PDF"
                if split == "holdout":
                    test = rows["sample"].eq("test")
                    np.testing.assert_allclose(
                        summary.test_label_agreement,
                        (rows.Cluster[test] == rows.predicted_cluster[test]).mean(),
                    )
                    if source == "kmeans":
                        perturbed = x.copy()
                        perturbed.loc[rows.id[test]] += 1000
                        cart.fit(perturbed, None, loc, True)
                        again = pd.read_csv(folder / "cities.csv")
                        pd.testing.assert_frame_equal(rows[~test], again[~test])
        annual = pd.concat(
            [data.assign(year=t, ISA=t - 2007) for t in range(2008, 2023)]
        )
        annual.to_csv(f, index=False)
        np.testing.assert_allclose(
            cart.load(f)[0].ISA, sum(k * k for k in range(1, 16)) / 120
        )
        for bad in [
            data.assign(Cluster=np.arange(274) % 7),
            data.iloc[1:],
            annual.iloc[1:],
            data.assign(Cluster=data.Cluster.where(data.id != 100000)),
        ]:
            bad.to_csv(f, index=False)
            try:
                cart.load(f)
            except ValueError:
                continue
            raise AssertionError("Invalid input accepted.")


if __name__ == "__main__":
    test_simple()
    print("CART software tests passed.")
