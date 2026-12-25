import argparse
from pathlib import Path
import subprocess
import sys
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data/source.xlsx"


def audit():
    for source in sorted((HERE / "reference").glob("*.csv")):
        folder = (
            "results"
            if source.stem.endswith("summary")
            or source.stem in {"winners", "paired_city_bootstrap"}
            else "audit"
        )
        derived = HERE / "outputs" / folder / source.name
        pd.testing.assert_frame_equal(
            pd.read_csv(derived),
            pd.read_csv(source),
            check_dtype=False,
            rtol=1e-8,
            atol=1e-9,
            obj=source.name,
        )
    print("Panel reference tables verified.")


def main():
    parser = argparse.ArgumentParser(description='Re-estimate and cross-check the 4,109-label reviewer experiment.')
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()

    def run(name, *tail):
        subprocess.run(
            [sys.executable, str(HERE / "code" / (name + ".py")), *map(str, tail)],
            check=True,
        )

    if not args.check_only:
        run("validate", DATA, "--workers", args.workers)
        run("compare", DATA, args.workers)
        run("labelcheck", DATA, args.workers)
        run("correlations", DATA)
        run("fig7")
    run("check")
    audit()


if __name__ == "__main__":
    main()
