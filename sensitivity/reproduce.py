import argparse
from pathlib import Path
import subprocess
import sys
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data/source.xlsx"
OUT = HERE / "outputs"


def audit():
    for source in sorted((HERE / "reference").glob("*.csv")):
        folder = (
            "continuous"
            if source.stem in {"importance", "class_check", "scores"}
            else "seeds"
        )
        pd.testing.assert_frame_equal(
            pd.read_csv(OUT / folder / source.name),
            pd.read_csv(source),
            check_dtype=False,
            rtol=1e-8,
            atol=1e-9,
            obj=source.name,
        )
    print("Sensitivity summaries verified.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Audit continuous regression and the historical label/seed sensitivity experiment.')
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()

    def run(name, *tail):
        subprocess.run(
            [sys.executable, str(HERE / "code" / (name + ".py")), *map(str, tail)],
            check=True,
        )

    if not args.check_only:
        run("continuous", DATA, "--out", OUT / "continuous")
        run("recheck", DATA, args.workers)
        run("summarize_checks")
    audit()
