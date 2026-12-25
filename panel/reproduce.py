import argparse
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data/source.xlsx"


def main():
    if not __debug__:
        raise RuntimeError("Use Python without optimization so that all checks run.")
    parser = argparse.ArgumentParser(description='Estimate and audit the panel comparisons under one full-panel Jenks definition.')
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")

    def run(name, *tail):
        subprocess.run(
            [
                sys.executable,
                "-u",
                str(HERE / "code" / (name + ".py")),
                *map(str, tail),
            ],
            check=True,
        )

    if not args.check_only:
        run("validate", DATA, "--workers", args.workers)
        run("compare", DATA, args.workers)
        run("correlations", DATA)
        run("fig7")
    run("check")


if __name__ == "__main__":
    main()
