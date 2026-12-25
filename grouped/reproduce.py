from pathlib import Path
import argparse
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def run(name, *args):
    subprocess.run(
        [sys.executable, str(ROOT / "code" / (name + ".py")), *map(str, args)],
        check=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description='Run pooled Jenks analysis, historical label comparison, and independent cross-checks.')
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--check-only", action="store_true")
    args = p.parse_args()
    if not args.check_only:
        run("ale", "--workers", args.workers)
        run("omissions", ROOT.parent / "data/source.xlsx", "--workers", args.workers)
        run("benchmark")
    run("check")
    run("report")
    if not args.check_only:
        run("figures")
