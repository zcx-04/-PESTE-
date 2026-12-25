import argparse
import os
from tempfile import TemporaryDirectory

for key in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[key] = "1"

from pathlib import Path

from validation_checks import check_curves, evaluation
from validation_models import prepare, root, train


def main():
    parser = argparse.ArgumentParser(description='Refit the six classifiers under two validation designs and reproduce Fig. 7 and Table D2, Panel B.')
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Check the distributed estimates without refitting.",
    )
    parser.add_argument(
        "--workers", type=int, default=3, help="Maximum parallel model jobs."
    )
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Choose at least one worker.")
    if not __debug__:
        raise RuntimeError("Run without -O or PYTHONOPTIMIZE.")
    raw, g, targets, cuts = prepare()
    out = root / "outputs"
    if args.check_only:
        evaluation(raw, g, targets, cuts, out, write=False)
        check_curves(out)
        return
    with TemporaryDirectory(prefix="fit_", dir=root) as tmp:
        tmp = Path(tmp)
        for spec in ("random", "fix"):
            train(spec, g, targets, tmp / spec, args.workers)
        evaluation(raw, g, targets, cuts, tmp, write=True)
        from figure7 import draw

        draw(tmp)
        check_curves(tmp)
        for file in list(tmp.rglob("*")):
            if file.is_file():
                dest = out / file.relative_to(tmp)
                dest.parent.mkdir(parents=True, exist_ok=True)
                file.replace(dest)


if __name__ == "__main__":
    main()
