import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory

for key in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[key] = "1"

from audit_history import audit
from checks import (
    dual,
    export_stata,
    verify_artifacts,
    verify_auxiliary,
    verify_ddf,
    verify_inputs,
    verify_tables,
)
from measure import run
from refit import refit
from sbm_diagnostic import diagnostic

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "inputs/production.xlsx"
FEATURES = ROOT.parent / "data/source.xlsx"
OUT = ROOT / "outputs"


def main():
    if not __debug__:
        raise RuntimeError("This analysis requires Python assertions. Do not pass -O.")
    parser = argparse.ArgumentParser(description='Re-estimate the DDF, matched five-class models, and robustness comparisons.')
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Verify the supplied calculations without model training.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=3,
        help="Number of independent XGBoost processes.",
    )
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Choose at least one worker.")
    verify_inputs(RAW, FEATURES)
    if args.check_only:
        verify_ddf(OUT, RAW)
        if (OUT / "artifacts").is_dir():
            verify_artifacts(OUT)
        else:
            print("Fold files not bundled. Tables and stored probabilities only.")
        verify_tables(OUT, FEATURES)
        verify_auxiliary(OUT)
        return

    with TemporaryDirectory(prefix="fit_", dir=ROOT) as folder:
        work = Path(folder)
        run(RAW, work)
        export_stata(work, FEATURES)
        dual(work)
        verify_ddf(work, RAW)
        refit(FEATURES, work / "detail.csv", work, args.workers)
        verify_artifacts(work, generate=True)
        verify_tables(work, FEATURES)
        audit(work)
        diagnostic(work / "detail.csv", FEATURES, work / "diagnostic")
        verify_auxiliary(work)
        from figures import plot

        plot(work)
        for file in list(work.rglob("*")):
            if file.is_file():
                dest = OUT / file.relative_to(work)
                dest.parent.mkdir(parents=True, exist_ok=True)
                file.replace(dest)
    print("Verified DDF and matched-model results written to", OUT)


if __name__ == "__main__":
    main()
