import argparse
import os

for key in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[key] = "1"

from revision_tables import period_tables
from temporal_ale import pooled
from temporal_checks import REF, verify
from temporal_models import ROOT, load_panel, refit_periods


def main():
    parser = argparse.ArgumentParser(description='Reproduce the two-period reviewer checks, or audit the supplied archives.')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--check-only", action="store_true", help="Audit reference data without fitting"
    )
    mode.add_argument(
        "--verify-run", action="store_true", help="Audit an existing local run"
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=3,
        choices=range(1, 7),
        help="Parallel independent period fits, one thread per model",
    )
    charts = parser.add_mutually_exclusive_group()
    charts.add_argument(
        "--no-plots", action="store_true", help="Skip PNG and PDF rendering"
    )
    charts.add_argument("--tif", action="store_true", help="Also write 600 dpi TIFFs")
    args = parser.parse_args()
    panel = load_panel()
    outputs = ROOT / "outputs"
    source = REF if args.check_only else outputs
    results = outputs / ("archive_check" if args.check_only else "results")
    if not args.check_only and not args.verify_run:
        for scheme in ("city5", "saved"):
            pooled(panel, outputs / scheme, scheme)
        refit_periods(panel, outputs / "independent", args.workers)
    verify(panel, source, results)
    period_tables(source, results)
    if not args.no_plots:
        from temporal_figures import render

        render(source, results, args.tif)


if __name__ == "__main__":
    main()
