import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
MODULES = (
    "grouped",
    "holdout",
    "temporal",
    "cart",
    "efficiency",
    "panel",
    "sensitivity",
    "validation",
    "curves",
)
TESTS = (
    "tests/test_pipeline.py",
    "temporal/test_temporal.py",
    "efficiency/test_efficiency.py",
    "cart/test_simple.py",
)


def integrity():

    lines = (ROOT / "MANIFEST.sha256").read_text(encoding="utf-8").splitlines()
    for line in lines:
        digest, filename = line.split("  ", 1)
        p = ROOT / filename
        if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Distribution file missing or changed: {filename}")
    print(
        f"Verified {len(lines)} distribution files. Derived outputs are checked separately.",
        flush=True,
    )


def environment():
    from packaging.requirements import Requirement

    info = dict(
        python=sys.version.split()[0],
        platform=platform.system(),
        machine=platform.machine(),
    )
    for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        r = Requirement(line)
        if r.marker and not r.marker.evaluate():
            continue
        try:
            version = importlib.metadata.version(r.name)
        except importlib.metadata.PackageNotFoundError:
            if r.name != "xgboost-cpu":
                raise
            version = importlib.metadata.version("xgboost")
        info[r.name] = version
        if version not in r.specifier:
            print(
                f"Version differs from the replication environment: {r.name} {version}",
                flush=True,
            )
    return info


def steps(args):
    yield "audit/data_check.py", []
    if args.tests_only or not args.only:
        for script in TESTS:
            yield script, []
    if args.tests_only:
        return
    selected = set(args.only or MODULES)
    for name in MODULES:
        if name not in selected:
            continue
        flags = []
        if name != "cart":
            if args.check_only:
                flags = (
                    ["--verify-run", "--no-plots"]
                    if name == "temporal"
                    else ["--check-only"]
                )
            elif name != "holdout":
                flags = ["--workers", str(args.workers)]
        yield name + "/reproduce.py", flags
        if name == "cart":
            if not (ROOT / "grouped/outputs/ale/oof.npz").is_file():
                raise FileNotFoundError(
                    "Run --only grouped cart to generate out-of-fold contributions."
                )
            yield "cart/subgroups.py", []
            yield "cart/reviewer7.py", []
    if selected == set(MODULES):
        yield "audit/compare.py", []
        yield "verify_sepcr_labels.py", ["--outputs"]


def main():
    if not __debug__:
        raise RuntimeError(
            "Run without -O or PYTHONOPTIMIZE. The study uses assertions."
        )
    p = argparse.ArgumentParser(description='One entry point for the SEPCR replication. Run with Python 3.12 from an extracted copy.')
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--check-only",
        action="store_true",
        help="Verify prior outputs and run tests without refitting study models.",
    )
    mode.add_argument(
        "--tests-only",
        action="store_true",
        help="Run input and implementation tests only.",
    )
    mode.add_argument(
        "--integrity-only",
        action="store_true",
        help="Verify the immutable release files with the Python standard library.",
    )
    p.add_argument(
        "--only", nargs="+", choices=MODULES, help="Limit to specific modules."
    )
    p.add_argument(
        "--workers",
        type=int,
        choices=range(1, 7),
        default=3,
        help="Max parallel model workers where supported.",
    )
    a = p.parse_args()
    if a.only and (a.tests_only or a.integrity_only):
        p.error("--only cannot be combined with tests-only or integrity-only.")
    if a.integrity_only:
        integrity()
        return
    for key in [
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OMP_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ]:
        os.environ[key] = "1"
    os.environ.update(
        PYTHONUTF8="1",
        PYTHONHASHSEED="42",
        MPLBACKEND="Agg",
        PYTHONDONTWRITEBYTECODE="1",
    )
    mode_name = "test" if a.tests_only else ("verify" if a.check_only else "fit")
    target = ROOT / "logs" / mode_name
    target.mkdir(parents=True, exist_ok=True)
    if a.only:
        target = target / ("-".join(sorted(set(a.only))))
        target.mkdir(parents=True, exist_ok=True)
    report = dict(mode=mode_name, environment=environment(), steps=[], complete=False)
    status = target / "status.json"

    def write():
        status.write_text(json.dumps(report, indent=2), encoding="utf-8")

    write()
    for src, flags in steps(a):
        print(f"[{mode_name}] {src} {' '.join(flags)}", flush=True)
        started = time.monotonic()
        path = target / (src.replace("/", "_").replace(".py", ".log"))
        with path.open("w", encoding="utf-8") as log:
            result = subprocess.run(
                [sys.executable, "-u", str(ROOT / src), *flags],
                cwd=ROOT,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        report["steps"].append(
            dict(
                script=src,
                arguments=flags,
                seconds=round(time.monotonic() - started, 2),
                returncode=result.returncode,
            )
        )
        write()
        if result.returncode:
            print(
                path.read_text(encoding="utf-8", errors="replace")[-2400:],
                file=sys.stderr,
            )
            raise SystemExit(f"Stopped at {src}. See {path.relative_to(ROOT)}.")
    report["complete"] = True
    write()
    print(
        f"Completed {mode_name} checks for selected modules. Log: {status.relative_to(ROOT)}"
    )


if __name__ == "__main__":
    main()
