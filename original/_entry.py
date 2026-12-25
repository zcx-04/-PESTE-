import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
for key in (
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
):
    os.environ[key] = "1"


def run_model(name):
    sys.path.insert(0, str(ROOT / "grouped/code"))
    import benchmark
    from threadpoolctl import threadpool_limits

    if name not in benchmark.MODELS:
        raise ValueError("Unknown model.")
    with threadpool_limits(limits=1):
        benchmark.main([name], ROOT / "original" / "outputs" / name)


def run_shap(draw):
    (ROOT / "holdout/outputs/figures").mkdir(exist_ok=True, parents=True)
    steps = ["fit"]
    if draw:
        steps.append("draw10")
    if draw == "draw9":
        steps.append("draw9")
    for script in steps:
        subprocess.run(
            [sys.executable, str(ROOT / "holdout/code" / (script + ".py"))], check=True
        )
