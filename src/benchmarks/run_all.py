import argparse
import subprocess
import sys
import time
from pathlib import Path
from typing import List

BENCH_DIR = Path(__file__).resolve().parent

BENCHMARK_SCRIPTS = {
    "sequential": BENCH_DIR / "sequential.py",
    "jepa": BENCH_DIR / "jepa_training.py",
    "convergence": BENCH_DIR / "convergence.py",
}


def _run_stage(name: str, cmd: List[str]) -> float:
    print(f"\n{'=' * 72}")
    print(f"Running stage: {name}")
    print(f"Command: {' '.join(cmd)}")
    print(f"{'=' * 72}")
    t0 = time.perf_counter()
    subprocess.run(cmd, check=True)
    elapsed = time.perf_counter() - t0
    print(f"Finished {name} in {elapsed:.1f}s")
    return elapsed


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run FLB-Router GPU benchmarks in isolated subprocesses and generate plots."
    )
    parser.add_argument(
        "--only",
        nargs="+",
        choices=["sequential", "jepa", "convergence", "plots"],
        default=None,
        help="Run only the listed stages instead of the full suite.",
    )
    parser.add_argument(
        "--skip-plots",
        action="store_true",
        help="Run benchmarks without generating plots afterward.",
    )
    parser.add_argument(
        "--metric",
        choices=["mean", "median"],
        default="mean",
        help="Metric passed to plot_results.py (mean or median).",
    )
    args = parser.parse_args()

    selected = args.only if args.only is not None else ["sequential", "jepa", "convergence", "plots"]
    if args.skip_plots and "plots" in selected:
        selected = [s for s in selected if s != "plots"]

    timings = {}
    total_start = time.perf_counter()

    for stage in selected:
        if stage in BENCHMARK_SCRIPTS:
            script = BENCHMARK_SCRIPTS[stage]
            if not script.exists():
                raise FileNotFoundError(f"Expected benchmark script at {script}")
            timings[stage] = _run_stage(stage, [sys.executable, str(script)])
        elif stage == "plots":
            plot_script = BENCH_DIR / "plot_results.py"
            timings[stage] = _run_stage(
                "plots",
                [sys.executable, str(plot_script), "--metric", args.metric],
            )

    total_elapsed = time.perf_counter() - total_start
    print(f"\n{'=' * 72}")
    print(f"Completed stages ({total_elapsed:.1f}s total):")
    for stage, secs in timings.items():
        print(f"  - {stage:<12} {secs:>6.1f}s")
    print(f"{'=' * 72}")


if __name__ == "__main__":
    main()