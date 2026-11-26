#!/usr/bin/env python3
"""Run the reproduction scripts and save their wall-clock times."""

import argparse
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from time import perf_counter


PROJECT_DIR = Path(__file__).resolve().parent


def run_stage(report, label, script, *args):
    print(f"\n{label}", flush=True)
    started = perf_counter()
    status = "interrupted"
    try:
        result = subprocess.run([sys.executable, script, *args], cwd=PROJECT_DIR)
        status = "completed" if result.returncode == 0 else f"failed (exit {result.returncode})"
        return result.returncode
    finally:
        line = f"{label}: {perf_counter() - started:.2f} s ({status})"
        print(line, flush=True)
        print(line, file=report, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--full", action="store_true",
        help="Recompute embeddings and overlap metrics before analysis and plotting.",
    )
    args = parser.parse_args()

    now = datetime.now().astimezone()
    output_dir = PROJECT_DIR / "outputs"
    output_dir.mkdir(exist_ok=True)
    report_path = output_dir / f"runtime_report_{now:%Y%m%d_%H%M%S_%f}.txt"
    print(f"Runtime report: {report_path}", flush=True)

    stages = [
        ("Aggregate results and fit regressions", "reproduce.py"),
        ("Render tables and figures", "plot.py"),
    ]
    if args.full:
        stages.insert(0, (
            "Post-process saved answers (total)", "compute_metrics.py",
            "--timing-report", str(report_path),
        ))

    # The metrics subprocess also appends to this report.
    with report_path.open("a", encoding="utf-8") as report:
        print(f"Started: {now.isoformat(timespec='seconds')}", file=report)
        print("Wall-clock times include Python startup and file I/O.", file=report)
        if not args.full:
            print("Reused data_post/response_metrics.csv.", file=report)
        report.flush()
        started = perf_counter()
        try:
            for stage in stages:
                status = run_stage(report, *stage)
                if status:
                    return status
        except KeyboardInterrupt:
            return 130
        finally:
            print(f"Total elapsed: {perf_counter() - started:.2f} s", file=report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
