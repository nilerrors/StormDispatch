"""Reproduce the validation comparison behind critical_weight (README, "Choosing critical_weight") in one command.

    python -m experiments.validate_critical_weight
    python -m experiments.validate_critical_weight --days-root Generated --results-dir results/validation --jobs 2

Runs the six evaluate_days runs of the README in parallel, each as its own process (python -m
experiments.evaluate_days ...), at most --jobs at a time (default: the number of CPU cores). The output of each run
goes to <results-dir>/<label>.log. When all runs have finished, it prints the two comparisons (experiments/compare_runs.py)
and writes them to <results-dir>/comparison_tuning.md and <results-dir>/comparison_confirmation.md.

The planner is deterministic, so running in parallel gives the same plans and statistics as running one after another.
Only the runtime_s column is affected (the runs share the CPU), so do not report runtimes from these runs.
Exit code: 0 when every run succeeded and validated, 1 otherwise (see the log of the failed run).
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional, Sequence

from experiments.compare_runs import main as compare_main

# label, evaluate_days arguments after days_root (the README commands, without --results-dir)
TUNING = "--skip", "6", "--limit", "12"            # Scenario103 to 114: validation days not used for tuning before
CONFIRMATION = "--skip", "18", "--limit", "6"      # Scenario115 to 120: the last validation days, for a check
RUNS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("val_base", (*TUNING, "--config", "configs/no_reposition.json")),
    ("val_cw3", (*TUNING, "--set", "critical_weight=3")),
    ("val_cw10", TUNING),
    ("val_cw20", (*TUNING, "--set", "critical_weight=20")),
    ("confirm_base", (*CONFIRMATION, "--config", "configs/no_reposition.json")),
    ("confirm_cw10", CONFIRMATION),
)
COMPARISONS = (
    ("comparison_tuning.md", ("val_base", "val_cw3", "val_cw10", "val_cw20")),
    ("comparison_confirmation.md", ("confirm_base", "confirm_cw10")),
)


def command(label: str, arguments: Sequence[str], days_root: str, results_dir: str) -> list[str]:
    return [sys.executable, "-m", "experiments.evaluate_days", days_root, "--split", "validation",
            "--label", label, "--results-dir", results_dir, *arguments]


def run_commands(commands: dict[str, list[str]], jobs: int, log_dir: Path) -> dict[str, int]:
    """Start every command as its own process, at most `jobs` at a time. Returns the exit code per label.

    The threads only wait for their process; the work itself runs in the separate processes."""
    log_dir.mkdir(parents=True, exist_ok=True)

    def run(label: str) -> int:
        began = time.perf_counter()
        with (log_dir / f"{label}.log").open("w", encoding="utf-8") as log:
            code = subprocess.run(commands[label], stdout=log, stderr=subprocess.STDOUT).returncode
        print(f"{label}: {'done' if code == 0 else f'FAILED (exit code {code})'} in {time.perf_counter() - began:.0f} s",
              flush=True)
        return code

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        codes = dict(zip(commands, pool.map(run, commands)))
    return codes


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run the critical_weight validation comparison in parallel")
    parser.add_argument("--days-root", default="Generated", help="incident_generator.py output with the validation days")
    parser.add_argument("--results-dir", default="results/validation")
    parser.add_argument("--jobs", type=int, default=os.cpu_count() or 1, help="processes at the same time")
    args = parser.parse_args(argv)
    if args.jobs < 1:
        print("Error: --jobs must be at least 1", file=sys.stderr)
        return 1
    if not (Path(args.days_root) / "splits.csv").is_file():
        print(f"Error: {args.days_root}/splits.csv not found; generate the days first (see README)", file=sys.stderr)
        return 1

    results = Path(args.results_dir)
    commands = {label: command(label, arguments, args.days_root, args.results_dir) for label, arguments in RUNS}
    print(f"{len(commands)} runs, {args.jobs} at a time; logs in {results}/", flush=True)
    codes = run_commands(commands, args.jobs, results)
    failed = [label for label, code in codes.items() if code != 0]
    if failed:
        print(f"Error: failed runs: {', '.join(failed)}; see their .log files", file=sys.stderr)
        return 1
    for output, labels in COMPARISONS:
        print()
        compare_main([str(results / label) for label in labels] + ["--output", str(results / output)])
    return 0


if __name__ == "__main__":
    sys.exit(main())
