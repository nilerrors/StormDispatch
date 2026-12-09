"""The final evaluation (evaluation 2) in one command: new held-out days, three runs, one comparison.

    python -m experiments.evaluate_final
    python -m experiments.evaluate_final --jobs 8

1. Generates the held-out days if <days-root>/splits.csv does not exist yet:
       python incident_generator.py --seed 2027 --evaluation 8 --output Evaluation2
   These days were never used for training, tuning or the first evaluation (seed 73).
2. Runs, one after another, each with its days spread over --jobs processes (python -m experiments.evaluate_days ...
   --jobs N; default: the number of CPU cores):
       baseline               --config configs/no_reposition.json        (repositioning off)
       reposition_mlp         the default configuration                  (repositioning with the trained predictor)
       reposition_historical  --config configs/reposition_historical.json (ablation: the historical lookup table)
   Each run's output goes to <results-dir>/<label>.log.
3. Compares the runs day by day (experiments/compare_runs.py), prints the table and writes <results-dir>/comparison.md.

Run it from a clean git state (no uncommitted changes), so every summary.txt records exactly the committed code.
Exit code: 0 when every run succeeded and validated, 1 otherwise.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path
from typing import Optional, Sequence

from experiments.compare_runs import main as compare_main
from experiments.evaluate_days import CODE_STATUS
from experiments.validate_critical_weight import run_commands

RUNS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("baseline", ("--config", "configs/no_reposition.json")),
    ("reposition_mlp", ()),
    ("reposition_historical", ("--config", "configs/reposition_historical.json")),
)


def generate_command(seed: int, days: int, days_root: str) -> list[str]:
    return [sys.executable, "incident_generator.py", "--seed", str(seed), "--evaluation", str(days),
            "--output", days_root]


def run_command(label: str, arguments: Sequence[str], days_root: str, results_dir: str, jobs: int) -> list[str]:
    return [sys.executable, "-m", "experiments.evaluate_days", days_root, "--split", "evaluation", "--label", label,
            "--results-dir", results_dir, "--jobs", str(jobs), *arguments]


def uncommitted_changes() -> bool:
    try:
        return bool(subprocess.run(CODE_STATUS, capture_output=True,
                                   text=True, check=True).stdout.strip())
    except (OSError, subprocess.CalledProcessError):
        return False


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run the final evaluation (evaluation 2)")
    parser.add_argument("--seed", type=int, default=2027, help="generator seed of the held-out days")
    parser.add_argument("--days", type=int, default=8, help="number of held-out days")
    parser.add_argument("--days-root", default="Evaluation2")
    parser.add_argument("--results-dir", default="results/evaluation2")
    parser.add_argument("--jobs", type=int, default=os.cpu_count() or 1, help="days run at the same time per run")
    args = parser.parse_args(argv)
    if args.jobs < 1:
        print("Error: --jobs must be at least 1", file=sys.stderr)
        return 1
    if uncommitted_changes():
        print("Warning: there are uncommitted changes; the summaries will say so", file=sys.stderr)

    results = Path(args.results_dir)
    results.mkdir(parents=True, exist_ok=True)
    if not (Path(args.days_root) / "splits.csv").is_file():
        print(f"Generating {args.days} held-out days (seed {args.seed}) in {args.days_root}", flush=True)
        codes = run_commands({"generate": generate_command(args.seed, args.days, args.days_root)}, 1, results)
        if codes["generate"] != 0:
            print(f"Error: generating the days failed; see {results}/generate.log", file=sys.stderr)
            return 1

    for label, arguments in RUNS:      # one after another; each run uses --jobs processes for its days
        codes = run_commands({label: run_command(label, arguments, args.days_root, args.results_dir, args.jobs)},
                             1, results)
        if codes[label] != 0:
            print(f"Error: {label} failed; see {results}/{label}.log", file=sys.stderr)
            return 1
    print()
    return compare_main([str(results / label) for label, _ in RUNS] + ["--output", str(results / "comparison.md")])


if __name__ == "__main__":
    sys.exit(main())
