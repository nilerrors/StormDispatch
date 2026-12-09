"""Reproduce every result in the repository with one command: days, model, predictor errors, all runs, comparisons.

    python -m experiments.reproduce
    python -m experiments.reproduce --jobs 8
    python -m experiments.reproduce --steps validation evaluation2

Works from a checkout without Generated/, Evaluation/, Evaluation2/, results/ or models/: whatever is missing is made
again. Steps, in order (each is one of the README commands; --steps runs a selection, still in this order):

  generate     the days, only where <root>/splits.csv is missing:
                 Generated    seed 42, 96 training and 24 validation days (training, tuning, teams comparison)
                 Evaluation   seed 73, 8 days (first evaluation)
                 Evaluation2  seed 2027, 8 days (final evaluation, held out)
  train        the demand predictor, only if models/demand_mlp.npz is missing or --retrain is given
                 (experiments/train_demand.py train; writes the .npz and the .json training record)
  predictor    errors of the frozen predictor on both evaluation sets (train_demand.py report)
                 -> results/predictor/evaluation1.txt and evaluation2.txt
  teams        teams allowed versus single responders only, first 6 validation days, repositioning off
                 -> results/teams_on, results/teams_off, results/teams_comparison.md
  validation   the critical_weight comparison (experiments/validate_critical_weight.py) -> results/validation
  evaluation1  the first evaluation as it was run, with critical_weight 3 (the default at the time)
                 -> results/evaluation1 (baseline, reposition_mlp, reposition_historical, comparison.md)
  evaluation2  the final evaluation (experiments/evaluate_final.py) -> results/evaluation2
  analysis     why deadlines are missed, and what the moves do (experiments/analyse.py) -> results/analysis

Every step writes its output to results/logs/<step>.log (the steps that run several commands also keep their own logs
next to their results). The planner is deterministic, so plans, statistics, comparisons and analyses are the same as
before; only runtimes and the recorded git commit differ. Retraining on another machine can change the model weights
in the last digits (about 1e-15, from a different floating-point library); on the evaluation days this gave the same
plans.

Run it from a clean git state, so every summary.txt records exactly the committed code.
Exit code: 0 when every step succeeded, 1 at the first step that failed.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional, Sequence

from experiments.evaluate_days import CODE_STATUS

PYTHON = sys.executable
DAY_SETS = (
    ("Generated", ("--seed", "42", "--training", "96", "--validation", "24")),
    ("Evaluation", ("--seed", "73", "--evaluation", "8")),
    ("Evaluation2", ("--seed", "2027", "--evaluation", "8")),
)
MODEL = "models/demand_mlp.npz"
STEPS = ("generate", "train", "predictor", "teams", "validation", "evaluation1", "evaluation2", "analysis")
EVALUATION1 = (
    ("baseline", ("--config", "configs/no_reposition.json")),
    ("reposition_mlp", ("--set", "critical_weight=3")),
    ("reposition_historical", ("--config", "configs/reposition_historical.json", "--set", "critical_weight=3")),
)
TEAMS = (
    ("teams_on", ("--config", "configs/no_reposition.json")),
    ("teams_off", ("--config", "configs/single_responder_only.json", "--set", "reposition=off")),
)


def evaluate_days(days_root: str, split: str, label: str, results_dir: str, jobs: int,
                  arguments: Sequence[str] = ()) -> list[str]:
    return [PYTHON, "-m", "experiments.evaluate_days", days_root, "--split", split, "--label", label,
            "--results-dir", results_dir, "--jobs", str(jobs), *arguments]


def compare(runs: Sequence[str], output: str) -> list[str]:
    return [PYTHON, "-m", "experiments.compare_runs", *runs, "--output", output]


def commands_for(step: str, jobs: int, retrain: bool) -> list[tuple[list[str], Optional[Path]]]:
    """The commands of one step, in order, each with an optional file that receives its output instead of the log."""
    if step == "generate":
        return [([PYTHON, "incident_generator.py", *arguments, "--output", root], None)
                for root, arguments in DAY_SETS if not (Path(root) / "splits.csv").is_file()]
    if step == "train":
        if Path(MODEL).is_file() and not retrain:
            return []
        return [([PYTHON, "-m", "experiments.train_demand", "train", "Generated", "--out", MODEL], None)]
    if step == "predictor":
        return [([PYTHON, "-m", "experiments.train_demand", "report", MODEL, root, "--split", "evaluation"],
                 Path("results/predictor") / f"{name}.txt")
                for root, name in (("Evaluation", "evaluation1"), ("Evaluation2", "evaluation2"))]
    if step == "teams":
        runs = [(evaluate_days("Generated", "validation", label, "results", jobs, ("--limit", "6", *arguments)), None)
                for label, arguments in TEAMS]
        return runs + [(compare([f"results/{label}" for label, _ in TEAMS], "results/teams_comparison.md"), None)]
    if step == "validation":
        return [([PYTHON, "-m", "experiments.validate_critical_weight", "--jobs", str(jobs)], None)]
    if step == "evaluation1":
        runs = [(evaluate_days("Evaluation", "evaluation", label, "results/evaluation1", jobs, arguments), None)
                for label, arguments in EVALUATION1]
        return runs + [(compare([f"results/evaluation1/{label}" for label, _ in EVALUATION1],
                                "results/evaluation1/comparison.md"), None)]
    if step == "evaluation2":
        return [([PYTHON, "-m", "experiments.evaluate_final", "--jobs", str(jobs)], None)]
    if step == "analysis":
        return [([PYTHON, "-m", "experiments.analyse", "misses", "Evaluation2", "--split", "evaluation",
                  "--jobs", str(jobs)], None),
                ([PYTHON, "-m", "experiments.analyse", "moves", "results/evaluation2/reposition_mlp",
                  "results/evaluation2/baseline", "Evaluation2"], None)]
    raise ValueError(f"unknown step {step}")


def run_step(step: str, commands: list[tuple[list[str], Optional[Path]]], log_path: Path) -> bool:
    """Run the commands one after another; their output goes to the log (or to their own file). False on a failure."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log:
        for command, output in commands:
            log.write("$ " + " ".join(command) + "\n")
            log.flush()
            if output is None:
                code = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT).returncode
            else:
                output.parent.mkdir(parents=True, exist_ok=True)
                with output.open("w", encoding="utf-8") as stream:
                    code = subprocess.run(command, stdout=stream, stderr=log).returncode
                log.write(f"(output in {output})\n")
            if code != 0:
                log.write(f"exit code {code}\n")
                return False
    return True


def uncommitted_changes() -> bool:
    try:
        return bool(subprocess.run(CODE_STATUS, capture_output=True,
                                   text=True, check=True).stdout.strip())
    except (OSError, subprocess.CalledProcessError):
        return False


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Reproduce every result: days, model, runs, comparisons, analyses")
    parser.add_argument("--steps", nargs="+", choices=STEPS, default=list(STEPS), help="run only these steps")
    parser.add_argument("--jobs", type=int, default=os.cpu_count() or 1, help="processes at the same time")
    parser.add_argument("--retrain", action="store_true", help="train the predictor even if the model file exists")
    args = parser.parse_args(argv)
    if args.jobs < 1:
        print("Error: --jobs must be at least 1", file=sys.stderr)
        return 1
    if not Path("incident_generator.py").is_file():
        print("Error: run this from the repository root", file=sys.stderr)
        return 1
    if uncommitted_changes():
        print("Warning: there are uncommitted changes; the summaries will say so", file=sys.stderr)

    began = time.perf_counter()
    for step in (s for s in STEPS if s in args.steps):
        commands = commands_for(step, args.jobs, args.retrain)
        if not commands:
            print(f"{step}: nothing to do (already there)", flush=True)
            continue
        log = Path("results/logs") / f"{step}.log"
        start = time.perf_counter()
        print(f"{step}: running ({len(commands)} command{'s' if len(commands) > 1 else ''}) ...", flush=True)
        if not run_step(step, commands, log):
            print(f"Error: {step} failed; see {log}", file=sys.stderr)
            return 1
        print(f"{step}: done in {time.perf_counter() - start:.0f} s", flush=True)
    print(f"All steps done in {time.perf_counter() - began:.0f} s; logs in results/logs/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
