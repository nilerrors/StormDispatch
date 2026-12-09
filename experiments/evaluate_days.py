"""Run the planner on many generated days and keep every output.

    python -m experiments.evaluate_days Evaluation --split evaluation --label baseline
    python -m experiments.evaluate_days Generated --split validation --label teams_off --config configs/single_responder_only.json
    python -m experiments.evaluate_days Generated --split validation --label step15 --set release_step=15
    python -m experiments.evaluate_days Generated --split validation --skip 6 --limit 12 --label val_base --config configs/no_reposition.json
    python -m experiments.evaluate_days Evaluation2 --split evaluation --label baseline --jobs 8   (8 days at once)

days_root is a folder written by incident_generator.py in batch mode (Scenario1, Scenario2, ... and splits.csv).
For every day of the chosen split this does exactly what run.py does (same planner, same plan.json and statistics.txt,
same validator) and writes:

    results/<label>/<ScenarioN>/plan.json, statistics.txt   the outputs of that day (and repositions.json when
                                                            repositioning is on)
    results/<label>/days.csv                                one row per day: every statistic, per priority, runtime
    results/<label>/summary.txt                             mean, standard deviation, min and max over the days,
                                                            plus the command, configuration and git commit

The run stops with exit code 2 if the validator rejects any day (that day's files are kept), 1 on bad input.
"""
from __future__ import annotations

import argparse
import csv
import json
import shlex
import statistics as stats_module
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
from typing import Any, Optional, Sequence

from ers.config import Config, load_config
from ers.loading import load_scenario
from ers.models import meets_deadline
from ers.pipeline import plan_scenario
from ers.plan_io import load_plan_json, write_moves, write_plan
from ers.stats import compute_statistics, format_statistics, parameter_text, team_arrivals, write_statistics
from ers.validator import validate

PRIORITIES = ("Critical", "High", "Medium", "Low")
REASONS = ("NO_CAPABLE", "NO_ROUTE", "DEADLINE", "OFF_DUTY")

# Columns summarised over the days in summary.txt (all columns are in days.csv).
SUMMARY_COLUMNS = ("incidents", "handled", "deadlines_met_percent", "average_response_time", "responders_used",
                   "team_incidents", "teammate_wait_total", "average_release_delay", "moves", "move_time_total",
                   *(f"met_percent_{p}" for p in PRIORITIES), *(f"unhandled_{r}" for r in REASONS), "runtime_s")


def days_of_split(days_root: Path, split: Optional[str]) -> list[str]:
    """Scenario folder names of one split, in the order of splits.csv (all splits when split is None)."""
    splits_file = days_root / "splits.csv"
    if not splits_file.is_file():
        raise FileNotFoundError(f"{splits_file} not found: generate the days with incident_generator.py in batch mode")
    with splits_file.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    names = [row["scenario"] for row in rows if split is None or row["split"] == split]
    if not names:
        raise ValueError(f"no days with split {split!r} in {splits_file}")
    return names


def per_priority(started, records, config: Config) -> dict[str, Any]:
    """Per priority class: incidents, handled, deadlines met (% of all incidents of the class), mean response time."""
    arrivals = team_arrivals(started)
    row: dict[str, Any] = {}
    for priority in PRIORITIES:
        incidents = [r.incident for r in records.values() if r.incident.priority == priority]
        handled = [i for i in incidents if i.id in arrivals]
        met = [i for i in handled if meets_deadline(arrivals[i.id], i.deadline, config.deadline_tolerance)]
        times = [arrivals[i.id] - i.timestamp for i in handled]
        row[f"incidents_{priority}"] = len(incidents)
        row[f"handled_{priority}"] = len(handled)
        row[f"met_percent_{priority}"] = round(100 * len(met) / len(incidents), 3) if incidents else ""
        row[f"response_{priority}"] = round(sum(times) / len(times), 3) if times else ""
    return row


def run_day(day_dir: Path, out_dir: Path, config: Config) -> tuple[dict[str, Any], bool, list[str]]:
    """Plan one day like run.py, write its files, validate. Returns the days.csv row, validity and validator lines."""
    scenario = load_scenario(day_dir)
    began = time.perf_counter()
    outcome = plan_scenario(scenario, config)
    runtime = time.perf_counter() - began
    beliefs, result = outcome.beliefs, outcome.result

    out_dir.mkdir(parents=True, exist_ok=True)
    plan_path, statistics_path = out_dir / "plan.json", out_dir / "statistics.txt"
    write_plan(plan_path, result.started)
    day_stats = compute_statistics(result.started, result.records, beliefs, config, result.moves)
    write_statistics(statistics_path, format_statistics(day_stats, config))
    moves_json = None
    if config.reposition != "off":
        write_moves(out_dir / "repositions.json", result.moves)
        moves_json = load_plan_json(out_dir / "repositions.json")
    report = validate(scenario, beliefs, load_plan_json(plan_path), statistics_path.read_text(encoding="utf-8"),
                      config, moves_json)

    values = asdict(day_stats)
    reasons = values.pop("unhandled_by_reason")
    row: dict[str, Any] = {"day": day_dir.name, "incidents": values.pop("total")}
    row.update({key: (round(value, 3) if isinstance(value, float) else value) for key, value in values.items()})
    row["average_response_time"] = "" if day_stats.average_response_time is None else row["average_response_time"]
    row.update({f"unhandled_{reason}": reasons.get(reason, 0) for reason in REASONS})
    row.update(per_priority(result.started, result.records, config))
    row["valid"] = report.ok
    row["runtime_s"] = round(runtime, 2)
    return row, report.ok, report.format_lines()


def report_day(number: int, total: int, name: str, row: dict[str, Any], valid: bool, report: list[str]) -> None:
    print(f"[{number}/{total}] {name}: handled {row['handled']}/{row['incidents']}, "
          f"deadlines met {row['deadlines_met_percent']}%, {row['runtime_s']} s, {'valid' if valid else 'INVALID'}",
          flush=True)
    if not valid:
        print("\n".join(report), file=sys.stderr)


def run_days(days: Sequence[str], days_root: Path, run_dir: Path, config: Config,
             jobs: int) -> list[tuple[dict[str, Any], bool, list[str]]]:
    """run_day for every day, in day order. With jobs > 1 the days run in separate processes, at most `jobs` at a
    time; the planner is deterministic, so the results are the same as one after another (only runtime_s differs)."""
    if jobs == 1:
        results = []
        for number, name in enumerate(days, start=1):
            results.append(run_day(days_root / name, run_dir / name, config))
            report_day(number, len(days), name, *results[-1])
        return results
    with ProcessPoolExecutor(max_workers=min(jobs, len(days))) as pool:
        futures = {pool.submit(run_day, days_root / name, run_dir / name, config): name for name in days}
        done: dict[str, tuple[dict[str, Any], bool, list[str]]] = {}
        for number, future in enumerate(as_completed(futures), start=1):
            name = futures[future]
            done[name] = future.result()
            report_day(number, len(days), name, *done[name])
    return [done[name] for name in days]


def summary_lines(rows: list[dict[str, Any]]) -> list[str]:
    lines = [f"{'measure':<28}{'mean':>12}{'std':>12}{'min':>12}{'max':>12}"]
    for column in SUMMARY_COLUMNS:
        values = [float(row[column]) for row in rows if row.get(column, "") != ""]
        if not values:
            continue
        spread = stats_module.stdev(values) if len(values) > 1 else 0.0
        lines.append(f"{column:<28}{stats_module.mean(values):>12.3f}{spread:>12.3f}{min(values):>12.3f}{max(values):>12.3f}")
    return lines


# Changes to the code or configuration, not to results/: the runs themselves rewrite results/, so a run that follows
# another one would otherwise always be recorded as "with uncommitted changes".
CODE_STATUS = ["git", "status", "--porcelain", "--untracked-files=no", "--", ".", ":(exclude)results"]


def git_commit() -> str:
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(CODE_STATUS, capture_output=True, text=True,
                               check=True).stdout.strip()
        return commit + (" (with uncommitted changes)" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run the planner on generated days and keep every output")
    parser.add_argument("days_root", help="folder with ScenarioN folders and splits.csv (incident_generator.py batch output)")
    parser.add_argument("--split", default=None, choices=("training", "validation", "evaluation"),
                        help="only the days of this split (default: every day in splits.csv)")
    parser.add_argument("--label", default="baseline", help="name of this run: results/<label>/")
    parser.add_argument("--results-dir", default="results", help="parent folder of the run (default: results)")
    parser.add_argument("--config", default=None, help="JSON file with parameter values, as for run.py")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--skip", type=int, default=0, help="leave out the first N days of the split")
    parser.add_argument("--limit", type=int, default=None, help="only N days (after --skip)")
    parser.add_argument("--jobs", type=int, default=1,
                        help="run this many days at the same time, each in its own process (default 1)")
    args = parser.parse_args(argv)

    try:
        config = load_config(args.config, args.overrides)
        days = days_of_split(Path(args.days_root), args.split)[args.skip:]
        days = days[:args.limit] if args.limit is not None else days
        if not days:
            raise ValueError("no days left after --skip and --limit")
        if args.jobs < 1:
            raise ValueError("--jobs must be at least 1")
    except (ValueError, FileNotFoundError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    run_dir = Path(args.results_dir) / args.label
    run_dir.mkdir(parents=True, exist_ok=True)

    results = run_days(days, Path(args.days_root), run_dir, config, args.jobs)
    rows = [row for row, _, _ in results]
    all_valid = all(valid for _, valid, _ in results)

    with (run_dir / "days.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    command = "python -m experiments.evaluate_days " + " ".join(shlex.quote(a) for a in (argv or sys.argv[1:]))
    text = [f"Run: {args.label}", f"Command: {command}", f"Git commit: {git_commit()}",
            f"Days: {len(rows)} ({args.split or 'all splits'}) from {args.days_root}",
            f"Config: {json.dumps(asdict(config), sort_keys=True)}", f"Parameters: {parameter_text(config)}",
            f"All days valid: {'yes' if all_valid else 'NO'}", "", *summary_lines(rows)]
    (run_dir / "summary.txt").write_text("\n".join(text) + "\n", encoding="utf-8")
    print("\n".join(text[-(len(SUMMARY_COLUMNS) + 2):]))
    print(f"Wrote {run_dir}/days.csv, {run_dir}/summary.txt and one folder per day")
    return 0 if all_valid else 2


if __name__ == "__main__":
    sys.exit(main())
