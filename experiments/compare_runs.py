"""Compare runs of experiments/evaluate_days.py day by day.

    python -m experiments.compare_runs results/val_base results/val_cw3 results/val_cw10

The first run is the reference. For every other run and every measure it prints, over the days both runs share:
    reference mean, run mean,
    mean difference (run - reference) and its standard error (standard deviation of the differences / sqrt(days)),
    days on which the run is better / worse than the reference.
Differences are paired: both runs played exactly the same days, so day-to-day variation in demand cancels out.
"Better" means higher, except for the average response time, where lower is better.
--output FILE also writes the table as markdown.
"""
from __future__ import annotations

import argparse
import csv
import statistics
import sys
from pathlib import Path
from typing import Optional, Sequence

MEASURES = ("deadlines_met_percent", "met_percent_Critical", "met_percent_High", "met_percent_Medium",
            "met_percent_Low", "average_response_time", "moves")
LOWER_IS_BETTER = {"average_response_time"}


def load_run(folder: Path) -> dict[str, dict[str, str]]:
    with (folder / "days.csv").open(newline="", encoding="utf-8") as stream:
        return {row["day"]: row for row in csv.DictReader(stream)}


def paired(reference: dict[str, dict[str, str]], run: dict[str, dict[str, str]],
           measure: str) -> Optional[dict[str, float]]:
    """Paired comparison on the shared days, or None when the measure is missing."""
    days = [d for d in reference if d in run and reference[d].get(measure, "") != "" and run[d].get(measure, "") != ""]
    if not days:
        return None
    base = [float(reference[d][measure]) for d in days]
    other = [float(run[d][measure]) for d in days]
    diffs = [o - b for o, b in zip(other, base)]
    sign = -1 if measure in LOWER_IS_BETTER else 1
    return {"days": len(days), "reference": statistics.mean(base), "run": statistics.mean(other),
            "difference": statistics.mean(diffs),
            "standard_error": statistics.stdev(diffs) / len(diffs) ** 0.5 if len(diffs) > 1 else 0.0,
            "better": sum(1 for d in diffs if sign * d > 0), "worse": sum(1 for d in diffs if sign * d < 0)}


def table(folders: Sequence[Path], measures: Sequence[str]) -> list[str]:
    reference = load_run(folders[0])
    lines = [f"Reference: {folders[0].name}", "",
             "| run | measure | days | reference | run | difference | standard error | better / worse |",
             "|---|---|---|---|---|---|---|---|"]
    for folder in folders[1:]:
        run = load_run(folder)
        for measure in measures:
            result = paired(reference, run, measure)
            if result is None:
                continue
            lines.append(f"| {folder.name} | {measure} | {result['days']} | {result['reference']:.2f} | "
                         f"{result['run']:.2f} | {result['difference']:+.2f} | {result['standard_error']:.2f} | "
                         f"{result['better']} / {result['worse']} |")
    return lines


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Compare evaluate_days runs day by day")
    parser.add_argument("runs", nargs="+", help="results/<label> folders; the first is the reference")
    parser.add_argument("--measures", nargs="+", default=list(MEASURES))
    parser.add_argument("--output", default=None, help="also write the table to this markdown file")
    args = parser.parse_args(argv)
    folders = [Path(run) for run in args.runs]
    if len(folders) < 2:
        print("Error: give a reference run and at least one other run", file=sys.stderr)
        return 1
    missing = [str(f) for f in folders if not (f / "days.csv").is_file()]
    if missing:
        print(f"Error: no days.csv in {', '.join(missing)}", file=sys.stderr)
        return 1
    lines = table(folders, args.measures)
    print("\n".join(lines))
    if args.output:
        Path(args.output).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
