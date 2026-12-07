"""Collects the numbers the report needs in one markdown file. Not part of the system; run.py never imports this.

For every scenario it runs the planner with the default configuration and reports the statistics, the result of the
independent validator, the size of the searches, and the estimate against the sampled truth. Then it appends the
sensitivity sweeps (same sampled worlds and the same truth for every variation).

Usage:  python -m evaluation.report_numbers Scenarios/Scenario1 Scenarios/Scenario2 Scenarios/Scenario3 \
            --worlds 1000 --output report_numbers.md
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from typing import Optional, Sequence

from ers.config import config_from_dict
from ers.loading import load_scenario
from ers.models import Scenario
from ers.pipeline import plan_scenario
from ers.plan_io import plan_entries
from ers.stats import compute_statistics, format_statistics, parameter_text
from ers.validator import validate
from evaluation.sampled_truth import evaluate_plan
from evaluation.sensitivity import format_group, sweep


@dataclass(frozen=True)
class DefaultRow:
    scenario: str
    handled: int
    unhandled_text: str
    responders_used: int
    average_response_time: Optional[float]
    estimated_met: float
    realised_met: float
    failure_sampled: float
    failure_expected: float
    relaxed: int
    validator: str
    largest_search: int
    modes: str


def default_row(scenario: Scenario, worlds: int, seed: int) -> DefaultRow:
    config = config_from_dict({})
    outcome = plan_scenario(scenario, config)
    result = outcome.result
    stats = compute_statistics(result.started, result.records, outcome.beliefs, config)
    evaluation = evaluate_plan(result.started, result.records, outcome.beliefs, config, worlds, seed)
    text = format_statistics(stats, config)
    report = validate(scenario, outcome.beliefs, plan_entries(result.started), text, config)
    reasons = ", ".join(f"{name}: {count}" for name, count in sorted(stats.unhandled_by_reason.items()))
    return DefaultRow(
        scenario=scenario.name, handled=stats.handled,
        unhandled_text=f"{stats.unhandled} ({reasons})" if stats.unhandled else "0",
        responders_used=stats.responders_used, average_response_time=stats.average_response_time,
        estimated_met=stats.deadlines_met_percent, realised_met=evaluation.realised_met_percent,
        failure_sampled=100.0 * evaluation.path_failure_rate, failure_expected=100.0 * evaluation.expected_failure_rate,
        relaxed=stats.relaxed_assignments,
        validator="OK" if report.ok else f"{len(report.errors)} errors",
        largest_search=max((moment.visited for moment in result.moments), default=0),
        modes="/".join(sorted({moment.mode for moment in result.moments})) or "none",
    )


def results_table(rows: Sequence[DefaultRow]) -> list[str]:
    lines = ["| Scenario | Handled | Unhandled | Responders used | Avg response time (s) | Met (estimated) | Met (sampled truth) "
             "| Blocked paths (sampled / expected) | Relaxed routes | Validator | Largest search | Allocation |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        average = "n/a" if r.average_response_time is None else f"{r.average_response_time:.1f}"
        lines.append(f"| {r.scenario} | {r.handled} | {r.unhandled_text} | {r.responders_used} | {average} | {r.estimated_met:.1f}% "
                     f"| {r.realised_met:.1f}% | {r.failure_sampled:.1f}% / {r.failure_expected:.1f}% | {r.relaxed} | {r.validator} "
                     f"| {r.largest_search} | {r.modes} |")
    return lines


def build_report(folders: Sequence[str], worlds: int, seed: int) -> str:
    scenarios = [load_scenario(folder) for folder in folders]
    lines = ["# Numbers for the report", "",
             f"Sampled truth: {worlds} worlds, seed {seed}. 'Met' is deadlines met over ALL incidents; unhandled incidents and blocked paths "
             "count as missed. 'Estimated' is the planner's own statistic under its belief model.", "",
             f"Default parameters: {parameter_text(config_from_dict({}))}", "",
             "## Default configuration", ""]
    lines += results_table([default_row(scenario, worlds, seed) for scenario in scenarios])
    lines += ["", "## Sensitivity (one assumption changed at a time; same sampled worlds and the same truth for every row)", ""]
    for scenario in scenarios:
        lines += [f"### {scenario.name}", "", "```"]
        for title, rows in sweep(scenario, worlds, seed):
            lines += format_group(title, rows)
        lines += ["```", ""]
    return "\n".join(lines) + "\n"


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Write the numbers the report needs into a markdown file")
    parser.add_argument("scenario_dirs", nargs="+")
    parser.add_argument("--worlds", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--output", default="report_numbers.md")
    args = parser.parse_args(argv)
    try:
        text = build_report(args.scenario_dirs, args.worlds, args.seed)
    except (ValueError, FileNotFoundError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    with open(args.output, "w", encoding="utf-8") as handle:
        handle.write(text)
    print(f"Wrote {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

