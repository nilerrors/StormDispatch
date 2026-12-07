"""Sensitivity sweeps for the report: change one assumption at a time and compare plans, model estimates and sampled truth.

Not part of the system; run.py never imports this. Every variation uses the same sampled worlds (same seed) and
the same truth (the default multipliers), so differences between rows come from the plans, not from the truth.

Usage:  python -m evaluation.sensitivity Scenarios/Scenario1 Scenarios/Scenario3 --worlds 500
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from typing import Any, Optional, Sequence

from ers.config import config_from_dict
from ers.loading import load_scenario
from ers.models import Scenario
from ers.pipeline import plan_scenario
from ers.stats import compute_statistics
from evaluation.sampled_truth import evaluate_plan

ONES = {"Low": 1.0, "Medium": 1.0, "High": 1.0}
STRONG = {"Low": 1.0, "Medium": 1.2, "High": 1.5}

GROUPS: list[tuple[str, list[tuple[str, dict[str, Any]]]]] = [
    ("traffic multipliers (Low / Medium / High)", [
        ("1 / 1 / 1 (no effect)", {"traffic_multipliers": ONES}),
        ("1 / 1.1 / 1.25 (default)", {}),
        ("1 / 1.2 / 1.5", {"traffic_multipliers": STRONG}),
    ]),
    ("pricing mode", [
        ("free_flow", {"pricing_mode": "free_flow"}),
        ("expected_evidence_only (default)", {}),
        ("expected_all", {"pricing_mode": "expected_all"}),
    ]),
    ("base exclusion threshold (then 0.6, 0.9)", [
        ("0.1", {"threshold_levels": [0.1, 0.6, 0.9]}),
        ("0.2", {"threshold_levels": [0.2, 0.6, 0.9]}),
        ("0.3 (default)", {}),
        ("0.5", {"threshold_levels": [0.5, 0.6, 0.9]}),
    ]),
    ("relax on late routes", [
        ("true (default)", {}),
        ("false", {"relax_on_deadline": False}),
    ]),
    ("deadline mode", [
        ("hard (default)", {}),
        ("soft", {"deadline_mode": "soft"}),
    ]),
    ("objective order", [
        ("metric_major (default)", {}),
        ("priority_major", {"objective_order": "priority_major"}),
    ]),
    ("allocation", [
        ("exact (default)", {}),
        ("staged with cap 1 (greedy)", {"allocation_mode": "staged_only", "enumeration_cap": 1}),
    ]),
]


@dataclass(frozen=True)
class Row:
    scenario: str
    label: str
    handled: int
    unhandled: int
    estimated_met: float
    realised_met: float
    failure_rate: float
    relaxed: int


def run_variation(scenario: Scenario, label: str, overrides: dict[str, Any], worlds: int, seed: int) -> Row:
    config = config_from_dict(overrides)
    truth = config_from_dict({})       # every variation is judged against the same truth: the default multipliers
    outcome = plan_scenario(scenario, config)
    stats = compute_statistics(outcome.result.started, outcome.result.records, outcome.beliefs, config)
    evaluation = evaluate_plan(outcome.result.started, outcome.result.records, outcome.beliefs, config, worlds, seed, truth)
    return Row(scenario.name, label, stats.handled, stats.unhandled, stats.deadlines_met_percent,
               evaluation.realised_met_percent, 100.0 * evaluation.path_failure_rate, stats.relaxed_assignments)


def sweep(scenario: Scenario, worlds: int, seed: int) -> list[tuple[str, list[Row]]]:
    return [(title, [run_variation(scenario, label, overrides, worlds, seed) for label, overrides in variations])
            for title, variations in GROUPS]


def format_group(title: str, rows: Sequence[Row]) -> list[str]:
    lines = [f"  {title}", f"    {'variation':36s} handled  unhandled  estimated  realised  path failure  relaxed"]
    for row in rows:
        lines.append(f"    {row.label:36s} {row.handled:7d}  {row.unhandled:9d}  {row.estimated_met:8.1f}%  "
                     f"{row.realised_met:7.1f}%  {row.failure_rate:11.1f}%  {row.relaxed:7d}")
    return lines


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Sensitivity sweeps over the planner's assumptions")
    parser.add_argument("scenario_dirs", nargs="+")
    parser.add_argument("--worlds", type=int, default=500)
    parser.add_argument("--seed", type=int, default=12345)
    args = parser.parse_args(argv)
    for folder in args.scenario_dirs:
        try:
            scenario = load_scenario(folder)
        except (ValueError, FileNotFoundError) as error:
            print(f"Error: {error}", file=sys.stderr)
            return 1
        print(f"Scenario {scenario.name} ({args.worlds} sampled worlds, seed {args.seed}); met = deadlines met over all incidents")
        for title, rows in sweep(scenario, args.worlds, args.seed):
            print("\n".join(format_group(title, rows)))
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())

