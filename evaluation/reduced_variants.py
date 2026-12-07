"""Reduced-variant check for the report: does the CSP allocation ever beat or lose to the greedy baseline?

Not part of the system; run.py never imports this. A variant is the scenario with some responders removed: every
combination of 0 up to --max-removed responders (with 10 responders and 3 removed at most: 1 + 10 + 45 + 120 = 176).
For each variant three planners are run:
    greedy          staged allocation with cap 1, the greedy baseline (see test_staged_search_with_cap_one_is_the_greedy_baseline)
    metric_major    the default CSP objective
    priority_major  the CSP objective class by class, Critical first
Each CSP plan is compared with the greedy plan of the same variant on deadlines met, both as estimated by the model and
in sampled truth (same worlds, same seed and the default truth for every planner, as in evaluation/sensitivity.py).

Usage:  python -m evaluation.reduced_variants Scenarios/Scenario3 --max-removed 3 --worlds 1000
"""
from __future__ import annotations

import argparse
import dataclasses
import itertools
import sys
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

from ers.config import config_from_dict
from ers.loading import load_scenario
from ers.models import Scenario
from ers.pipeline import plan_scenario
from ers.stats import compute_statistics
from evaluation.sampled_truth import evaluate_plan

GREEDY: dict[str, Any] = {"allocation_mode": "staged_only", "enumeration_cap": 1}
PLANNERS: list[tuple[str, dict[str, Any]]] = [
    ("metric_major (default)", {}),
    ("priority_major", {"objective_order": "priority_major"}),
]


@dataclass(frozen=True)
class Outcome:
    plan: tuple                 # (start, responder, incident, path) of every started assignment, sorted
    estimated_met: float        # percent of all incidents, under the model
    realised_met: float         # percent of all incidents, sampled truth


@dataclass
class Tally:
    """How one CSP planner compares with greedy over all variants."""
    same_plan: int = 0
    worse_estimated: int = 0
    better_estimated: int = 0
    worse_sampled: int = 0
    better_sampled: int = 0
    differing: list[str] = field(default_factory=list)   # variants where the deadlines met differ


def remove_responders(scenario: Scenario, removed: Sequence[str]) -> Scenario:
    return dataclasses.replace(scenario, responders=tuple(r for r in scenario.responders if r.id not in removed))


def variants(scenario: Scenario, max_removed: int) -> list[tuple[str, ...]]:
    """Every set of 0 up to max_removed responder ids, in a fixed order."""
    ids = [responder.id for responder in scenario.responders]
    return [combo for k in range(max_removed + 1) for combo in itertools.combinations(ids, k)]


def run_planner(scenario: Scenario, overrides: dict[str, Any], worlds: int, seed: int) -> Outcome:
    config = config_from_dict(overrides)
    truth = config_from_dict({})       # every planner is judged against the same truth: the default multipliers
    outcome = plan_scenario(scenario, config)
    stats = compute_statistics(outcome.result.started, outcome.result.records, outcome.beliefs, config)
    evaluation = evaluate_plan(outcome.result.started, outcome.result.records, outcome.beliefs, config, worlds, seed, truth)
    plan = tuple(sorted((a.start, a.responder_id, a.incident_id, tuple(a.path)) for a in outcome.result.started))
    return Outcome(plan, stats.deadlines_met_percent, evaluation.realised_met_percent)


def compare(scenario: Scenario, max_removed: int, worlds: int, seed: int) -> tuple[int, dict[str, Tally]]:
    tallies = {label: Tally() for label, _ in PLANNERS}
    removed_sets = variants(scenario, max_removed)
    for removed in removed_sets:
        variant = remove_responders(scenario, removed)
        greedy = run_planner(variant, GREEDY, worlds, seed)
        name = "none removed" if not removed else "without " + ", ".join(removed)
        for label, overrides in PLANNERS:
            csp = run_planner(variant, overrides, worlds, seed)
            tally = tallies[label]
            tally.same_plan += csp.plan == greedy.plan
            tally.worse_estimated += csp.estimated_met < greedy.estimated_met
            tally.better_estimated += csp.estimated_met > greedy.estimated_met
            tally.worse_sampled += csp.realised_met < greedy.realised_met
            tally.better_sampled += csp.realised_met > greedy.realised_met
            if csp.estimated_met != greedy.estimated_met or csp.realised_met != greedy.realised_met:
                tally.differing.append(f"{name}: estimated {csp.estimated_met:.1f} vs {greedy.estimated_met:.1f}, "
                                       f"sampled {csp.realised_met:.1f} vs {greedy.realised_met:.1f}")
    return len(removed_sets), tallies


def format_report(scenario_name: str, count: int, tallies: dict[str, Tally], max_removed: int,
                  worlds: int, seed: int) -> list[str]:
    lines = [f"Scenario {scenario_name}: {count} variants (0 to {max_removed} responders removed), "
             f"{worlds} sampled worlds, seed {seed}; compared with the greedy baseline",
             f"    {'planner':24s} same plan  worse (est.)  better (est.)  worse (sampled)  better (sampled)"]
    for label, tally in tallies.items():
        lines.append(f"    {label:24s} {tally.same_plan:9d}  {tally.worse_estimated:12d}  {tally.better_estimated:13d}  "
                     f"{tally.worse_sampled:15d}  {tally.better_sampled:16d}")
    for label, tally in tallies.items():
        for line in tally.differing:
            lines.append(f"    {label}, {line}")
    return lines


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Compare the CSP allocation with greedy on reduced variants of a scenario")
    parser.add_argument("scenario_dirs", nargs="+")
    parser.add_argument("--max-removed", type=int, default=3)
    parser.add_argument("--worlds", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=12345)
    args = parser.parse_args(argv)
    if args.max_removed < 0:
        print("Error: --max-removed must be at least 0", file=sys.stderr)
        return 1
    for folder in args.scenario_dirs:
        try:
            scenario = load_scenario(folder)
        except (ValueError, FileNotFoundError) as error:
            print(f"Error: {error}", file=sys.stderr)
            return 1
        count, tallies = compare(scenario, args.max_removed, args.worlds, args.seed)
        print("\n".join(format_report(scenario.name, count, tallies, args.max_removed, args.worlds, args.seed)))
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())

