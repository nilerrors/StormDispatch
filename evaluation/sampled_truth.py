"""Sampled-truth evaluation of a plan. For tests and the report only: run.py never imports this.

The planner never learns the true road states. To estimate what a plan would achieve in reality we draw
possible true worlds from the beliefs and replay the plan in each of them.

World      for every directed road, a true status drawn from its posterior P(Status | evidence); roads are independent.
           Optionally also a true traffic level drawn from the traffic belief (config.sample_traffic);
           otherwise the traffic multiplier is the expectation under the traffic belief.
Sampling   the sampling step of prior sampling: draw one uniform number and pick the value whose cumulative
           probability first exceeds it. Roads are visited in sorted order and use one number each, so the same
           seed gives the same worlds for every configuration of the same scenario (paired comparisons).
Truth      the truth is described by a Config too (its status and traffic multipliers, tolerance, sample_traffic).
           By default it is the planner's own config; sensitivity runs pass a fixed one, so that every variation of
           the planner's assumptions is judged against the same world.
Replay     each plan entry is replayed on its own: it fails if its path contains a Blocked road; otherwise
           its arrival is start + sum of free-flow time * status multiplier * traffic multiplier of each road.
           Knock-on effects are ignored: a late arrival does not delay the same responder's next entry.
"""
from __future__ import annotations

import argparse
import math
import random
import sys
from dataclasses import dataclass
from typing import Optional, Sequence

from ers.belief_model import BeliefModel
from ers.config import Config, load_config
from ers.loading import load_scenario
from ers.models import Incident, RoadKey, meets_deadline
from ers.pipeline import plan_scenario
from ers.state import IncidentRecord, StartedAssignment
from ers.stats import compute_statistics


def sample_from(distribution: dict[str, float], draw: float) -> str:
    """The first value whose cumulative probability exceeds the uniform draw."""
    cumulative = 0.0
    last = ""
    for value, probability in distribution.items():
        cumulative += probability
        last = value
        if draw < cumulative:
            return value
    return last     # a draw at the very top, or rounding in the cumulative sum


@dataclass(frozen=True)
class TrueWorld:
    statuses: dict[RoadKey, str]
    traffic_levels: Optional[dict[RoadKey, str]]


def sample_world(beliefs: BeliefModel, rng: random.Random, sample_traffic: bool) -> TrueWorld:
    keys = sorted(beliefs.road_keys())
    statuses = {key: sample_from(beliefs.belief(key).posterior, rng.random()) for key in keys}
    levels = None
    if sample_traffic:
        levels = {key: sample_from(beliefs.belief(key).traffic_belief, rng.random()) for key in keys}
    return TrueWorld(statuses, levels)


@dataclass(frozen=True)
class EntryOutcome:
    incident_id: str
    passable: bool
    arrival: float          # infinity when the path is blocked
    met: bool               # passable and within the deadline


def road_time(key: RoadKey, world: TrueWorld, beliefs: BeliefModel, config: Config) -> Optional[float]:
    """True seconds to drive the road in this world, or None if it is blocked."""
    status = world.statuses[key]
    if status == "Blocked":
        return None
    belief = beliefs.belief(key)
    if world.traffic_levels is not None:
        traffic = config.traffic_multipliers[world.traffic_levels[key]]
    else:
        traffic = sum(p * config.traffic_multipliers[state] for state, p in belief.traffic_belief.items())
    return belief.free_flow_time * config.status_multipliers[status] * traffic


def replay_entry(assignment: StartedAssignment, incident: Incident, world: TrueWorld,
                 beliefs: BeliefModel, config: Config) -> EntryOutcome:
    travel = 0.0
    for hop in zip(assignment.path, assignment.path[1:]):
        step = road_time(hop, world, beliefs, config)
        if step is None:
            return EntryOutcome(incident.id, False, math.inf, False)
        travel += step
    arrival = assignment.start + travel
    return EntryOutcome(incident.id, True, arrival, meets_deadline(arrival, incident.deadline, config.deadline_tolerance))


@dataclass(frozen=True)
class Evaluation:
    worlds: int
    incidents: int                              # all incidents of the scenario
    entries: int                                # plan entries (handled incidents)
    realised_met_percent: float                 # over all incidents; unhandled and failed count as missed
    path_failure_rate: float                    # share of (entry, world) pairs with a blocked road on the path
    expected_failure_rate: float                # the same, computed from the beliefs: mean of 1 - passable probability
    late_rate_among_passable: float             # passable entries that arrive after the deadline
    mean_realised_response_time: Optional[float]
    per_entry_failure: dict[str, float]         # incident id to its failure frequency


def evaluate_plan(started: Sequence[StartedAssignment], records: dict[str, IncidentRecord],
                  beliefs: BeliefModel, config: Config, worlds: Optional[int] = None,
                  seed: Optional[int] = None, truth_config: Optional[Config] = None) -> Evaluation:
    truth = truth_config or config
    n_worlds = config.n_worlds if worlds is None else worlds
    rng = random.Random(config.seed if seed is None else seed)
    failures = {a.incident_id: 0 for a in started}
    met_total = passable_total = late_total = 0
    time_sum = 0.0
    for _ in range(n_worlds):
        world = sample_world(beliefs, rng, truth.sample_traffic)
        for assignment in started:
            incident = records[assignment.incident_id].incident
            outcome = replay_entry(assignment, incident, world, beliefs, truth)
            if not outcome.passable:
                failures[assignment.incident_id] += 1
                continue
            passable_total += 1
            time_sum += outcome.arrival - incident.timestamp
            if outcome.met:
                met_total += 1
            else:
                late_total += 1
    pairs = n_worlds * len(started)
    total = len(records)
    return Evaluation(
        worlds=n_worlds, incidents=total, entries=len(started),
        realised_met_percent=(100.0 * met_total / (n_worlds * total)) if total else 100.0,
        path_failure_rate=(sum(failures.values()) / pairs) if pairs else 0.0,
        expected_failure_rate=(sum(1.0 - beliefs.passable_probability(a.path) for a in started) / len(started)) if started else 0.0,
        late_rate_among_passable=(late_total / passable_total) if passable_total else 0.0,
        mean_realised_response_time=(time_sum / passable_total) if passable_total else None,
        per_entry_failure={incident_id: count / n_worlds for incident_id, count in failures.items()},
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Plan a scenario and estimate how it would fare in sampled true worlds")
    parser.add_argument("scenario_dir")
    parser.add_argument("--config", default=None)
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config, args.overrides)
        scenario = load_scenario(args.scenario_dir)
    except (ValueError, FileNotFoundError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    outcome = plan_scenario(scenario, config)
    stats = compute_statistics(outcome.result.started, outcome.result.records, outcome.beliefs, config)
    evaluation = evaluate_plan(outcome.result.started, outcome.result.records, outcome.beliefs, config)
    print(f"Scenario {scenario.name}: {stats.handled} handled, {stats.unhandled} unhandled")
    print(f"  estimated deadlines met (model):          {stats.deadlines_met_percent:.1f}%")
    print(f"  realised deadlines met ({evaluation.worlds} worlds): {evaluation.realised_met_percent:.1f}%")
    print(f"  path failure rate: {100 * evaluation.path_failure_rate:.1f}% (expected from beliefs {100 * evaluation.expected_failure_rate:.1f}%)")
    print(f"  late among passable paths: {100 * evaluation.late_rate_among_passable:.1f}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())

