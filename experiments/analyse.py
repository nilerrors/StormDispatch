"""Analyses of what repositioning does. Nothing here changes the system; it only observes and reads results.

    python -m experiments.analyse misses Evaluation2 --split evaluation --jobs 8
    python -m experiments.analyse moves results/evaluation2/reposition_mlp results/evaluation2/baseline Evaluation2

misses  Why do incidents miss their deadline? Re-runs every day twice (repositioning off, and the default
        configuration) and, at the moment an incident becomes unhandled because no team can reach it in time
        (DEADLINE), puts it in exactly one category:
            free_but_far     free, on-duty responders with the needed skills exist, but none arrives in time
            busy_moving      the skilled responders are busy, and at least one is driving a repositioning move
            busy_lower       the skilled responders are busy, at least one on an incident of lower priority
            busy_same_or_higher  the skilled responders are all busy on incidents of the same or higher priority
        Other reasons (OFF_DUTY, NO_ROUTE, NO_CAPABLE) are counted as they are. The run is observed by wrapping the
        eligibility check, the decision step and the move step of the simulation; the plans are the same as without
        the analysis. Writes results/analysis/misses.csv and prints a table per priority.
moves   What do the moves do? Reads plan.json and repositions.json of a repositioning run (no re-run):
            moves per day and per hour of the day, trip times, the zones moved to,
            for every move the responder's next trip: an assignment from the anchor (used), another move, or nothing,
            the waiting time from arrival at the anchor until that assignment, and the priorities of those incidents,
            driving time per assignment, compared with a reference run (for example the baseline).
        Writes results/analysis/moves.txt and prints it.
"""
from __future__ import annotations

import argparse
import csv
import statistics
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Optional, Sequence

from ers.belief_model import BeliefModel
from ers.config import Config, load_config
from ers.loading import load_scenario
from ers.plan_io import load_plan_json
from ers.zones import make_zones
from experiments.evaluate_days import days_of_split

PRIORITIES = ("Critical", "High", "Medium", "Low")
CATEGORIES = ("free_but_far", "busy_moving", "busy_lower", "busy_same_or_higher", "OFF_DUTY", "NO_ROUTE", "NO_CAPABLE")


# ---------------------------------------------------------------- misses
def classify(incident, responders, t: float, busy_with: dict[str, tuple[str, float, int]], can_be_covered,
             on_duty) -> str:
    """The category of an incident that no team can reach in time (see the module docstring).

    busy_with: responder id to ("job", until, rank of its incident) or ("move", until, -1)."""
    skilled = [r for r in responders if r.capabilities & incident.capabilities and on_duty(r.shifts, t)]
    free = [r for r in skilled if r.free_at <= t]
    if can_be_covered(incident, free):
        return "free_but_far"
    busy = [busy_with.get(r.id) for r in skilled if r.free_at > t]
    busy = [b for b in busy if b is not None and b[1] > t]
    if any(kind == "move" for kind, _, _ in busy):
        return "busy_moving"
    if any(kind == "job" and rank > incident.rank for kind, _, rank in busy):
        return "busy_lower"
    return "busy_same_or_higher"


def misses_of_day(day_dir: Path, config: Config) -> tuple[Counter, list[dict[str, Any]]]:
    """Re-run one day while observing. Returns the counts per (priority, category), and the plan entries of the run
    (the same plan as without observing)."""
    import ers.planner as planner
    import ers.simulation as simulation
    from ers.eligibility import DEADLINE, build_options, can_be_covered
    from ers.pipeline import plan_scenario
    from ers.plan_io import plan_entries
    from ers.shifts import on_duty

    counts: Counter = Counter()
    busy_with: dict[str, tuple[str, float, int]] = {}
    seen: set[str] = set()
    original_apply, original_moves = simulation.apply_decision, simulation.plan_moves

    def observed_build_options(t, incident, responders, oracle, cfg):
        options, reason = build_options(t, incident, responders, oracle, cfg)
        if not options and incident.id not in seen:     # unhandled now, for good
            seen.add(incident.id)
            category = classify(incident, responders, t, busy_with, can_be_covered, on_duty) if reason == DEADLINE else reason
            counts[(incident.priority, category)] += 1
        return options, reason

    def observed_apply(t, decision, records, responders, result):
        original_apply(t, decision, records, responders, result)
        for incident_id, option in decision.chosen.items():
            if option.start <= t:                      # started now: its members are busy with this incident
                for member in option.members:
                    busy_with[member] = ("job", responders[member].free_at, records[incident_id].incident.rank)

    def observed_moves(t, responders, *args):
        moves = original_moves(t, responders, *args)
        for move in moves:
            busy_with[move.responder_id] = ("move", move.arrival, -1)
        return moves

    planner.build_options, simulation.apply_decision, simulation.plan_moves = (
        observed_build_options, observed_apply, observed_moves)
    try:
        outcome = plan_scenario(load_scenario(day_dir), config)
    finally:
        planner.build_options, simulation.apply_decision, simulation.plan_moves = (
            build_options, original_apply, original_moves)
    return counts, plan_entries(outcome.result.started)


def command_misses(args: argparse.Namespace) -> int:
    days = days_of_split(Path(args.days_root), args.split)
    runs = {"no_reposition": load_config(None, ["reposition=off"]), "reposition": load_config(args.config, [])}
    out = Path(args.results_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    totals: dict[str, Counter] = {}
    for label, config in runs.items():
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            per_day = [counts for counts, _ in pool.map(misses_of_day, [Path(args.days_root) / d for d in days],
                                                         [config] * len(days))]
        totals[label] = sum(per_day, Counter())
        for day, counts in zip(days, per_day):
            for (priority, category), n in sorted(counts.items()):
                rows.append({"run": label, "day": day, "priority": priority, "category": category, "count": n})
    with (out / "misses.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["run", "day", "priority", "category", "count"], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    lines = [f"Missed incidents over {len(days)} {args.split} days of {args.days_root}, per category "
             f"(no_reposition -> reposition)", ""]
    lines.append(f"{'category':<22}" + "".join(f"{p:>16}" for p in PRIORITIES))
    for category in CATEGORIES:
        cells = [f"{totals['no_reposition'][(p, category)]:>6} -> {totals['reposition'][(p, category)]:<5}" for p in PRIORITIES]
        lines.append(f"{category:<22}" + "".join(f"{c:>16}" for c in cells))
    text = "\n".join(lines)
    print(text)
    (out / "misses.txt").write_text(text + "\n", encoding="utf-8")
    return 0


# ---------------------------------------------------------------- moves
def travel(path: Sequence[str], beliefs: BeliefModel) -> float:
    return sum(beliefs.edge_time(hop) for hop in zip(path, path[1:]))


def next_trips(moves: list[dict[str, Any]], jobs: list[dict[str, Any]]) -> list[Optional[dict[str, Any]]]:
    """For every move (in the given order), the responder's next trip after it: the next move or plan entry with a
    later time, or None. Moves and entries are dicts with responder_id and time; entries also have incident_id."""
    trips: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for trip in [*moves, *jobs]:
        trips[trip["responder_id"]].append(trip)
    for responder in trips:
        trips[responder].sort(key=lambda trip: trip["time"])
    result = []
    for move in moves:
        later = [trip for trip in trips[move["responder_id"]] if trip["time"] > move["time"]]
        result.append(later[0] if later else None)
    return result


def command_moves(args: argparse.Namespace) -> int:
    run, reference = Path(args.run), Path(args.reference)
    days = sorted((p.name for p in run.iterdir() if (p / "repositions.json").is_file()), key=lambda n: int(n[8:]))
    config = Config()
    moves_per_hour: Counter = Counter()
    trip_times, waits, zones_to = [], [], Counter()
    outcome: Counter = Counter()
    used_priority: Counter = Counter()
    driving = {"run": [], "reference": []}
    total_moves = 0
    for day in days:
        scenario = load_scenario(Path(args.days_root) / day)
        beliefs = BeliefModel(scenario.without_incidents(), config)
        zones = make_zones(scenario.nodes, 4)
        priority = {i.id: i.priority for i in scenario.incidents}
        moves = load_plan_json(run / day / "repositions.json")
        jobs = load_plan_json(run / day / "plan.json")
        total_moves += len(moves)
        for move, nxt in zip(moves, next_trips(moves, jobs)):
            duration = travel(move["path"], beliefs)
            trip_times.append(duration)
            moves_per_hour[int(move["time"] // 3600)] += 1
            zones_to[zones.zone_of(move["path"][-1])] += 1
            if nxt is None:
                outcome["nothing after it"] += 1
            elif "incident_id" not in nxt:
                outcome["another move next"] += 1
            else:
                outcome["used: next trip is an assignment"] += 1
                waits.append(nxt["time"] - (move["time"] + duration))
                used_priority[priority[nxt["incident_id"]]] += 1
        driving["run"] += [travel(j["path"], beliefs) for j in jobs]
        reference_jobs = load_plan_json(reference / day / "plan.json")
        driving["reference"] += [travel(j["path"], beliefs) for j in reference_jobs]

    n = len(days)
    lines = [f"Moves of {run} over {n} days (reference: {reference})", "",
             f"moves per day: {total_moves / n:.1f}; trip time: mean {statistics.mean(trip_times):.0f} s, "
             f"median {statistics.median(trip_times):.0f} s; driving for moves per day: {sum(trip_times) / n / 3600:.1f} h",
             "moves per hour of the day (mean per day): "
             + ", ".join(f"{h}: {moves_per_hour[h] / n:.1f}" for h in sorted(moves_per_hour)),
             "moves per target zone (total): " + ", ".join(f"z{z}: {c}" for z, c in sorted(zones_to.items())), "",
             "what follows a move (share of all moves):"]
    lines += [f"  {name}: {count} ({100 * count / total_moves:.1f} %)" for name, count in outcome.most_common()]
    if waits:
        lines += [f"waiting at the anchor before that assignment: median {statistics.median(waits):.0f} s, "
                  f"mean {statistics.mean(waits):.0f} s",
                  "priority of those assignments: " + ", ".join(
                      f"{p} {used_priority[p]} ({100 * used_priority[p] / len(waits):.1f} %)" for p in PRIORITIES)]
    lines += ["", "driving time per assignment (plan.json entries): "
              f"run mean {statistics.mean(driving['run']):.1f} s over {len(driving['run'])} entries, "
              f"reference mean {statistics.mean(driving['reference']):.1f} s over {len(driving['reference'])} entries"]
    text = "\n".join(lines)
    print(text)
    out = Path(args.results_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "moves.txt").write_text(text + "\n", encoding="utf-8")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    import os
    parser = argparse.ArgumentParser(description="Analyses of what repositioning does")
    commands = parser.add_subparsers(dest="command", required=True)
    m = commands.add_parser("misses", help="why incidents miss their deadline, without and with repositioning")
    m.add_argument("days_root")
    m.add_argument("--split", default="evaluation", choices=("training", "validation", "evaluation"))
    m.add_argument("--config", default=None, help="configuration of the repositioning run (default: the default)")
    m.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    m.add_argument("--results-dir", default="results/analysis")
    v = commands.add_parser("moves", help="what the moves of a repositioning run do")
    v.add_argument("run", help="results/<label> of a run with repositions.json")
    v.add_argument("reference", help="results/<label> of a run on the same days to compare driving times with")
    v.add_argument("days_root", help="the days both runs played")
    v.add_argument("--results-dir", default="results/analysis")
    args = parser.parse_args(argv)
    try:
        return command_misses(args) if args.command == "misses" else command_moves(args)
    except (ValueError, FileNotFoundError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
