"""Independent plan validator.

It re-derives everything from plan.json and the scenario. It shares only data loading, the data
classes, the deadline rule and the belief model (road costs and blocking probabilities) with the
planner. It does NOT use route search, eligibility, allocation, the event loop or the statistics
module: travel times are recomputed edge by edge from the road costs of the plan's own paths.

Codes
  V01 schema   V02 unknown id   V03 same responder twice on one incident
  V04 the members of an incident do not cover all its required skills   V05 empty path or unknown node
  V06 hop is no road   V07 path start   V08 path end   V09 start before incident timestamp
  V10 start before responder is free (free = team arrival of its previous incident + duration)
  V11 road at or above the highest exclusion level
  V12 late arrival (hard mode)   V13 statistics.txt disagrees with the recomputation
  V14 a job does not fit inside one shift of the responder (departure until team arrival + duration)
  V15 repositions.json: not a list, malformed entry, unknown responder, or a path of fewer than two nodes

Repositioning moves (repositions.json, optional) are trips without an incident. They are replayed together with the
plan entries, in time order per responder: a move must start where the responder is (V07) and when it is free (V10),
use existing roads (V05, V06, V11) and fit inside one shift (V14). The responder is then at the move's last node,
and free from the move's arrival.

Teams: the entries that share an incident_id form its team. Work starts when the last member arrives, so the
incident's arrival is the latest member arrival. Replay is done in two passes: pass 1 checks every entry's path
and recomputes its arrival (this needs only the responder's position, not its free time); pass 2 then knows every
team arrival and checks that each responder is free before it leaves (V10).
  W01 node visited twice   W02 relaxed route   W03 late arrival (soft mode)
All time comparisons use config.deadline_tolerance.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence

from ers.belief_model import BeliefModel
from ers.config import Config, load_config
from ers.loading import load_scenario
from ers.models import Incident, Responder, Scenario, meets_deadline
from ers.shifts import ALWAYS_ON_DUTY, Shifts, fits_in_shift

REQUIRED_KEYS = {"responder_id", "incident_id", "path", "time"}
MOVE_KEYS = {"responder_id", "path", "time"}


@dataclass(frozen=True)
class Finding:
    code: str
    message: str


@dataclass(frozen=True)
class RiskEntry:
    incident_id: str
    responder_id: str
    passable_probability: float
    flagged_evidence_roads: tuple[tuple[str, str, float], ...]   # roads with reports and P(Blocked) above the risk threshold
    prior_road_count: int                                        # roads without reports on the path
    prior_passable: float                                        # product of (1 - P(Blocked)) over those roads


@dataclass
class Recomputed:
    handled: int = 0
    responders_used: int = 0
    average_response_time: Optional[float] = None
    deadlines_met_percent: float = 100.0
    unhandled: int = 0
    handled_late: int = 0
    relaxed: int = 0


@dataclass
class ValidationReport:
    errors: list[Finding] = field(default_factory=list)
    warnings: list[Finding] = field(default_factory=list)
    risks: list[RiskEntry] = field(default_factory=list)
    arrivals: dict[str, float] = field(default_factory=dict)      # incident id to recomputed arrival time
    move_arrivals: dict[int, float] = field(default_factory=dict) # repositions.json index to recomputed arrival
    recomputed: Recomputed = field(default_factory=Recomputed)

    @property
    def ok(self) -> bool:
        return not self.errors

    def error(self, code: str, message: str) -> None:
        self.errors.append(Finding(code, message))

    def warn(self, code: str, message: str) -> None:
        self.warnings.append(Finding(code, message))

    def codes(self) -> set[str]:
        return {finding.code for finding in self.errors}

    def format_lines(self) -> list[str]:
        lines = ["Validation: OK" if self.ok else f"Validation: {len(self.errors)} error(s)"]
        lines += [f"  error {f.code}: {f.message}" for f in self.errors]
        lines.append(f"  warnings: {len(self.warnings)}")
        lines += [f"  warning {f.code}: {f.message}" for f in self.warnings]
        if self.risks:
            lowest = min(self.risks, key=risk_order)
            lines.append(f"  risk: lowest passable probability {lowest.passable_probability:.3f} "
                         f"({lowest.responder_id} to {lowest.incident_id}); "
                         f"{sum(1 for r in self.risks if r.flagged_evidence_roads)} path(s) use a flagged road with reports")
        return lines


def risk_order(entry: RiskEntry) -> float:
    return entry.passable_probability


# ---------------------------------------------------------------- one entry
def schema_problem(entry: Any) -> Optional[str]:
    if not isinstance(entry, dict):
        return "entry is not an object"
    if set(entry) != REQUIRED_KEYS:
        return f"keys must be exactly {sorted(REQUIRED_KEYS)}, got {sorted(entry)}"
    if not isinstance(entry["responder_id"], str) or not isinstance(entry["incident_id"], str):
        return "responder_id and incident_id must be text"
    path = entry["path"]
    if not isinstance(path, list) or not all(isinstance(node, str) for node in path):
        return "path must be a list of node ids"
    time = entry["time"]
    if isinstance(time, bool) or not isinstance(time, (int, float)) or not math.isfinite(time) or time < 0:
        return "time must be a finite number >= 0"
    return None


def path_shape_problems(path: Sequence[str], scenario: Scenario) -> tuple[Optional[str], Optional[str]]:
    """(V05 message, V06 message) for a path; at most one of them is set."""
    if not path:
        return "path is empty", None
    unknown = [node for node in path if node not in scenario.nodes]
    if unknown:
        return f"unknown node(s) {unknown}", None
    missing = [hop for hop in zip(path, path[1:]) if hop not in scenario.roads]
    if missing:
        return None, f"no road for hop(s) {missing}"
    return None, None


def risk_entry(entry: dict[str, Any], beliefs: BeliefModel, config: Config) -> RiskEntry:
    hops = list(zip(entry["path"], entry["path"][1:]))
    flagged = tuple((a, b, beliefs.p_blocked((a, b))) for a, b in hops
                    if beliefs.has_reports((a, b)) and beliefs.p_blocked((a, b)) > config.risk_flag_threshold)
    prior_hops = [hop for hop in hops if not beliefs.has_reports(hop)]
    prior_passable = 1.0
    for hop in prior_hops:
        prior_passable *= 1.0 - beliefs.p_blocked(hop)
    everything = 1.0
    for hop in hops:
        everything *= 1.0 - beliefs.p_blocked(hop)
    return RiskEntry(entry["incident_id"], entry["responder_id"], everything, flagged, len(prior_hops), prior_passable)


def check_travel(entry: dict[str, Any], incident: Incident, beliefs: BeliefModel, config: Config,
                 report: ValidationReport) -> Optional[float]:
    """Recompute the arrival edge by edge and check road exclusion and the deadline. Returns the arrival."""
    travel = 0.0
    relaxed = False
    for hop in zip(entry["path"], entry["path"][1:]):
        travel += beliefs.edge_time(hop)
        if beliefs.p_blocked(hop) >= config.threshold_levels[-1]:
            report.error("V11", f"{entry['responder_id']} to {incident.id}: road {hop[0]} to {hop[1]} has P(Blocked) "
                                f"{beliefs.p_blocked(hop):.3f}, at or above the highest level {config.threshold_levels[-1]}")
        if beliefs.p_blocked(hop) >= config.threshold_levels[0]:
            relaxed = True
    arrival = entry["time"] + travel
    if relaxed:
        report.recomputed.relaxed += 1
        report.warn("W02", f"{incident.id}: relaxed route (a road with P(Blocked) at least {config.threshold_levels[0]})")
    if len(set(entry["path"])) < len(entry["path"]):
        report.warn("W01", f"{incident.id}: path visits a node twice")
    if not meets_deadline(arrival, incident.deadline, config.deadline_tolerance):
        message = f"{incident.id}: arrival {arrival:.3f} is after the deadline {incident.deadline}"
        if config.deadline_mode == "hard":
            report.error("V12", message)
        else:
            report.warn("W03", message)
    report.risks.append(risk_entry(entry, beliefs, config))
    return arrival


def check_entry(entry: dict[str, Any], responder: Responder, incident: Incident, position: str,
                scenario: Scenario, beliefs: BeliefModel, config: Config,
                report: ValidationReport) -> Optional[float]:
    """Everything about one entry except the free time (V10, checked in pass 2). Returns its own arrival."""
    tolerance = config.deadline_tolerance
    label = f"{responder.id} to {incident.id}"
    if entry["time"] < incident.timestamp - tolerance:
        report.error("V09", f"{label}: start {entry['time']} is before the incident appears at {incident.timestamp}")
    path = entry["path"]
    unknown_message, hop_message = path_shape_problems(path, scenario)
    if unknown_message:
        report.error("V05", f"{label}: {unknown_message}")
    if hop_message:
        report.error("V06", f"{label}: {hop_message}")
    if path and path[0] != position:
        report.error("V07", f"{label}: path starts at {path[0]} but {responder.id} is at {position}")
    if path and path[-1] != incident.location:
        report.error("V08", f"{label}: path ends at {path[-1]} but the incident is at {incident.location}")
    if unknown_message or hop_message:
        return None
    return check_travel(entry, incident, beliefs, config, report)


# ---------------------------------------------------------------- the whole plan
def entry_order(item: tuple[int, dict[str, Any]]) -> tuple[float, int]:
    return (item[1]["time"], item[0])


def timeline(items: list[tuple[int, dict[str, Any]]],
             moves: list[tuple[int, dict[str, Any]]]) -> list[tuple[str, int, dict[str, Any]]]:
    """Plan entries ("job") and moves ("move") of one responder in time order."""
    events = [(entry["time"], 0, index, "job", entry) for index, entry in items]
    events += [(move["time"], 1, index, "move", move) for index, move in moves]
    return [(kind, index, entry) for _, _, index, kind, entry in sorted(events, key=lambda e: e[:3])]


def check_move(index: int, move: dict[str, Any], responder: Responder, position: str, scenario: Scenario,
               beliefs: BeliefModel, config: Config, report: ValidationReport) -> Optional[float]:
    """Path checks of one move (V05, V06, V07, V11). Returns its arrival."""
    label = f"{responder.id} move {index}"
    path = move["path"]
    unknown_message, hop_message = path_shape_problems(path, scenario)
    if unknown_message:
        report.error("V05", f"{label}: {unknown_message}")
    if hop_message:
        report.error("V06", f"{label}: {hop_message}")
    if path and path[0] != position:
        report.error("V07", f"{label}: path starts at {path[0]} but {responder.id} is at {position}")
    if unknown_message or hop_message:
        return None
    travel = 0.0
    for hop in zip(path, path[1:]):
        travel += beliefs.edge_time(hop)
        if beliefs.p_blocked(hop) >= config.threshold_levels[-1]:
            report.error("V11", f"{label}: road {hop[0]} to {hop[1]} has P(Blocked) {beliefs.p_blocked(hop):.3f}")
    return move["time"] + travel


def replay_paths(responder: Responder, items: list[tuple[int, dict[str, Any]]], moves: list[tuple[int, dict[str, Any]]],
                 incidents: dict[str, Incident], scenario: Scenario, beliefs: BeliefModel, config: Config,
                 report: ValidationReport) -> None:
    """Pass 1: check every entry and move of one responder except its free time; keep the latest arrival per
    incident and the arrival of every move."""
    position: str = responder.start_location
    for kind, index, entry in timeline(items, moves):
        if kind == "move":
            arrival = check_move(index, entry, responder, position, scenario, beliefs, config, report)
            if arrival is not None:
                report.move_arrivals[index] = arrival
            position = entry["path"][-1] if entry["path"] else position
            continue
        incident = incidents[entry["incident_id"]]
        arrival = check_entry(entry, responder, incident, position, scenario, beliefs, config, report)
        if arrival is not None:
            report.arrivals[incident.id] = max(report.arrivals.get(incident.id, arrival), arrival)
        position = incident.location


def replay_free_times(responder: Responder, items: list[tuple[int, dict[str, Any]]],
                      moves: list[tuple[int, dict[str, Any]]], incidents: dict[str, Incident],
                      shifts: Shifts, config: Config, report: ValidationReport) -> None:
    """Pass 2: a responder may only leave once its previous trip is over: the work of its previous incident (team
    arrival + duration) or its previous move (arrival) (V10). Every job and every move must fit inside one shift (V14)."""
    free: float = responder.time_until_available
    for kind, index, entry in timeline(items, moves):
        label = f"{responder.id} move {index}" if kind == "move" else f"{responder.id} to {entry['incident_id']}"
        if entry["time"] < free - config.deadline_tolerance:
            report.error("V10", f"{label}: start {entry['time']} is before the responder is free at {free:.3f}")
        if kind == "move":
            arrival = report.move_arrivals.get(index)
            if arrival is not None and not fits_in_shift(shifts, entry["time"], arrival, config.deadline_tolerance):
                report.error("V14", f"{label}: the move from {entry['time']} to {arrival:.3f} does not fit inside one shift")
            free = arrival if arrival is not None else entry["time"]
            continue
        incident = incidents[entry["incident_id"]]
        team_arrival = report.arrivals.get(incident.id)
        if team_arrival is not None:
            done = team_arrival + incident.duration
            if not fits_in_shift(shifts, entry["time"], done, config.deadline_tolerance):
                report.error("V14", f"{label}: the job from {entry['time']} to {done:.3f} does not fit inside one shift")
        free = team_arrival + incident.duration if team_arrival is not None else entry["time"]


def usable_moves(moves_json: Any, scenario: Scenario, report: ValidationReport) -> list[tuple[int, dict[str, Any]]]:
    """Moves from repositions.json that pass the schema (V15)."""
    if moves_json is None:
        return []
    if not isinstance(moves_json, list):
        report.error("V15", "repositions must be a list of entries")
        return []
    responder_ids = {responder.id for responder in scenario.responders}
    usable = []
    for index, move in enumerate(moves_json):
        if not isinstance(move, dict) or set(move) != MOVE_KEYS:
            report.error("V15", f"move {index}: keys must be exactly {sorted(MOVE_KEYS)}")
            continue
        path, time = move["path"], move["time"]
        if (move["responder_id"] not in responder_ids or not isinstance(path, list) or len(path) < 2
                or not all(isinstance(node, str) for node in path) or isinstance(time, bool)
                or not isinstance(time, (int, float)) or not math.isfinite(time) or time < 0):
            report.error("V15", f"move {index}: unknown responder, a path of fewer than two nodes, or a bad time")
            continue
        usable.append((index, move))
    return usable


def check_team_skills(usable: list[tuple[int, dict[str, Any]]], incidents: dict[str, Incident],
                      responders: dict[str, Responder], report: ValidationReport) -> None:
    """V04: the members of each incident together must have every required skill."""
    skills: dict[str, frozenset[str]] = {}
    for _, entry in usable:
        iid = entry["incident_id"]
        skills[iid] = skills.get(iid, frozenset()) | responders[entry["responder_id"]].capabilities
    for iid, covered in skills.items():
        missing = incidents[iid].capabilities - covered
        if missing:
            report.error("V04", f"{iid}: the team lacks the capabilities {sorted(missing)}")


def usable_entries(plan_json: Any, scenario: Scenario, report: ValidationReport) -> list[tuple[int, dict[str, Any]]]:
    """Entries that pass the schema and name a known responder and incident."""
    if not isinstance(plan_json, list):
        report.error("V01", "plan must be a list of entries")
        return []
    responder_ids = {responder.id for responder in scenario.responders}
    incident_ids = {incident.id for incident in scenario.incidents}
    usable: list[tuple[int, dict[str, Any]]] = []
    seen: set[tuple[str, str]] = set()
    for index, entry in enumerate(plan_json):
        problem = schema_problem(entry)
        if problem:
            report.error("V01", f"entry {index}: {problem}")
        elif entry["responder_id"] not in responder_ids or entry["incident_id"] not in incident_ids:
            report.error("V02", f"entry {index}: unknown responder {entry['responder_id']} or incident {entry['incident_id']}")
        else:
            pair = (entry["incident_id"], entry["responder_id"])
            if pair in seen:
                report.error("V03", f"{entry['responder_id']} appears more than once on incident {entry['incident_id']}")
            seen.add(pair)
            usable.append((index, entry))
    return usable


def recompute_statistics(usable: list[tuple[int, dict[str, Any]]], incidents: dict[str, Incident],
                         config: Config, report: ValidationReport) -> None:
    handled_ids = {entry["incident_id"] for _, entry in usable}
    total = len(incidents)
    times = [report.arrivals[i] - incidents[i].timestamp for i in handled_ids if i in report.arrivals]
    met = sum(1 for i in handled_ids if i in report.arrivals
              and meets_deadline(report.arrivals[i], incidents[i].deadline, config.deadline_tolerance))
    rec = report.recomputed
    rec.handled = len(handled_ids)
    rec.responders_used = len({entry["responder_id"] for _, entry in usable})
    rec.average_response_time = (sum(times) / len(times)) if times else None
    rec.deadlines_met_percent = (100.0 * met / total) if total else 100.0
    rec.unhandled = total - rec.handled
    rec.handled_late = len([i for i in handled_ids if i in report.arrivals]) - met


STATISTICS_PATTERNS = {
    "handled": r"\*\s*(\d+)\s+incidents handled",
    "responders_used": r"\*\s*(\d+)\s+responders used",
    "average_response_time": r"Average response time\s*:\s*([0-9.]+|n/a)",
    "deadlines_met_percent": r"Deadlines met\s*:\s*([0-9.]+)\s*%",
    "unhandled": r"Incidents unhandled\s*:\s*(\d+)",
    "handled_late": r"Handled late\s*:\s*(\d+)",
    "relaxed": r"Assignments on relaxed routes\s*:\s*(\d+)",
}
DECIMAL_FIELDS = ("average_response_time", "deadlines_met_percent")
REQUIRED_STATISTICS = ("handled", "responders_used", "average_response_time", "deadlines_met_percent")


def parse_statistics(text: str) -> dict[str, str]:
    found: dict[str, str] = {}
    for name, pattern in STATISTICS_PATTERNS.items():
        match = re.search(pattern, text)
        if match:
            found[name] = match.group(1)
    return found


def statistics_match(name: str, written: str, expected: Any) -> bool:
    if name == "average_response_time":
        if expected is None:
            return written == "n/a"
        return written != "n/a" and abs(float(written) - expected) <= 0.051
    if name in DECIMAL_FIELDS:
        return abs(float(written) - expected) <= 0.051
    return int(written) == expected


def compare_statistics(text: str, report: ValidationReport) -> None:
    found = parse_statistics(text)
    for name in REQUIRED_STATISTICS:
        if name not in found:
            report.error("V13", f"statistics.txt has no line for {name}")
    for name, written in found.items():
        expected = getattr(report.recomputed, name)
        if not statistics_match(name, written, expected):
            report.error("V13", f"statistics.txt says {name} = {written} but the plan gives {expected}")


def validate(scenario: Scenario, beliefs: BeliefModel, plan_json: Any, statistics_text: Optional[str],
             config: Config, moves_json: Any = None) -> ValidationReport:
    """Check plan.json (and repositions.json when given) against the scenario."""
    report = ValidationReport()
    usable = usable_entries(plan_json, scenario, report)
    moves = usable_moves(moves_json, scenario, report)
    incidents = {incident.id: incident for incident in scenario.incidents}
    responders = {responder.id: responder for responder in scenario.responders}
    by_responder: dict[str, list[tuple[int, dict[str, Any]]]] = {}
    moves_of: dict[str, list[tuple[int, dict[str, Any]]]] = {}
    for index, entry in usable:
        by_responder.setdefault(entry["responder_id"], []).append((index, entry))
    for index, move in moves:
        moves_of.setdefault(move["responder_id"], []).append((index, move))
    for responder_id in sorted(set(by_responder) | set(moves_of)):
        replay_paths(responders[responder_id], by_responder.get(responder_id, []), moves_of.get(responder_id, []),
                     incidents, scenario, beliefs, config, report)
    for responder_id in sorted(set(by_responder) | set(moves_of)):
        replay_free_times(responders[responder_id], by_responder.get(responder_id, []), moves_of.get(responder_id, []),
                          incidents, scenario.shifts.get(responder_id, ALWAYS_ON_DUTY), config, report)
    check_team_skills(usable, incidents, responders, report)
    recompute_statistics(usable, incidents, config, report)
    if statistics_text is not None:
        compare_statistics(statistics_text, report)
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Validate a plan.json against a scenario")
    parser.add_argument("scenario_dir")
    parser.add_argument("plan")
    parser.add_argument("--stats", default=None, help="statistics.txt to compare with the recomputation")
    parser.add_argument("--moves", default=None, help="repositions.json, when the plan was made with repositioning")
    parser.add_argument("--config", default=None)
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config, args.overrides)
        scenario = load_scenario(args.scenario_dir)
        with open(args.plan, encoding="utf-8") as handle:
            plan_json = json.load(handle)
        statistics_text = Path(args.stats).read_text(encoding="utf-8") if args.stats else None
        moves_json = json.loads(Path(args.moves).read_text(encoding="utf-8")) if args.moves else None
    except (ValueError, OSError) as error:   # json.JSONDecodeError is a ValueError
        print(f"Error: {error}", file=sys.stderr)
        return 1
    report = validate(scenario, BeliefModel(scenario, config), plan_json, statistics_text, config, moves_json)
    print("\n".join(report.format_lines()))
    return 0 if report.ok else 1


if __name__ == "__main__":
    sys.exit(main())

