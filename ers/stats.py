"""Statistics of a run. All values are estimates under the belief model; times are in seconds.

Definitions
  handled                 incidents that appear in the plan
  unhandled               incidents - handled
  response time           arrival - incident timestamp, averaged over handled incidents only
  deadlines met (%)       handled incidents with arrival <= deadline (plus tolerance), over ALL incidents,
                          so an unhandled incident counts as missed
  handled late            handled incidents that arrive after their deadline
  relaxed routes          assignments whose path uses a road with P(Blocked) at least the base level
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

from ers.belief_model import BeliefModel
from ers.config import Config
from ers.models import meets_deadline
from ers.state import IncidentRecord, StartedAssignment


@dataclass(frozen=True)
class Statistics:
    total: int
    handled: int
    unhandled: int
    responders_used: int
    average_response_time: Optional[float]      # None when nothing was handled
    deadlines_met: int
    handled_late: int
    deadlines_met_percent: float
    relaxed_assignments: int
    unhandled_by_reason: dict[str, int]


def uses_relaxed_road(path: Sequence[str], beliefs: BeliefModel, config: Config) -> bool:
    base_level = config.threshold_levels[0]
    return any(beliefs.p_blocked(hop) >= base_level for hop in zip(path, path[1:]))


def compute_statistics(started: Sequence[StartedAssignment], records: dict[str, IncidentRecord],
                       beliefs: BeliefModel, config: Config) -> Statistics:
    total = len(records)
    handled = len(started)
    response_times = [a.arrival - records[a.incident_id].incident.timestamp for a in started]
    met = sum(1 for a in started
              if meets_deadline(a.arrival, records[a.incident_id].incident.deadline, config.deadline_tolerance))
    reasons: dict[str, int] = {}
    for record in records.values():
        if record.unhandled_reason is not None:
            reasons[record.unhandled_reason] = reasons.get(record.unhandled_reason, 0) + 1
    return Statistics(
        total=total,
        handled=handled,
        unhandled=total - handled,
        responders_used=len({a.responder_id for a in started}),
        average_response_time=(sum(response_times) / len(response_times)) if response_times else None,
        deadlines_met=met,
        handled_late=handled - met,
        deadlines_met_percent=(100.0 * met / total) if total else 100.0,
        relaxed_assignments=sum(1 for a in started if uses_relaxed_road(a.path, beliefs, config)),
        unhandled_by_reason=reasons,
    )


def parameter_text(config: Config) -> str:
    """The parameters the estimates depend on, on one line."""
    levels = "/".join(str(level) for level in config.threshold_levels)
    status = "/".join(f"{name}:{value}" for name, value in config.status_multipliers.items())
    traffic = "/".join(f"{name}:{value}" for name, value in config.traffic_multipliers.items())
    return (f"deadline_mode={config.deadline_mode}, deadline_tolerance={config.deadline_tolerance}, "
            f"pricing_mode={config.pricing_mode}, relax_on_deadline={str(config.relax_on_deadline).lower()}, "
            f"threshold_levels={levels}, status_multipliers={status}, traffic_multipliers={traffic}, "
            f"objective_order={config.objective_order}, "
            f"wait_tiebreak_latest_deadline={str(config.wait_tiebreak_latest_deadline).lower()}")


def format_statistics(stats: Statistics, config: Config) -> str:
    average = "n/a" if stats.average_response_time is None else f"{stats.average_response_time:.1f} s"
    if config.deadline_mode == "hard":
        late = (f"* Handled late: {stats.handled_late} (by construction: in hard deadline mode a responder is "
                f"only assigned if its estimated arrival is within the deadline)")
    else:
        late = f"* Handled late: {stats.handled_late}"
    lines = [
        "System statistics:",
        "(All values are estimates under the belief model. Times are in seconds.)",
        f"* {stats.handled} incidents handled",
        f"* {stats.responders_used} responders used",
        f"* Average response time: {average}",
        f"* Deadlines met: {stats.deadlines_met_percent:.1f}%",
        f"* Incidents unhandled: {stats.unhandled}",
        late,
        f"* Assignments on relaxed routes: {stats.relaxed_assignments} "
        f"(a road with P(Blocked) at least {config.threshold_levels[0]} is used)",
    ]
    if stats.unhandled_by_reason:
        reasons = ", ".join(f"{name}: {count}" for name, count in sorted(stats.unhandled_by_reason.items()))
        lines.append(f"* Unhandled reasons: {reasons}")
    lines.append(f"Parameters: {parameter_text(config)}")
    return "\n".join(lines) + "\n"


def write_statistics(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")

