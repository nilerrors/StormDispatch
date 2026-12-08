"""Statistics of a run. All values are estimates under the belief model; times are in seconds.

Definitions
  handled                 incidents that appear in the plan
  unhandled               incidents - handled
  team arrival            the latest arrival of the incident's members: the moment work starts
  response time           team arrival - incident timestamp, averaged over handled incidents only
  deadlines met (%)       handled incidents with team arrival <= deadline (plus tolerance), over ALL incidents,
                          so an unhandled incident counts as missed
  handled late            handled incidents whose team arrives after their deadline
  relaxed routes          assignments (plan entries) whose path uses a road with P(Blocked) at least the base level
  served by a team        handled incidents with more than one member
  wait for teammates      per member: team arrival - own arrival, summed over all plan entries (idle time on scene)
  release delay           release time - timestamp, averaged over all incidents: how late the simulation saw them
                          (at most release_step)
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

from ers.belief_model import BeliefModel
from ers.config import Config
from ers.models import meets_deadline
from ers.reposition import Move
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
    team_incidents: int = 0                     # handled incidents with more than one member
    largest_team: int = 0
    teammate_wait_total: float = 0.0            # seconds members spend on scene waiting for the last member
    average_release_delay: float = 0.0          # seconds between an incident's timestamp and its release
    moves: int = 0                              # repositioning trips
    move_time_total: float = 0.0                # seconds of driving spent on repositioning trips


def mean_or_zero(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def team_arrivals(started: Sequence[StartedAssignment]) -> dict[str, float]:
    """Incident id to its team arrival: the latest arrival of its members."""
    arrivals: dict[str, float] = {}
    for a in started:
        arrivals[a.incident_id] = max(arrivals.get(a.incident_id, a.arrival), a.arrival)
    return arrivals


def team_sizes(started: Sequence[StartedAssignment]) -> dict[str, int]:
    sizes: dict[str, int] = {}
    for a in started:
        sizes[a.incident_id] = sizes.get(a.incident_id, 0) + 1
    return sizes


def uses_relaxed_road(path: Sequence[str], beliefs: BeliefModel, config: Config) -> bool:
    base_level = config.threshold_levels[0]
    return any(beliefs.p_blocked(hop) >= base_level for hop in zip(path, path[1:]))


def compute_statistics(started: Sequence[StartedAssignment], records: dict[str, IncidentRecord],
                       beliefs: BeliefModel, config: Config, moves: Sequence[Move] = ()) -> Statistics:
    total = len(records)
    arrivals = team_arrivals(started)
    sizes = team_sizes(started)
    handled = len(arrivals)
    response_times = [arrival - records[iid].incident.timestamp for iid, arrival in arrivals.items()]
    met = sum(1 for iid, arrival in arrivals.items()
              if meets_deadline(arrival, records[iid].incident.deadline, config.deadline_tolerance))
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
        team_incidents=sum(1 for size in sizes.values() if size > 1),
        largest_team=max(sizes.values(), default=0),
        teammate_wait_total=sum(arrivals[a.incident_id] - a.arrival for a in started),
        average_release_delay=mean_or_zero([r.released_at - r.incident.timestamp for r in records.values()
                                            if r.released_at is not None]),
        moves=len(moves),
        move_time_total=sum(m.arrival - m.start for m in moves),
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
            f"wait_tiebreak_latest_deadline={str(config.wait_tiebreak_latest_deadline).lower()}, "
            f"allow_teams={str(config.allow_teams).lower()}, max_team_options={config.max_team_options}, "
            f"release_step={config.release_step:g}, day_end={config.day_end:g}"
            + (f", reposition={config.reposition}, critical_weight={config.critical_weight:g}, "
               f"min_move_gain={config.min_move_gain:g}, max_move_time={config.max_move_time:g}"
               if config.reposition != "off" else ""))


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
    lines.append(f"* Incidents served by a team: {stats.team_incidents} (largest team: {stats.largest_team})")
    lines.append(f"* Total wait for teammates on scene: {stats.teammate_wait_total:.1f} s")
    lines.append(f"* Average release delay: {stats.average_release_delay:.1f} s (release_step {config.release_step:g} s)")
    if config.reposition != "off":
        lines.append(f"* Repositioning moves: {stats.moves} (total driving {stats.move_time_total:.1f} s)")
    if stats.unhandled_by_reason:
        reasons = ", ".join(f"{name}: {count}" for name, count in sorted(stats.unhandled_by_reason.items()))
        lines.append(f"* Unhandled reasons: {reasons}")
    lines.append(f"Parameters: {parameter_text(config)}")
    return "\n".join(lines) + "\n"


def write_statistics(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")

