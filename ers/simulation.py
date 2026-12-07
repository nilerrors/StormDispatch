"""The event loop: advances time, reveals incidents, takes decisions, freezes started assignments.

Time jumps from event to event. A decision moment happens
  - when an incident becomes known (its timestamp), and
  - when a responder becomes free while incidents are still open.
Only assignments that have started are frozen. Assignments that start later are decided again
at the next moment. A team is frozen as a whole as soon as its first member leaves: the other members
are then committed to their (later) departures, and every member is free again when the work is done,
which is the last member's arrival plus the incident duration. The incident feed lives only in this module, and the planning scenario
that is passed in must not contain incidents, so planning code cannot see future incidents.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Optional, Sequence

from ers.config import Config
from ers.models import Incident, Scenario
from ers.planner import Decision, decide
from ers.routing import RouteOracle
from ers.shifts import ALWAYS_ON_DUTY, next_shift_start
from ers.state import IncidentRecord, IncidentState, ResponderState, StartedAssignment

OPEN_STATES = (IncidentState.PENDING, IncidentState.ASSIGNED_NOT_STARTED)


class IncidentFeed:
    """Holds every incident and hands them out only when their timestamp is reached."""

    def __init__(self, incidents: Sequence[Incident]) -> None:
        self._incidents = sorted(incidents, key=feed_order)
        self._next_index = 0

    def reveal_up_to(self, t: float) -> list[Incident]:
        """All not yet revealed incidents with timestamp <= t. Each incident is returned once."""
        revealed: list[Incident] = []
        while self._next_index < len(self._incidents) and self._incidents[self._next_index].timestamp <= t:
            revealed.append(self._incidents[self._next_index])
            self._next_index += 1
        return revealed

    def next_timestamp(self) -> Optional[float]:
        """Time of the next incident (not the incident itself). Only used to set the clock."""
        if self._next_index < len(self._incidents):
            return self._incidents[self._next_index].timestamp
        return None


def feed_order(incident: Incident) -> tuple[float, str]:
    return (incident.timestamp, incident.id)


@dataclass(frozen=True)
class Moment:
    """What happened at one decision moment (for tests and debugging)."""
    time: float
    open_ids: tuple[str, ...]
    chosen: dict[str, tuple[str, float]]    # incident id to (member ids joined with '+', first start)
    waiting: tuple[str, ...]
    unhandled: dict[str, str]
    responders: tuple[ResponderState, ...]  # the responder states the decision was based on
    mode: str                               # allocation mode: exact or staged
    visited: int                            # complete assignments the allocation tried


@dataclass
class SimulationResult:
    started: list[StartedAssignment] = field(default_factory=list)
    records: dict[str, IncidentRecord] = field(default_factory=dict)
    moments: list[Moment] = field(default_factory=list)


def initial_responder_states(planning_scenario: Scenario) -> dict[str, ResponderState]:
    return {
        responder.id: ResponderState(responder.id, responder.capabilities,
                                     responder.start_location, responder.time_until_available,
                                     planning_scenario.shifts.get(responder.id, ALWAYS_ON_DUTY))
        for responder in planning_scenario.responders
    }


def open_incidents(records: dict[str, IncidentRecord]) -> list[Incident]:
    return [record.incident for record in records.values() if record.state in OPEN_STATES]


def apply_decision(t: float, decision: Decision, records: dict[str, IncidentRecord],
                   responders: dict[str, ResponderState], result: SimulationResult) -> None:
    for incident_id, reason in decision.unhandled.items():
        records[incident_id].mark_unhandled(t, reason)
    for incident_id, option in decision.chosen.items():
        incident = records[incident_id].incident
        if option.start <= t:           # the first member leaves now: freeze the whole team
            records[incident_id].mark_started(option)
            work_done = option.arrival + incident.duration      # work starts when the last member arrives
            for leg in option.legs:
                result.started.append(StartedAssignment(leg.responder_id, incident_id, leg.start,
                                                        leg.arrival, leg.path, leg.level))
                responders[leg.responder_id] = replace(
                    responders[leg.responder_id], position=incident.location, free_at=work_done)
        else:
            records[incident_id].mark_provisional(option)
    for incident_id in decision.waiting:
        records[incident_id].mark_pending()


def next_clock(t: float, feed: IncidentFeed, records: dict[str, IncidentRecord],
               responders: dict[str, ResponderState]) -> Optional[float]:
    """The next decision moment, or None if there is none.

    Moments: the next incident timestamp and, while an incident is open, the next moment a responder becomes free
    or comes on duty (its next shift start): a waiting incident may be served then.
    """
    candidates: list[float] = []
    next_incident = feed.next_timestamp()
    if next_incident is not None:
        candidates.append(next_incident)
    if any(record.state in OPEN_STATES for record in records.values()):
        candidates += [state.free_at for state in responders.values() if state.free_at > t]
        for state in responders.values():
            shift_start = next_shift_start(state.shifts, t)
            if shift_start is not None:
                candidates.append(shift_start)
    return min(candidates) if candidates else None


def run_simulation(incidents: Sequence[Incident], planning_scenario: Scenario, oracle: RouteOracle,
                   config: Config) -> SimulationResult:
    if planning_scenario.incidents:
        raise ValueError("the planning scenario must not contain incidents; use scenario.without_incidents()")
    feed = IncidentFeed(incidents)
    responders = initial_responder_states(planning_scenario)
    result = SimulationResult()
    t = feed.next_timestamp()
    while t is not None:
        for incident in feed.reveal_up_to(t):
            result.records[incident.id] = IncidentRecord(incident)
        open_list = open_incidents(result.records)
        if open_list:
            decision = decide(t, open_list, list(responders.values()), oracle, config)
            result.moments.append(Moment(
                t, tuple(sorted(i.id for i in open_list)),
                {iid: (opt.label, opt.start) for iid, opt in decision.chosen.items()},
                decision.waiting, dict(decision.unhandled), tuple(responders.values()),
                decision.mode, decision.visited))
            apply_decision(t, decision, result.records, responders, result)
        t = next_clock(t, feed, result.records, responders)
    still_open = [iid for iid, record in result.records.items() if record.state in OPEN_STATES]
    if still_open:
        raise RuntimeError(f"simulation ended with open incidents {still_open}; this is a bug")
    return result

