"""The event loop: advances time, releases incidents, takes decisions, freezes started assignments.

The simulation does not know when the next incident comes. It asks the incident source (ers/releases.py) for new
incidents at every decision moment. A decision moment happens
  - every config.release_step seconds (a tick: 0, step, 2 step, ...) up to config.day_end, and,
    while incidents are open,
  - when a responder becomes free, and
  - when a responder's shift starts.
So an incident is released at most release_step seconds after its timestamp; its record keeps the release time.
After day_end the loop only continues while incidents are open. Only assignments that have started are frozen. Assignments that start later are decided again
at the next moment. A team is frozen as a whole as soon as its first member leaves: the other members
are then committed to their (later) departures, and every member is free again when the work is done,
which is the last member's arrival plus the incident duration. The incident source lives only in this module, and the planning
scenario that is passed in must not contain incidents, so planning code cannot see future incidents.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Optional, Sequence

from ers.config import Config
from ers.models import Incident, Scenario
from ers.planner import Decision, decide
from ers.releases import CsvReplay, IncidentSource
from ers.reposition import DemandFunction, Move, plan_moves
from ers.routing import RouteOracle
from ers.shifts import ALWAYS_ON_DUTY, next_shift_start
from ers.state import IncidentRecord, IncidentState, ResponderState, StartedAssignment
from ers.zones import Zones

OPEN_STATES = (IncidentState.PENDING, IncidentState.ASSIGNED_NOT_STARTED)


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
    visited: int                            # consistent complete assignments the allocation counted


@dataclass
class SimulationResult:
    started: list[StartedAssignment] = field(default_factory=list)
    records: dict[str, IncidentRecord] = field(default_factory=dict)
    moments: list[Moment] = field(default_factory=list)
    moves: list[Move] = field(default_factory=list)     # repositioning trips (empty when reposition is off)


@dataclass(frozen=True)
class Repositioning:
    """What the simulation needs to move idle responders: a demand function and the zones it predicts for."""
    demand: DemandFunction
    zones: Zones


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


def next_tick(t: float, step: float) -> float:
    """The first multiple of step strictly after t. Ticks are k * step, so they do not drift."""
    return (math.floor(t / step + 1e-9) + 1) * step


def next_clock(t: float, config: Config, records: dict[str, IncidentRecord],
               responders: dict[str, ResponderState]) -> Optional[float]:
    """The next decision moment, or None when the day is over and nothing is open.

    Moments: the next tick (up to day_end) and, while an incident is open, the next moment a responder becomes free
    or comes on duty (its next shift start): a waiting incident may be served then.
    """
    candidates: list[float] = []
    tick = next_tick(t, config.release_step)
    if tick <= config.day_end:
        candidates.append(tick)
    if any(record.state in OPEN_STATES for record in records.values()):
        candidates += [state.free_at for state in responders.values() if state.free_at > t]
        for state in responders.values():
            shift_start = next_shift_start(state.shifts, t)
            if shift_start is not None:
                candidates.append(shift_start)
    return min(candidates) if candidates else None


def run_simulation(incidents: Sequence[Incident] | IncidentSource, planning_scenario: Scenario, oracle: RouteOracle,
                   config: Config, repositioning: Optional[Repositioning] = None) -> SimulationResult:
    """Run one day. incidents is a source with release_until (ers/releases.py) or a plain list, replayed as CSV.
    With repositioning, idle responders may move after each decision (ers/reposition.py); it only sees released
    incidents, like the planner."""
    if planning_scenario.incidents:
        raise ValueError("the planning scenario must not contain incidents; use scenario.without_incidents()")
    source: IncidentSource = incidents if hasattr(incidents, "release_until") else CsvReplay(incidents)
    responders = initial_responder_states(planning_scenario)
    result = SimulationResult()
    t: Optional[float] = 0.0
    while t is not None:
        for incident in source.release_until(t):
            if incident.id in result.records:
                raise ValueError(f"incident {incident.id} was released twice")
            result.records[incident.id] = IncidentRecord(incident, released_at=t)
        open_list = open_incidents(result.records)
        committed: set[str] = set()
        if open_list:
            decision = decide(t, open_list, list(responders.values()), oracle, config)
            committed = {member for option in decision.chosen.values() for member in option.members}
            result.moments.append(Moment(
                t, tuple(sorted(i.id for i in open_list)),
                {iid: (opt.label, opt.start) for iid, opt in decision.chosen.items()},
                decision.waiting, dict(decision.unhandled), tuple(responders.values()),
                decision.mode, decision.visited))
            apply_decision(t, decision, result.records, responders, result)
        if repositioning is not None and t <= config.day_end:
            released = [record.incident for record in result.records.values()]
            result.moves += plan_moves(t, responders, committed, released, repositioning.demand,
                                       repositioning.zones, oracle, config)
        t = next_clock(t, config, result.records, responders)
    if source.unreleased():
        raise ValueError(f"{source.unreleased()} incidents have a timestamp after day_end ({config.day_end} s); "
                         f"raise day_end")
    still_open = [iid for iid, record in result.records.items() if record.state in OPEN_STATES]
    if still_open:
        raise RuntimeError(f"simulation ended with open incidents {still_open}; this is a bug")
    return result

