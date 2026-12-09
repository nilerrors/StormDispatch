"""Objects created or changed during a run, and the incident lifecycle.

Lifecycle of an incident:

    NOT_YET_KNOWN          still inside the incident feed; no record exists yet
    PENDING                known, no responder fixed (it may be waiting)
    ASSIGNED_NOT_STARTED   a responder is chosen but its start time is still in the future; can change
    STARTED                the responder has left; final
    UNHANDLED              no eligible responder exists; final
"""
from __future__ import annotations

import enum
from dataclasses import dataclass
from functools import cached_property
from typing import Optional

from ers.models import Incident
from ers.shifts import ALWAYS_ON_DUTY, Shifts


class IncidentState(enum.Enum):
    NOT_YET_KNOWN = "not yet known"
    PENDING = "pending"
    ASSIGNED_NOT_STARTED = "assigned, not started"
    STARTED = "started"
    UNHANDLED = "unhandled"


ALLOWED_MOVES = {
    IncidentState.PENDING: {IncidentState.PENDING, IncidentState.ASSIGNED_NOT_STARTED,
                            IncidentState.STARTED, IncidentState.UNHANDLED},
    IncidentState.ASSIGNED_NOT_STARTED: {IncidentState.ASSIGNED_NOT_STARTED, IncidentState.PENDING,
                                         IncidentState.STARTED, IncidentState.UNHANDLED},
    IncidentState.STARTED: set(),
    IncidentState.UNHANDLED: set(),
}


@dataclass(frozen=True)
class ResponderState:
    """Where a responder will be and from when it is free. Only started assignments change it."""
    id: str
    capabilities: frozenset[str]
    position: str
    free_at: float                  # not busy from this moment (being free is not the same as being on duty)
    shifts: Shifts = ALWAYS_ON_DUTY # on-duty intervals [start, end); see ers/shifts.py


@dataclass(frozen=True)
class Leg:
    """One team member's trip: this responder, leaving at start, arriving at arrival."""
    responder_id: str
    start: float
    arrival: float
    path: tuple[str, ...]
    level: float            # the exclusion level the route was found at

    
@dataclass(frozen=True)
class Option:
    """One way to serve an incident: a team of one or more responders that together cover every required skill.

    Work starts when the last member arrives, so the team's arrival is the latest member arrival.
    An option never changes, so its derived values are computed once, on first use (cached_property): the
    allocation search reads them millions of times.
    """
    legs: tuple[Leg, ...]   # sorted by responder id

    @classmethod
    def single(cls, responder_id: str, start: float, arrival: float, path: tuple[str, ...], level: float) -> "Option":
        return cls((Leg(responder_id, start, arrival, path, level),))

    @cached_property
    def members(self) -> frozenset[str]:
        return frozenset(leg.responder_id for leg in self.legs)

    @cached_property
    def responder_ids(self) -> tuple[str, ...]:
        return tuple(leg.responder_id for leg in self.legs)

    @cached_property
    def label(self) -> str:
        """The member ids joined with '+': 'R1' for a single responder, 'R1+R4' for a team."""
        return "+".join(self.responder_ids)

    @cached_property
    def size(self) -> int:
        return len(self.legs)

    @cached_property
    def start(self) -> float:
        """First departure: the moment the team is frozen."""
        return min(leg.start for leg in self.legs)

    @cached_property
    def arrival(self) -> float:
        """Last member arrival: the moment the work starts."""
        return max(leg.arrival for leg in self.legs)

    @cached_property
    def level(self) -> float:
        """The exclusion level the routes were found at (all legs of one option share it)."""
        return max(leg.level for leg in self.legs)

    @cached_property
    def travel(self) -> float:
        """Total driving time of all members."""
        return sum(leg.arrival - leg.start for leg in self.legs)


@dataclass(frozen=True)
class StartedAssignment:
    """A frozen assignment. These become the entries of plan.json."""
    responder_id: str
    incident_id: str
    start: float
    arrival: float
    path: tuple[str, ...]
    level: float


@dataclass
class IncidentRecord:
    incident: Incident
    state: IncidentState = IncidentState.PENDING
    option: Optional[Option] = None
    unhandled_reason: Optional[str] = None
    unhandled_at: Optional[float] = None
    released_at: Optional[float] = None     # when the simulation first saw the incident (release time >= timestamp)

    def _move_to(self, new_state: IncidentState) -> None:
        if new_state not in ALLOWED_MOVES[self.state]:
            raise ValueError(f"incident {self.incident.id}: illegal move from {self.state.value} to {new_state.value}")
        self.state = new_state

    def mark_pending(self) -> None:
        self._move_to(IncidentState.PENDING)
        self.option = None

    def mark_provisional(self, option: Option) -> None:
        self._move_to(IncidentState.ASSIGNED_NOT_STARTED)
        self.option = option

    def mark_started(self, option: Option) -> None:
        self._move_to(IncidentState.STARTED)
        self.option = option

    def mark_unhandled(self, time: float, reason: str) -> None:
        self._move_to(IncidentState.UNHANDLED)
        self.option = None
        self.unhandled_reason = reason
        self.unhandled_at = time

