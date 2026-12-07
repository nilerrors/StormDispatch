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
from typing import Optional

from ers.models import Incident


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
    free_at: float


@dataclass(frozen=True)
class Option:
    """One way to serve an incident: this responder, leaving at start, arriving at arrival."""
    responder_id: str
    start: float
    arrival: float
    path: tuple[str, ...]
    level: float            # the exclusion level the route was found at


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

