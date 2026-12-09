"""One decision moment: from the open incidents and the responder states to a Decision."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from ers.allocation import allocate, canonical_order
from ers.config import Config
from ers.eligibility import build_options
from ers.models import Incident
from ers.routing import RouteOracle
from ers.state import Option, ResponderState


@dataclass(frozen=True)
class Decision:
    chosen: dict[str, Option]       # incident id to the option that serves it (start may be later than now)
    waiting: tuple[str, ...]        # eligible incidents that got no responder this time
    unhandled: dict[str, str]       # incident id to the reason no responder is eligible
    mode: str                       # how the allocation was solved: exact or staged
    visited: int                    # consistent complete assignments counted by the allocation


def decide(t: float, open_incidents: Sequence[Incident], responders: Sequence[ResponderState],
           oracle: RouteOracle, config: Config) -> Decision:
    """Uses only what it is given: the incidents known at time t. It has no access to the incident feed."""
    eligible: dict[str, list[Option]] = {}
    unhandled: dict[str, str] = {}
    for incident in canonical_order(open_incidents):
        options, reason = build_options(t, incident, responders, oracle, config)
        if options:
            eligible[incident.id] = options
        else:
            unhandled[incident.id] = reason or "UNKNOWN"
    candidates = [incident for incident in open_incidents if incident.id in eligible]
    allocation = allocate(candidates, eligible, config)
    waiting = tuple(incident.id for incident in canonical_order(candidates) if incident.id not in allocation.chosen)
    return Decision(allocation.chosen, waiting, unhandled, allocation.mode, allocation.visited)

