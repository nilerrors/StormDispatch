"""Which responders can serve an incident right now, and by which route.

A responder is eligible for an incident if it has the capability, a route exists from its position,
and (hard mode only) its estimated arrival is within the deadline.

Relaxation: the exclusion levels are tried in order. The incident uses the smallest level at which
at least one responder is eligible. With relax_on_deadline false the next level is only tried when
no route at all exists at the current level; with it true, also when routes exist but all arrive late.
"""
from __future__ import annotations

from typing import Optional, Sequence

from ers.config import Config
from ers.models import Incident, meets_deadline
from ers.routing import RouteOracle
from ers.state import Option, ResponderState

NO_CAPABLE = "NO_CAPABLE"   # no responder has the required capability
NO_ROUTE = "NO_ROUTE"       # capable responders exist, but no route even at the highest level
DEADLINE = "DEADLINE"       # routes exist, but every arrival is after the deadline (hard mode only)


def options_at_level(t: float, incident: Incident, capable: Sequence[ResponderState], level: float,
                     oracle: RouteOracle, config: Config) -> tuple[list[Option], bool]:
    """Options at one level, and whether any capable responder had a route at that level."""
    options: list[Option] = []
    route_found = False
    for responder in capable:
        route = oracle.route(responder.position, incident.location, level)
        if route is None:
            continue
        route_found = True
        start = max(t, responder.free_at)
        arrival = start + route.time
        if config.deadline_mode == "hard" and not meets_deadline(arrival, incident.deadline, config.deadline_tolerance):
            continue
        options.append(Option(responder.id, start, arrival, route.path, level))
    return options, route_found


def build_options(t: float, incident: Incident, responders: Sequence[ResponderState], oracle: RouteOracle,
                  config: Config) -> tuple[list[Option], Optional[str]]:
    """The eligible options of an incident at time t, or an empty list with the reason why there are none."""
    capable = [responder for responder in responders if incident.capability in responder.capabilities]
    if not capable:
        return [], NO_CAPABLE
    any_route = False
    for level in config.threshold_levels:
        options, route_found = options_at_level(t, incident, capable, level, oracle, config)
        any_route = any_route or route_found
        if options:
            return options, None
        if route_found and not config.relax_on_deadline:
            break
    return [], (DEADLINE if any_route else NO_ROUTE)

