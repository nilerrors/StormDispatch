"""Repositioning: idle responders move towards zones where the demand predictor expects incidents.

At every decision moment, after the allocation:

  pressure    for every zone z: predicted incidents + critical_weight * predicted Critical incidents in the next
              hour (ers/demand.py: the MLP, or the historical lookup table for the ablation)
  coverage    c_z = on-duty responders whose current position (or the end of their move) is in zone z
  idle        free now, on duty, and not a member of a team chosen at this moment
  gain        for an idle responder in zone a, moving to zone b gains
                  pressure_b / (c_b + 1)  -  pressure_a / c_a
              (predicted demand per responder in b after the move, minus that in a, which the responder leaves).
  decision    idle responders are handled in id order. Each moves to the anchor of the zone with the highest gain if
              that gain is at least min_move_gain, the trip takes at most max_move_time seconds, a route exists at the
              strictest exclusion level, and the trip fits inside one shift. Coverage is updated after every move.

A move is a trip like any other: the responder is busy until it arrives, then waits at the anchor and can be
assigned from there. Moves are written to repositions.json, because plan.json holds responder-incident assignments
only. Moves are only planned up to day_end.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Callable, Sequence

import numpy as np

from ers.config import Config
from ers.models import Incident
from ers.routing import RouteOracle
from ers.shifts import fits_in_shift, on_duty
from ers.state import ResponderState
from ers.zones import Zones

# (t, released incidents) to (predicted incidents per zone, predicted Critical incidents per zone)
DemandFunction = Callable[[float, Sequence[Incident]], tuple[np.ndarray, np.ndarray]]


@dataclass(frozen=True)
class Move:
    responder_id: str
    start: float
    arrival: float
    path: tuple[str, ...]
    zone: int


def pressure(t: float, released: Sequence[Incident], demand: DemandFunction, config: Config) -> np.ndarray:
    incidents, critical = demand(t, released)
    return incidents + config.critical_weight * critical


def coverage(responders: dict[str, ResponderState], zones: Zones, t: float) -> np.ndarray:
    counts = np.zeros(zones.count)
    for state in responders.values():
        if on_duty(state.shifts, t):
            counts[zones.zone_of(state.position)] += 1
    return counts


def plan_moves(t: float, responders: dict[str, ResponderState], committed: set[str], released: Sequence[Incident],
               demand: DemandFunction, zones: Zones, oracle: RouteOracle, config: Config) -> list[Move]:
    """Choose the moves at time t and apply them to `responders` (position = anchor, busy until arrival)."""
    level = config.threshold_levels[0]
    load = pressure(t, released, demand, config)
    counts = coverage(responders, zones, t)
    moves: list[Move] = []
    for responder_id in sorted(responders):
        state = responders[responder_id]
        if state.free_at > t or responder_id in committed or not on_duty(state.shifts, t):
            continue
        here = zones.zone_of(state.position)
        stay = load[here] / max(counts[here], 1.0)
        best = None
        for zone in range(zones.count):
            anchor = zones.anchors[zone]
            if zone == here or not anchor:
                continue
            gain = load[zone] / (counts[zone] + 1.0) - stay
            if gain < config.min_move_gain or (best is not None and gain <= best[0]):
                continue
            route = oracle.route(state.position, anchor, level)
            if route is None or route.time > config.max_move_time:
                continue
            if not fits_in_shift(state.shifts, t, t + route.time, config.deadline_tolerance):
                continue
            best = (gain, zone, route)
        if best is None:
            continue
        _, zone, route = best
        moves.append(Move(responder_id, t, t + route.time, route.path, zone))
        responders[responder_id] = replace(state, position=zones.anchors[zone], free_at=t + route.time)
        counts[here] -= 1
        counts[zone] += 1
    return moves
