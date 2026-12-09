"""Which teams can serve an incident right now, and by which routes.

An incident needs a set of skills, and all of them must be on scene before work starts.

Leg     one responder that has at least one required skill and a route to the incident (start, arrival, path).
Team    a set of legs whose skills together cover every required skill, and that is minimal: no member can be
        dropped and still cover everything. A responder with every required skill is a team of one.
        Work starts when the last member arrives, so the team arrival is the latest member arrival.
Ranking teams are sorted by (team arrival, number of members, total driving time, member ids), the same order
        the allocation prefers. All single-responder teams are kept (as in Assignment 1); of the multi-member
        teams only the best config.max_team_options are kept, so the allocation domains stay small.
        With config.allow_teams false only single-responder teams are built.
Shifts  a job must fit inside one shift of every member, from the member's departure until the work is done
        (team arrival + duration); see ers/shifts.py. A member leaves at the earliest moment it is free AND on
        duty. If the job does not fit, the failing members move to their next shift start and the team is
        scheduled again, until it fits or a member has no shift left that day (then the team is dropped).
Deadline in hard mode a team is eligible only if its team arrival is within the deadline.

Relaxation: the exclusion levels are tried in order. The incident uses the smallest level at which at least one
team is eligible. With relax_on_deadline false the next level is only tried when no complete team has routes at
the current level; with it true, also when complete teams exist but all arrive late.
"""
from __future__ import annotations

from itertools import combinations
from typing import Optional, Sequence

from ers.config import Config
from ers.models import Incident, meets_deadline
from ers.routing import RouteOracle
from ers.shifts import Shifts, fits_in_shift, next_on_duty, next_shift_start
from ers.state import Leg, Option, ResponderState

NO_CAPABLE = "NO_CAPABLE"   # the responders together (or, without teams, no single responder) cover the skills
NO_ROUTE = "NO_ROUTE"       # a covering team exists, but no complete team has routes even at the highest level
DEADLINE = "DEADLINE"       # complete teams have routes, but every team arrives after the deadline (hard mode only)
OFF_DUTY = "OFF_DUTY"       # complete teams have routes, but no team fits the job inside its members' shifts today


def team_key(option: Option) -> tuple[float, int, float, tuple[str, ...]]:
    """Best first: earliest team arrival, then fewer members, then less driving, then lowest ids."""
    return (option.arrival, option.size, option.travel, option.responder_ids)


def useful_responders(incident: Incident, responders: Sequence[ResponderState], config: Config) -> list[ResponderState]:
    """Responders that can contribute: with teams, any responder with one required skill; without, only full cover."""
    if config.allow_teams:
        return [r for r in responders if r.capabilities & incident.capabilities]
    return [r for r in responders if incident.capabilities <= r.capabilities]


def can_be_covered(incident: Incident, responders: Sequence[ResponderState]) -> bool:
    skills: frozenset[str] = frozenset()
    for responder in responders:
        skills |= responder.capabilities
    return incident.capabilities <= skills


def minimal_covers(need: frozenset[str], legs: Sequence[Leg], skills: dict[str, frozenset[str]]) -> list[Option]:
    """Every minimal set of legs that together covers need. A minimal cover has at most len(need) members.

    Each leg's useful skills are a bit mask over need, so covering is an OR of masks."""
    bit = {skill: 1 << k for k, skill in enumerate(sorted(need))}
    full = (1 << len(need)) - 1
    masks = [sum(bit[skill] for skill in skills[leg.responder_id] & need) for leg in legs]
    teams: list[Option] = []
    for size in range(1, len(need) + 1):
        for combo in combinations(range(len(legs)), size):
            union = 0
            for k in combo:
                union |= masks[k]
            if union != full:
                continue
            if size > 1 and any(_union_without(masks, combo, k) == full for k in range(size)):
                continue    # a member is redundant
            teams.append(Option(tuple(sorted((legs[k] for k in combo), key=lambda leg: leg.responder_id))))
    return teams


def _union_without(masks: Sequence[int], combo: Sequence[int], skip: int) -> int:
    union = 0
    for position, k in enumerate(combo):
        if position != skip:
            union |= masks[k]
    return union


def schedule_team(team: Option, duration: float, shifts: dict[str, Shifts], tolerance: float) -> Optional[Option]:
    """Departure times so the whole job fits inside one shift of every member, or None if it cannot today.

    Every leg starts at the earliest moment its member is free and on duty. While some member's shift does not
    cover [its departure, team arrival + duration], that member moves to its next shift start. Starts only grow
    and a day has finitely many shifts, so this ends.
    """
    travel = {leg.responder_id: leg.arrival - leg.start for leg in team.legs}
    starts: dict[str, float] = {}
    for leg in team.legs:
        start = next_on_duty(shifts[leg.responder_id], leg.start)
        if start is None:
            return None
        starts[leg.responder_id] = start
    while True:
        done = max(starts[rid] + travel[rid] for rid in starts) + duration
        failing = [rid for rid in starts if not fits_in_shift(shifts[rid], starts[rid], done, tolerance)]
        if not failing:
            if all(starts[leg.responder_id] == leg.start and leg.start + travel[leg.responder_id] == leg.arrival
                   for leg in team.legs):
                return team     # nobody had to wait for a shift, and the times below would come out the same
            return Option(tuple(Leg(leg.responder_id, starts[leg.responder_id],
                                    starts[leg.responder_id] + travel[leg.responder_id], leg.path, leg.level)
                                for leg in team.legs))
        for rid in failing:
            later = next_shift_start(shifts[rid], starts[rid])
            if later is None:
                return None
            starts[rid] = later


# Legs can only get later when shifts are applied, so a leg that already arrives this much after the deadline
# can never be part of an on-time team. (A margin, so floating-point rounding of start + travel cannot matter.)
LATE_MARGIN = 1e-6


def options_at_level(t: float, incident: Incident, useful: Sequence[ResponderState], level: float,
                     oracle: RouteOracle, config: Config) -> tuple[list[Option], Optional[str]]:
    """Eligible teams at one level, and how far the teams got when there are none:
    None (no complete team has routes), OFF_DUTY (routes, but no team fits in its shifts) or DEADLINE."""
    legs: list[Leg] = []
    for responder in useful:
        route = oracle.route(responder.position, incident.location, level)
        if route is None:
            continue
        start = max(t, responder.free_at)       # free; schedule_team then moves it to when it is on duty
        legs.append(Leg(responder.id, start, start + route.time, route.path, level))
    skills = {responder.id: responder.capabilities for responder in useful}
    shifts = {responder.id: responder.shifts for responder in useful}
    if config.deadline_mode == "hard":
        # Shortcut: every on-time team consists of legs that are on time by themselves, and whether a set of legs
        # is a minimal cover does not depend on the other legs. So the teams built from those legs alone are
        # exactly the on-time teams. Only when there are none is the full computation needed, for the reason.
        latest = incident.deadline + config.deadline_tolerance + LATE_MARGIN
        on_time = [leg for leg in legs if leg.arrival <= latest]
        if len(on_time) < len(legs):
            options, _ = teams_from_legs(incident, on_time, skills, shifts, config)
            if options:
                return options, None
    return teams_from_legs(incident, legs, skills, shifts, config)


def teams_from_legs(incident: Incident, legs: Sequence[Leg], skills: dict[str, frozenset[str]],
                    shifts: dict[str, Shifts], config: Config) -> tuple[list[Option], Optional[str]]:
    """The eligible teams that can be formed from these legs (see options_at_level)."""
    teams = minimal_covers(incident.capabilities, legs, skills)
    if not teams:
        return [], None
    scheduled = [schedule_team(o, incident.duration, shifts, config.deadline_tolerance) for o in teams]
    teams = [o for o in scheduled if o is not None]
    if not teams:
        return [], OFF_DUTY
    if config.deadline_mode == "hard":
        teams = [o for o in teams if meets_deadline(o.arrival, incident.deadline, config.deadline_tolerance)]
        if not teams:
            return [], DEADLINE
    teams.sort(key=team_key)
    singles = [o for o in teams if o.size == 1]
    groups = [o for o in teams if o.size > 1][:config.max_team_options]
    return sorted(singles + groups, key=team_key), None


def build_options(t: float, incident: Incident, responders: Sequence[ResponderState], oracle: RouteOracle,
                  config: Config) -> tuple[list[Option], Optional[str]]:
    """The eligible teams of an incident at time t, or an empty list with the reason why there are none."""
    useful = useful_responders(incident, responders, config)
    if not useful or not can_be_covered(incident, useful):
        return [], NO_CAPABLE
    seen: set[str] = set()     # how far teams got at the levels tried
    for level in config.threshold_levels:
        options, failure = options_at_level(t, incident, useful, level, oracle, config)
        if options:
            return options, None
        if failure is not None:
            seen.add(failure)
            if not config.relax_on_deadline:
                break
    if DEADLINE in seen:
        return [], DEADLINE
    return [], (OFF_DUTY if OFF_DUTY in seen else NO_ROUTE)

