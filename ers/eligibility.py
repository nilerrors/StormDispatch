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
from ers.state import Leg, Option, ResponderState

NO_CAPABLE = "NO_CAPABLE"   # the responders together (or, without teams, no single responder) cover the skills
NO_ROUTE = "NO_ROUTE"       # a covering team exists, but no complete team has routes even at the highest level
DEADLINE = "DEADLINE"       # complete teams have routes, but every team arrives after the deadline (hard mode only)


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
    """Every minimal set of legs that together covers need. A minimal cover has at most len(need) members."""
    teams: list[Option] = []
    for size in range(1, len(need) + 1):
        for combo in combinations(legs, size):
            sets = [skills[leg.responder_id] for leg in combo]
            if not need <= frozenset().union(*sets):
                continue
            if any(need <= frozenset().union(*(sets[:k] + sets[k + 1:])) for k in range(size) if size > 1):
                continue    # a member is redundant
            teams.append(Option(tuple(sorted(combo, key=lambda leg: leg.responder_id))))
    return teams


def options_at_level(t: float, incident: Incident, useful: Sequence[ResponderState], level: float,
                     oracle: RouteOracle, config: Config) -> tuple[list[Option], bool]:
    """Eligible teams at one level, and whether any complete team had routes at that level."""
    legs: list[Leg] = []
    for responder in useful:
        route = oracle.route(responder.position, incident.location, level)
        if route is None:
            continue
        start = max(t, responder.free_at)
        legs.append(Leg(responder.id, start, start + route.time, route.path, level))
    skills = {responder.id: responder.capabilities for responder in useful}
    teams = minimal_covers(incident.capabilities, legs, skills)
    route_found = bool(teams)
    if config.deadline_mode == "hard":
        teams = [o for o in teams if meets_deadline(o.arrival, incident.deadline, config.deadline_tolerance)]
    teams.sort(key=team_key)
    singles = [o for o in teams if o.size == 1]
    groups = [o for o in teams if o.size > 1][:config.max_team_options]
    return sorted(singles + groups, key=team_key), route_found


def build_teams(incident, legs, caps, max_options):
    need = incident.capabilities
    useful = [leg for leg in legs if caps[leg.responder_id] & need]
    teams = []
    for size in range(1, len(need) + 1):
        for combo in combinations(useful, size):
            skill_sets = [caps[leg.responder_id] for leg in combo]
            if not need <= frozenset().union(*skill_sets):
                continue
            # minimal: no member can be dropped and still cover everything
            if any(need <= frozenset().union(*(skill_sets[:i] + skill_sets[i + 1:]))
                   for i in range(size)):
                continue
            teams.append(Option(tuple(sorted(combo, key=lambda leg: leg.responder_id))))
    teams.sort(key=lambda o: (o.arrival, len(o.legs), sum(l.arrival - l.start for l in o.legs)))
    return teams[:max_options]


def build_options(t: float, incident: Incident, responders: Sequence[ResponderState], oracle: RouteOracle,
                  config: Config) -> tuple[list[Option], Optional[str]]:
    """The eligible teams of an incident at time t, or an empty list with the reason why there are none."""
    useful = useful_responders(incident, responders, config)
    if not useful or not can_be_covered(incident, useful):
        return [], NO_CAPABLE
    any_route = False
    for level in config.threshold_levels:
        options, route_found = options_at_level(t, incident, useful, level, oracle, config)
        any_route = any_route or route_found
        if options:
            return options, None
        if route_found and not config.relax_on_deadline:
            break
    return [], (DEADLINE if any_route else NO_ROUTE)

