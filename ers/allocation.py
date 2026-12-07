"""Choosing which responder serves which incident: a constraint satisfaction problem (CSP).

Variables   one per eligible incident
Domain      the incident's eligible options (a team of one or more responders, each with a start, arrival and
            path; see ers/eligibility.py) plus WAIT
Constraint  no responder is a member of two teams at the same decision moment (WAIT is exempt)
Objective   a lexicographic order over complete assignments, compared left to right.
            Response time of a team = last member arrival - incident timestamp (work starts when all are there).
            config.objective_order = "metric_major" (default):
              1. waiting incidents per priority class (Critical first): fewer is better
              2. urgency: among equal waits, the waiting incidents should have the latest deadlines
                 (only if config.wait_tiebreak_latest_deadline)
              3. missed deadlines per class (always zero in hard mode)
              4. total response time per class (team arrival - incident timestamp), rounded
              5. responders committed: the total number of team members (fewer keeps more responders free)
              6. member ids in canonical incident order (lowest wins an exact tie)
            config.objective_order = "priority_major": the same four numbers, but class by class:
              Critical (waits, urgency, misses, total time), then High (...), then Medium, then Low,
              then the responders committed, then the ids.
              A Critical incident is then never delayed to spare a lower class a wait.

Solving: backtracking search that tries every consistent complete assignment and keeps the best one.
If more than config.enumeration_cap complete assignments would have to be tried, the exact search is
abandoned and the problem is solved in stages: one priority class at a time (Critical first), exact
within a class (split in chunks if needed), greedy across classes.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

from ers.config import Config
from ers.models import PRIORITY_RANK, Incident, meets_deadline
from ers.state import Option

NUMBER_OF_CLASSES = len(PRIORITY_RANK)
WAITING = (1, "")   # the id slot of a waiting incident; an assigned incident has (0, responder id)


class CapExceeded(Exception):
    """The exact search would have to try more complete assignments than config.enumeration_cap."""


@dataclass(frozen=True)
class Allocation:
    chosen: dict[str, Option]   # incident id to its option; incidents missing from it wait
    mode: str                   # "exact" or "staged"
    visited: int                # complete assignments tried (all stages together)


def canonical_key(incident: Incident) -> tuple[int, float, str]:
    return (incident.rank, incident.deadline, incident.id)


def canonical_order(incidents: Sequence[Incident]) -> list[Incident]:
    """Priority first (Critical first), then earliest deadline, then id."""
    return sorted(incidents, key=canonical_key)

def option_key(option: Option) -> tuple[float, int, str]:
    """Order in which options are tried: earliest team arrival, then fewer members, then lowest member ids."""
    return (option.arrival, option.size, option.label)


def class_values(chosen: dict[str, Option], incidents: Sequence[Incident], config: Config) -> tuple:
    """Per priority class: waits, deadlines of the waiting incidents, misses, total response time.
    Plus the number of responders committed and the ids slots."""
    committed = 0
    waits = [0] * NUMBER_OF_CLASSES
    waiting_deadlines: list[list[float]] = [[] for _ in range(NUMBER_OF_CLASSES)]
    misses = [0] * NUMBER_OF_CLASSES
    totals = [0.0] * NUMBER_OF_CLASSES
    ids: list[tuple[int, str]] = []
    for incident in incidents:
        option = chosen.get(incident.id)
        if option is None:
            waits[incident.rank] += 1
            waiting_deadlines[incident.rank].append(incident.deadline)
            ids.append(WAITING)
            continue
        if not meets_deadline(option.arrival, incident.deadline, config.deadline_tolerance):
            misses[incident.rank] += 1
        totals[incident.rank] += option.arrival - incident.timestamp
        committed += option.size
        ids.append((0, option.label))
    return waits, waiting_deadlines, misses, totals, committed, ids


def urgency_of(waiting_deadlines: Sequence[float], config: Config) -> float:
    """Minus the earliest deadline among waiting incidents: the later that deadline, the smaller (better) the value."""
    if config.wait_tiebreak_latest_deadline and waiting_deadlines:
        return -min(waiting_deadlines)
    return 0.0


def objective_key(chosen: dict[str, Option], incidents: Sequence[Incident], config: Config) -> tuple:
    """The objective of a complete assignment as a tuple. A smaller tuple is a better assignment.

    incidents must be in canonical order.
    """
    waits, waiting_deadlines, misses, totals, committed, ids = class_values(chosen, incidents, config)
    rounded = [round(total, config.compare_decimals) for total in totals]
    if config.objective_order == "priority_major":
        classes = tuple((waits[r], urgency_of(waiting_deadlines[r], config), misses[r], rounded[r])
                        for r in range(NUMBER_OF_CLASSES))
        return (classes, committed, tuple(ids))
    every_waiting_deadline = [deadline for deadlines in waiting_deadlines for deadline in deadlines]
    return (tuple(waits), urgency_of(every_waiting_deadline, config), tuple(misses), tuple(rounded),
            committed, tuple(ids))


class Enumeration:
    """Backtracking search over all consistent complete assignments of the given incidents."""

    def __init__(self, incidents: Sequence[Incident], eligible: dict[str, list[Option]],
                 config: Config, cap: Optional[int]) -> None:
        self.incidents = canonical_order(incidents)
        self.options = {i.id: sorted(eligible.get(i.id, []), key=option_key) for i in self.incidents}
        self.config = config
        self.cap = cap
        self.visited = 0
        self.best_key: Optional[tuple] = None
        self.best_chosen: dict[str, Option] = {}

    def run(self) -> dict[str, Option]:
        self.extend(0, {}, set())
        return self.best_chosen

    def extend(self, index: int, chosen: dict[str, Option], used: set[str]) -> None:
        """Decide incident number `index`: give it each unused option in turn, or let it wait."""
        if index == len(self.incidents):
            self.reached_leaf(chosen)
            return
        incident = self.incidents[index]
        for option in self.options[incident.id]:
            if option.members & used:       # a member is already in another team
                continue
            chosen[incident.id] = option
            used |= option.members
            self.extend(index + 1, chosen, used)
            used -= option.members
            del chosen[incident.id]
        self.extend(index + 1, chosen, used)   # WAIT

    def reached_leaf(self, chosen: dict[str, Option]) -> None:
        self.visited += 1
        if self.cap is not None and self.visited > self.cap:
            raise CapExceeded()
        key = objective_key(chosen, self.incidents, self.config)
        if self.best_key is None or key < self.best_key:
            self.best_key = key
            self.best_chosen = dict(chosen)


def next_chunk_size(option_counts: Sequence[int], cap: int) -> int:
    """How many incidents (from the front) can be solved exactly together without exceeding the cap.

    Every incident has (options + 1) values, so a chunk has at most the product of those numbers
    complete assignments. A chunk always holds at least one incident.
    """
    size, product = 0, 1
    for count in option_counts:
        if size > 0 and product * (count + 1) > cap:
            break
        product *= count + 1
        size += 1
    return size


def solve_staged(incidents: Sequence[Incident], eligible: dict[str, list[Option]], config: Config) -> Allocation:
    """One priority class at a time, exact within a chunk of a class, greedy across chunks."""
    chosen: dict[str, Option] = {}
    used: set[str] = set()
    visited = 0
    ordered = canonical_order(incidents)
    for rank in range(NUMBER_OF_CLASSES):
        group = [incident for incident in ordered if incident.rank == rank]
        while group:
            available = {i.id: [o for o in eligible.get(i.id, []) if not o.members & used] for i in group}
            size = next_chunk_size([len(available[i.id]) for i in group], config.enumeration_cap)
            chunk, group = group[:size], group[size:]
            enumeration = Enumeration(chunk, available, config, cap=None if size == 1 else config.enumeration_cap)
            result = enumeration.run()
            visited += enumeration.visited
            chosen.update(result)
            for option in result.values():
                used |= option.members
    return Allocation(chosen, "staged", visited)


def allocate(incidents: Sequence[Incident], eligible: dict[str, list[Option]], config: Config) -> Allocation:
    """Solve the allocation exactly if the cap allows, otherwise in stages (see config.allocation_mode)."""
    if config.allocation_mode != "staged_only":
        enumeration = Enumeration(incidents, eligible, config, cap=config.enumeration_cap)
        try:
            return Allocation(enumeration.run(), "exact", enumeration.visited)
        except CapExceeded:
            if config.allocation_mode == "exact_only":
                raise
    return solve_staged(incidents, eligible, config)

