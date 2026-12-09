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

Solving: the consistent complete assignments are counted first. If there are more than config.enumeration_cap, the
problem is solved in stages: one priority class at a time (Critical first), exact within a class (split in chunks if
needed), greedy across classes. Otherwise a backtracking search with branch and bound finds the best one: it returns
exactly the assignment that trying every consistent complete assignment would return, but skips subtrees that
provably cannot beat the best assignment found so far (see Enumeration).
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
    visited: int                # consistent complete assignments counted (all stages together); checked against the cap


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
    """Exact search for the best consistent complete assignment of the given incidents.

    Two passes, which together give exactly what trying every consistent complete assignment would give:

    1. Counting. The number of consistent complete assignments is counted without listing them (see count). It is
       checked against the cap and stored as `visited`, so the choice between the exact and the staged search does
       not change. Counting stops as soon as the cap is exceeded.
    2. Branch and bound. A backtracking search in the same order as before (canonical incident order, options by
       option_key, WAIT last). The objective is built up incrementally while going down the tree. With the
       metric_major order, a subtree is skipped when a lower bound on the objective of every assignment in it is
       already worse than the best assignment found so far; such a subtree cannot hold an assignment that would
       replace the best one, so the chosen assignment and its objective are the same as with a full enumeration.
       The bound: incidents whose options all clash with used responders must wait; if that alone makes the waits
       worse than the best, skip. If the waits could at best equal those of the best, then in every assignment that
       is not worse all other remaining incidents are served, so the urgency is known and the misses, the response
       time totals (added in canonical order, and floating-point addition is monotone) and the committed responders
       are at least the current values plus each remaining incident's cheapest unclashing option.
       With priority_major no subtree is skipped.
    """

    def __init__(self, incidents: Sequence[Incident], eligible: dict[str, list[Option]],
                 config: Config, cap: Optional[int]) -> None:
        self.incidents = canonical_order(incidents)
        self.options = {i.id: sorted(eligible.get(i.id, []), key=option_key) for i in self.incidents}
        self.config = config
        self.cap = cap
        self.visited = 0
        self.best_key: Optional[tuple] = None
        self.best_chosen: dict[str, Option] = {}
        # Responders as bits, so that clashes are one integer AND.
        bit: dict[str, int] = {}
        for incident in self.incidents:
            for option in self.options[incident.id]:
                for member in sorted(option.members):
                    bit.setdefault(member, 1 << len(bit))
        # Per incident, per option: everything the objective needs, computed once.
        tolerance = config.deadline_tolerance
        self.prepared = [[(option, sum(bit[m] for m in option.members),
                           0 if meets_deadline(option.arrival, incident.deadline, tolerance) else 1,
                           option.arrival - incident.timestamp, option.size, (0, option.label))
                          for option in self.options[incident.id]]
                         for incident in self.incidents]
        # Responders that occur in the options of incident index or later.
        self.relevant = [0] * (len(self.incidents) + 1)
        for index in range(len(self.incidents) - 1, -1, -1):
            mask = self.relevant[index + 1]
            for entry in self.prepared[index]:
                mask |= entry[1]
            self.relevant[index] = mask
        self.prune = config.objective_order != "priority_major"

    def run(self) -> dict[str, Option]:
        self.visited = self.count()
        if self.cap is not None and self.visited > self.cap:
            raise CapExceeded()
        self.chosen: dict[str, Option] = {}
        self.waits = [0] * NUMBER_OF_CLASSES
        self.waiting_deadlines: list[list[float]] = [[] for _ in range(NUMBER_OF_CLASSES)]
        self.misses = [0] * NUMBER_OF_CLASSES
        self.totals = [0.0] * NUMBER_OF_CLASSES
        self.committed = 0
        self.ids: list[tuple[int, str]] = []
        self.extend(0, 0)
        return self.best_chosen

    def count(self) -> int:
        """The number of consistent complete assignments, or cap + 1 as soon as it is known to exceed the cap.

        Forward over the incidents, with the number of partial assignments per set of used responders that still
        matter for the remaining incidents. Every partial assignment can be completed (all remaining incidents
        may wait), so once the partial assignments alone exceed the cap, the complete ones do too.
        """
        limit = None if self.cap is None else self.cap + 1
        layer = {0: 1}
        for index, entries in enumerate(self.prepared):
            keep = self.relevant[index + 1]
            masks = [entry[1] for entry in entries]
            following: dict[int, int] = {}
            for used, ways in layer.items():
                key = used & keep                                   # WAIT
                following[key] = following.get(key, 0) + ways
                for mask in masks:
                    if not mask & used:
                        key = (used | mask) & keep
                        following[key] = following.get(key, 0) + ways
            layer = following
            if limit is not None and sum(layer.values()) >= limit:
                return limit
        return sum(layer.values())

    def hopeless(self, index: int, used: int) -> bool:
        """True if no complete assignment below this point can beat the best one (see the class docstring)."""
        best = self.best_key
        incidents = self.incidents
        waits = list(self.waits)
        forced_deadlines: list[float] = []
        served: list[tuple] = []                # per remaining incident that can be served: rank, cheapest values
        for later in range(index, len(incidents)):
            incident = incidents[later]
            miss = response = size = None
            for _, mask, option_miss, option_response, option_size, _ in self.prepared[later]:
                if mask & used:
                    continue
                if miss is None:
                    miss, response, size = option_miss, option_response, option_size
                else:
                    miss = min(miss, option_miss)
                    response = min(response, option_response)
                    size = min(size, option_size)
            if miss is None:
                waits[incident.rank] += 1
                forced_deadlines.append(incident.deadline)
            else:
                served.append((incident.rank, miss, response, size))
        waits_bound = tuple(waits)
        if waits_bound != best[0]:
            return waits_bound > best[0]
        config = self.config
        urgency = urgency_of([d for deadlines in self.waiting_deadlines for d in deadlines] + forced_deadlines, config)
        if urgency != best[1]:
            return urgency > best[1]
        misses = list(self.misses)
        totals = list(self.totals)
        committed = self.committed
        for rank, miss, response, size in served:
            misses[rank] += miss
            totals[rank] = totals[rank] + response
            committed += size
        misses_bound = tuple(misses)
        if misses_bound != best[2]:
            return misses_bound > best[2]
        rounded = tuple(round(total, config.compare_decimals) for total in totals)
        if rounded != best[3]:
            return rounded > best[3]
        return committed > best[4]

    def extend(self, index: int, used: int) -> None:
        """Decide incident number `index`: give it each unclashing option in turn, or let it wait."""
        if index == len(self.incidents):
            self.reached_leaf()
            return
        if self.prune and self.best_key is not None and self.hopeless(index, used):
            return
        incident = self.incidents[index]
        rank = incident.rank
        for option, mask, miss, response, size, id_slot in self.prepared[index]:
            if mask & used:                 # a member is already in another team
                continue
            before = self.totals[rank]
            self.chosen[incident.id] = option
            self.misses[rank] += miss
            self.totals[rank] = before + response
            self.committed += size
            self.ids.append(id_slot)
            self.extend(index + 1, used | mask)
            self.ids.pop()
            self.committed -= size
            self.totals[rank] = before      # restored exactly, not subtracted (floating point)
            self.misses[rank] -= miss
            del self.chosen[incident.id]
        self.waits[rank] += 1               # WAIT
        self.waiting_deadlines[rank].append(incident.deadline)
        self.ids.append(WAITING)
        self.extend(index + 1, used)
        self.ids.pop()
        self.waiting_deadlines[rank].pop()
        self.waits[rank] -= 1

    def current_key(self) -> tuple:
        """objective_key of the assignment on the current path (see objective_key for the meaning)."""
        config = self.config
        rounded = [round(total, config.compare_decimals) for total in self.totals]
        if config.objective_order == "priority_major":
            classes = tuple((self.waits[r], urgency_of(self.waiting_deadlines[r], config), self.misses[r], rounded[r])
                            for r in range(NUMBER_OF_CLASSES))
            return (classes, self.committed, tuple(self.ids))
        every_waiting_deadline = [deadline for deadlines in self.waiting_deadlines for deadline in deadlines]
        return (tuple(self.waits), urgency_of(every_waiting_deadline, config), tuple(self.misses), tuple(rounded),
                self.committed, tuple(self.ids))

    def reached_leaf(self) -> None:
        if self.best_key is None or self.config.objective_order == "priority_major" or self.beats_best():
            key = self.current_key()
            if self.best_key is None or key < self.best_key:
                self.best_key = key
                self.best_chosen = dict(self.chosen)

    def beats_best(self) -> bool:
        """current_key() < best_key, deciding on the first component that differs (as tuple comparison does), so
        later components are only computed when the earlier ones are equal. For metric_major keys:
        (waits, urgency, misses, rounded totals, committed, ids)."""
        best = self.best_key
        config = self.config
        parts = (lambda: tuple(self.waits),
                 lambda: urgency_of([d for deadlines in self.waiting_deadlines for d in deadlines], config),
                 lambda: tuple(self.misses),
                 lambda: tuple(round(total, config.compare_decimals) for total in self.totals),
                 lambda: self.committed,
                 lambda: tuple(self.ids))
        for index, part in enumerate(parts):
            value = part()
            if value != best[index]:
                return value < best[index]
        return False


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

