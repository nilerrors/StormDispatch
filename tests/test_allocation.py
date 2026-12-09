import itertools
import random

import pytest

from ers.allocation import (CapExceeded, Enumeration, allocate, canonical_order, next_chunk_size, objective_key,
                            option_key)
from ers.config import Config
from ers.models import Incident
from ers.state import Leg, Option
from tests.baselines import greedy_allocate


def inc(incident_id, rank, deadline=100.0, timestamp=0.0):
    return Incident(incident_id, "B", ["Critical", "High", "Medium", "Low"][rank], rank, frozenset({"X"}),
                    timestamp, 5.0, deadline)


def opt(responder_id, arrival):
    return Option.single(responder_id, 0.0, arrival, ("A", "B"), 0.3)


def served(allocation):
    """Incident id to its team label: 'R1' for one responder, 'R1+R2' for a team."""
    return {incident_id: option.label for incident_id, option in allocation.chosen.items()}


def test_canonical_order():
    # What: priority first, then earlier deadline, then id. By hand: sort by (rank, deadline, id).
    ordered = canonical_order([inc("I3", 1, 50), inc("I1", 1, 80), inc("I2", 0, 90), inc("I4", 1, 50)])
    assert [i.id for i in ordered] == ["I2", "I3", "I4", "I1"]


def test_critical_gets_the_contested_responder():
    # What: both incidents can only use R1. The Critical one gets it although the High one would arrive sooner.
    # Why: priority is strictly lexicographic. By hand: waits (0 Critical, 1 High) beats waits (1 Critical, 0 High).
    eligible = {"C": [opt("R1", 50.0)], "H": [opt("R1", 5.0)]}
    assert served(allocate([inc("H", 1), inc("C", 0)], eligible, Config())) == {"C": "R1"}


def test_earliest_arrival_then_lowest_id():
    # What: one incident takes the option with the earliest arrival; equal arrivals go to the lowest responder id.
    eligible = {"I1": [opt("R3", 9.0), opt("R2", 4.0), opt("R1", 4.0)]}
    assert served(allocate([inc("I1", 1)], eligible, Config())) == {"I1": "R1"}


def test_serving_more_incidents_beats_smaller_totals():
    # What: waits are compared before response times. Two same-class incidents A and B.
    # By hand: (A with R1 at 100, B with R2 at 200) serves both, total 300. (B with R1 at 1, A waits) has total 1,
    #   but one incident waits, and waits come first, so both must be served.
    eligible = {"A": [opt("R1", 100.0)], "B": [opt("R1", 1.0), opt("R2", 200.0)]}
    assert served(allocate([inc("A", 1), inc("B", 1)], eligible, Config())) == {"A": "R1", "B": "R2"}


@pytest.mark.parametrize("flag, expected_served", [(True, "A"), (False, "B")])
def test_urgency_decides_who_waits(flag, expected_served):
    # What: two same-class incidents, one responder. A has deadline 100 and would arrive at 90, B has deadline 1000 and
    #   would arrive at 30. One must wait.
    # Why: with hard deadlines a wait can mean the incident is lost, so the one with the later deadline should wait.
    # By hand: waits tie (one each). Flag on: urgency is minus the waiting deadline: A waiting gives -100, B waiting gives
    #   -1000, and -1000 is smaller (better), so B waits and A is served. Flag off: totals decide, 30 < 90, so B is served.
    eligible = {"A": [opt("R1", 90.0)], "B": [opt("R1", 30.0)]}
    config = Config(wait_tiebreak_latest_deadline=flag)
    assert list(served(allocate([inc("A", 1, 100), inc("B", 1, 1000)], eligible, config))) == [expected_served]


@pytest.mark.parametrize("b_deadline, expected", [(30.0, {"A": "R2", "B": "R1"}), (100.0, {"A": "R1", "B": "R2"})])
def test_missed_deadlines_come_before_totals(b_deadline, expected):
    # What: the misses level sits between waits and totals (this matters in soft mode, where late options exist).
    # By hand: A options R1 at 10, R2 at 30. B options R1 at 25, R2 at 40. Option X = (A R1, B R2): total 50.
    #   Option Y = (A R2, B R1): total 55. With B's deadline 30, X misses B (40 > 30) and Y misses nothing, so Y wins
    #   although its total is larger. With B's deadline 100 nobody misses, and X wins on total.
    eligible = {"A": [opt("R1", 10.0), opt("R2", 30.0)], "B": [opt("R1", 25.0), opt("R2", 40.0)]}
    assert served(allocate([inc("A", 1, 100.0), inc("B", 1, b_deadline)], eligible, Config())) == expected


def test_objective_key_by_hand():
    # What: the objective tuple for one complete assignment.
    # By hand: canonical order is C (Critical), G (High, deadline 40), H (High, deadline 50).
    #   C is served with arrival 12, timestamp 2, deadline 11: one miss in class 0, response time 10.
    #   G is served by R2 with arrival 30, timestamp 0, deadline 40: response time 30. H waits (deadline 50).
    #   waits (0,1,0,0); urgency -50; misses (1,0,0,0); totals (10.0, 30.0, 0.0, 0.0); 2 responders committed;
    #   ids (0,R1), (0,R2), waiting.
    incidents = [inc("C", 0, 11.0, 2.0), inc("G", 1, 40.0, 0.0), inc("H", 1, 50.0, 0.0)]
    chosen = {"C": opt("R1", 12.0), "G": opt("R2", 30.0)}
    assert objective_key(chosen, incidents, Config()) == (
        (0, 1, 0, 0), -50.0, (1, 0, 0, 0), (10.0, 30.0, 0.0, 0.0), 2, ((0, "R1"), (0, "R2"), (1, "")))


def test_exact_search_serves_both_where_staged_search_cannot():
    # What: a Critical incident could use R1 (50 s) or R2 (51 s); a High incident can only use R1.
    # By hand: exact search: Critical takes R2, High takes R1, nobody waits. Staged search solves Critical first and
    #   greedily takes R1 (50 < 51), so High has no responder left and waits. This is the cost of staging.
    eligible = {"C": [opt("R1", 50.0), opt("R2", 51.0)], "H": [opt("R1", 5.0)]}
    incidents = [inc("C", 0), inc("H", 1)]
    exact = allocate(incidents, eligible, Config())
    staged = allocate(incidents, eligible, Config(allocation_mode="staged_only"))
    assert (exact.mode, served(exact)) == ("exact", {"C": "R2", "H": "R1"})
    assert (staged.mode, served(staged)) == ("staged", {"C": "R1"})


def test_number_of_complete_assignments_is_counted():
    # What: 5 incidents that can each use any of 5 responders. visited is the number of consistent complete assignments.
    # By hand: choose k incidents that get a responder and give them distinct responders:
    #   sum over k of C(5,k) * P(5,k) = 1 + 25 + 200 + 600 + 600 + 120 = 1546.
    incidents = [inc(f"I{k}", 1) for k in range(5)]
    eligible = {i.id: [opt(f"R{j}", float(j)) for j in range(5)] for i in incidents}
    assert allocate(incidents, eligible, Config()).visited == 1546


def cap_example():
    # I1 {R2, R4}, I2 {R1}, I3 {R3}, I4 {R2, R4}. Complete assignments: (I1, I4) pairs 3 * 3 - 2 clashes = 7, times 2 * 2 = 28.
    incidents = [inc("I1", 1, 10), inc("I2", 1, 20), inc("I3", 1, 30), inc("I4", 1, 40)]
    eligible = {"I1": [opt("R2", 1.0), opt("R4", 2.0)], "I2": [opt("R1", 1.0)], "I3": [opt("R3", 1.0)],
                "I4": [opt("R2", 1.0), opt("R4", 2.0)]}
    return incidents, eligible


def test_cap_boundary_and_modes():
    # What: the cap counts complete assignments. 28 assignments: cap 28 is fine, cap 27 is exceeded.
    # Why: auto falls back to staged, exact_only refuses, staged_only never tries the exact search.
    incidents, eligible = cap_example()
    at_cap = allocate(incidents, eligible, Config(enumeration_cap=28))
    assert (at_cap.mode, at_cap.visited) == ("exact", 28)
    assert allocate(incidents, eligible, Config(enumeration_cap=27)).mode == "staged"
    with pytest.raises(CapExceeded):
        allocate(incidents, eligible, Config(enumeration_cap=27, allocation_mode="exact_only"))
    assert allocate(incidents, eligible, Config(allocation_mode="staged_only")).mode == "staged"


@pytest.mark.parametrize("counts, cap, expected", [
    ([1, 1, 1, 1], 4, 2),      # each incident has 2 values: 2 * 2 = 4 fits, a third would make 8
    ([1, 1, 1, 1], 100, 4),
    ([1, 1, 1, 1], 1, 1),      # a chunk always holds at least one incident
    ([3, 3, 3], 10, 1),        # 4 * 4 = 16 > 10
    ([3, 3, 3], 16, 2),        # 4 * 4 = 16 fits, a third would make 64
])
def test_next_chunk_size(counts, cap, expected):
    # What: how many incidents are solved together in a stage. By hand: multiply (options + 1) until the product passes the cap.
    assert next_chunk_size(counts, cap) == expected


def random_instance(rng):
    incidents = [inc(f"I{k}", rng.randint(0, 3), float(rng.choice([20, 40, 60, 80])), float(rng.choice([0, 5])))
                 for k in range(rng.randint(1, 5))]
    eligible = {i.id: [opt(f"R{j}", float(rng.choice([5, 10, 15, 20, 30, 45, 70])))
                       for j in range(1, 5) if rng.random() < 0.6] for i in incidents}
    return incidents, eligible


def reference_key(ordered, combo, config):
    """The objective written a second time, independently of ers.allocation, for both orders."""
    per_class = []
    for rank in range(4):
        members = [(i, o) for i, o in zip(ordered, combo) if i.rank == rank]
        waiting = [i.deadline for i, o in members if o is None]
        urgency = -min(waiting) if waiting and config.wait_tiebreak_latest_deadline else 0.0
        misses = sum(1 for i, o in members if o is not None and o.arrival > i.deadline + config.deadline_tolerance)
        total = round(sum(o.arrival - i.timestamp for i, o in members if o is not None), config.compare_decimals)
        per_class.append((len(waiting), urgency, misses, total))
    ids = tuple((1, "") if o is None else (0, o.label) for o in combo)
    committed = sum(len(o.members) for o in combo if o is not None)
    if config.objective_order == "priority_major":
        return (tuple(per_class), committed, ids)
    every_waiting = [i.deadline for i, o in zip(ordered, combo) if o is None]
    urgency = -min(every_waiting) if every_waiting and config.wait_tiebreak_latest_deadline else 0.0
    return (tuple(c[0] for c in per_class), urgency, tuple(c[2] for c in per_class), tuple(c[3] for c in per_class),
            committed, ids)


def reference_best(incidents, eligible, config):
    """Try every combination with itertools; return the best assignment and the number of consistent ones."""
    ordered = sorted(incidents, key=lambda i: (i.rank, i.deadline, i.id))
    choices = [[None] + list(eligible[i.id]) for i in ordered]
    best, consistent = None, 0
    for combo in itertools.product(*choices):
        used = [member for o in combo if o is not None for member in o.members]
        if len(used) != len(set(used)):
            continue
        consistent += 1
        key = reference_key(ordered, combo, config)
        if best is None or key < best[0]:
            best = (key, {i.id: o for i, o in zip(ordered, combo) if o is not None})
    return best[1], consistent


@pytest.mark.parametrize("order", ["metric_major", "priority_major"])
@pytest.mark.parametrize("flag", [True, False])
def test_exact_search_matches_a_brute_force_reference(flag, order):
    # What: on 300 random small instances the exact allocator returns the same assignment as an independent brute force,
    #   and visited equals the number of consistent assignments.
    # Why: this is the optimality claim of the exact search. The two implementations share only the specification.
    # By hand: the hand-checkable cases above cover the individual rules; this test covers their interaction.
    config = Config(wait_tiebreak_latest_deadline=flag, objective_order=order)
    rng = random.Random(2024)
    for _ in range(300):
        incidents, eligible = random_instance(rng)
        result = allocate(incidents, eligible, config)
        best, consistent = reference_best(incidents, eligible, config)
        assert result.chosen == best and result.visited == consistent and result.mode == "exact"


@pytest.mark.parametrize("order", ["metric_major", "priority_major"])
def test_every_wait_is_forced_by_shortage(order):
    # What: in the optimum, every eligible responder of a waiting incident is used by an incident of the same or higher priority.
    # Why: this is the 'waiting is never cheaper than a feasible assignment' argument. If an eligible responder were unused,
    #   assigning it would lower the waits. If it were used by a lower-priority incident, swapping would lower the waits of
    #   the higher class.
    rng = random.Random(7)
    for _ in range(300):
        incidents, eligible = random_instance(rng)
        chosen = allocate(incidents, eligible, Config(objective_order=order)).chosen
        holder = {member: next(i for i in incidents if i.id == incident_id)
                  for incident_id, option in chosen.items() for member in option.members}
        for incident in incidents:
            if incident.id in chosen:
                continue
            for option in eligible[incident.id]:
                assert any(m in holder and holder[m].rank <= incident.rank for m in option.members)


def test_staged_search_is_valid_and_exact_for_the_top_class():
    # What: staged results are valid (each responder at most once, options taken from the eligible lists), and the
    #   Critical class is solved exactly: it equals the exact optimum for the Critical incidents alone.
    rng = random.Random(11)
    for _ in range(200):
        incidents, eligible = random_instance(rng)
        staged = allocate(incidents, eligible, Config(allocation_mode="staged_only"))
        responders = [member for o in staged.chosen.values() for member in o.members]
        assert len(responders) == len(set(responders))
        assert all(o in eligible[i] for i, o in staged.chosen.items())
        critical = [i for i in incidents if i.rank == 0]
        exact_critical = allocate(critical, eligible, Config())
        assert {i: o for i, o in staged.chosen.items() if i in {c.id for c in critical}} == exact_critical.chosen


def test_staged_search_with_cap_one_is_the_greedy_baseline():
    # What: with cap 1 every chunk holds one incident, so staging becomes: canonical order, each incident takes the
    #   unused option that arrives first. That is exactly the greedy baseline.
    rng = random.Random(5)
    for _ in range(200):
        incidents, eligible = random_instance(rng)
        staged = allocate(incidents, eligible, Config(allocation_mode="staged_only", enumeration_cap=1))
        assert staged.chosen == greedy_allocate(incidents, eligible, Config()).chosen


def test_priority_major_never_delays_a_critical_incident_for_a_lower_class():
    # What: the same situation as the exact-versus-staged test, under the class-by-class objective.
    # By hand: Critical C can use R1 (50 s) or R2 (51 s); High H can only use R1.
    #   metric_major: waits come first, so C takes R2 and H takes R1: both served, C is 1 s slower.
    #   priority_major: the Critical class is compared completely first (waits, then total time 50 < 51),
    #   so C takes R1 and H waits. A Critical incident is never delayed to spare a lower class a wait.
    eligible = {"C": [opt("R1", 50.0), opt("R2", 51.0)], "H": [opt("R1", 5.0)]}
    incidents = [inc("C", 0), inc("H", 1)]
    assert served(allocate(incidents, eligible, Config(objective_order="metric_major"))) == {"C": "R2", "H": "R1"}
    assert served(allocate(incidents, eligible, Config(objective_order="priority_major"))) == {"C": "R1"}


def test_objective_key_by_hand_priority_major():
    # What: the class-by-class tuple for the assignment of the metric_major example above.
    # By hand: class 0 (C): no wait, urgency 0.0, one miss (12 > 11), total 10.0.
    #   class 1 (G served at 30, H waiting with deadline 50): one wait, urgency -50.0, no miss, total 30.0. Classes 2 and 3 empty.
    incidents = [inc("C", 0, 11.0, 2.0), inc("G", 1, 40.0, 0.0), inc("H", 1, 50.0, 0.0)]
    chosen = {"C": opt("R1", 12.0), "G": opt("R2", 30.0)}
    key = objective_key(chosen, incidents, Config(objective_order="priority_major"))
    assert key == (((0, 0.0, 1, 10.0), (1, -50.0, 0, 30.0), (0, 0.0, 0, 0.0), (0, 0.0, 0, 0.0)),
                   2, ((0, "R1"), (0, "R2"), (1, "")))



# ---------------------------------------------------------------- the optimised search equals the plain one
def plain_search(incidents, eligible, config):
    """The search before the optimisation: objective_key from scratch at every complete assignment."""
    ordered = canonical_order(incidents)
    options = {i.id: sorted(eligible.get(i.id, []), key=option_key) for i in ordered}
    best = {"key": None, "chosen": {}, "visited": 0}

    def extend(index, chosen, used):
        if index == len(ordered):
            best["visited"] += 1
            key = objective_key(chosen, ordered, config)
            if best["key"] is None or key < best["key"]:
                best["key"], best["chosen"] = key, dict(chosen)
            return
        incident = ordered[index]
        for option in options[incident.id]:
            if option.members & used:
                continue
            chosen[incident.id] = option
            extend(index + 1, chosen, used | option.members)
            del chosen[incident.id]
        extend(index + 1, chosen, used)

    extend(0, {}, frozenset())
    return best


@pytest.mark.parametrize("order", ["metric_major", "priority_major"])
@pytest.mark.parametrize("seed", range(40))
def test_optimised_search_equals_plain_search(seed, order):
    # What: Enumeration builds the objective incrementally and compares leaves lazily, for speed. On random problems
    #   (teams of one or two, shared members, ties, waits) it must choose the same assignment with the same objective
    #   and visit exactly as many complete assignments (the cap depends on that number).
    rng = random.Random(seed)
    config = Config(objective_order=order)
    incidents = [inc(f"I{k}", rng.randrange(4), deadline=rng.choice([20.0, 40.0, 60.0]), timestamp=rng.choice([0.0, 5.0]))
                 for k in range(rng.randint(1, 5))]
    responders = [f"R{k}" for k in range(rng.randint(1, 4))]
    eligible = {}
    for incident in incidents:
        options = set()
        for _ in range(rng.randint(0, 3)):
            members = rng.sample(responders, rng.randint(1, min(2, len(responders))))
            options.add(Option(tuple(sorted((Leg(m, 0.0, float(rng.choice([10, 25, 30, 50])), ("A", "B"), 0.3)
                                             for m in members), key=lambda leg: leg.responder_id))))
        eligible[incident.id] = sorted(options, key=option_key)
    enumeration = Enumeration(incidents, eligible, config, cap=None)
    chosen = enumeration.run()
    reference = plain_search(incidents, eligible, config)
    assert chosen == reference["chosen"]
    assert enumeration.best_key == reference["key"] == objective_key(chosen, canonical_order(incidents), config)
    assert enumeration.visited == reference["visited"]


@pytest.mark.parametrize("seed", range(25))
def test_pruned_search_equals_plain_search_on_larger_problems(seed):
    # What: with metric_major, the search skips subtrees that cannot beat the best assignment found so far, and counts
    #   the consistent assignments separately. On larger random problems (up to 8 incidents, many shared responders,
    #   so that skipping happens a lot) it must give the same assignment, objective and count as the plain search,
    #   and exceed a cap exactly when the plain search would.
    rng = random.Random(1000 + seed)
    config = Config(wait_tiebreak_latest_deadline=bool(seed % 2))
    incidents = [inc(f"I{k}", rng.randrange(4), deadline=rng.choice([20.0, 40.0, 60.0]), timestamp=rng.choice([0.0, 5.0]))
                 for k in range(rng.randint(5, 8))]
    responders = [f"R{k}" for k in range(rng.randint(3, 6))]
    eligible = {}
    for incident in incidents:
        options = set()
        for _ in range(rng.randint(0, 4)):
            members = rng.sample(responders, rng.randint(1, 2))
            options.add(Option(tuple(sorted((Leg(m, 0.0, float(rng.choice([10, 25, 30, 50])), ("A", "B"), 0.3)
                                             for m in members), key=lambda leg: leg.responder_id))))
        eligible[incident.id] = sorted(options, key=option_key)
    reference = plain_search(incidents, eligible, config)
    enumeration = Enumeration(incidents, eligible, config, cap=None)
    assert enumeration.run() == reference["chosen"]
    assert enumeration.best_key == reference["key"]
    assert enumeration.visited == reference["visited"]
    with pytest.raises(CapExceeded):
        Enumeration(incidents, eligible, config, cap=reference["visited"] - 1).run()
    assert Enumeration(incidents, eligible, config, cap=reference["visited"]).run() == reference["chosen"]


def test_pruning_keeps_a_later_assignment_that_only_wins_on_the_ids():
    # What: a subtree may only be skipped when its bound is strictly worse than the best; on an equal bound the ids
    #   can still decide. By hand: I1 has R2 (10 s) before R1 (12 s); I2 has R2 (18 s) and R1 (20 s).
    #   First found: I1=R2, I2=R1, total 30. Later: I1=R1, I2=R2, also total 30, same waits, misses and responders,
    #   but ids (R1, R2) < (R2, R1), so the later one is the optimum. Its subtree has bound total 12 + 18 = 30 and
    #   2 responders, equal to the best: it must not be skipped.
    incidents = [inc("I1", 1), inc("I2", 1)]
    eligible = {"I1": [opt("R2", 10.0), opt("R1", 12.0)], "I2": [opt("R2", 18.0), opt("R1", 20.0)]}
    assert served(allocate(incidents, eligible, Config())) == {"I1": "R1", "I2": "R2"}
