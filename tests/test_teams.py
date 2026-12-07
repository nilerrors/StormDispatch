"""Multi-skill incidents served by teams (Assignment 2).

Rules under test (see ers/eligibility.py):
  - an incident lists several skills ('X;Y'); all of them must be on scene before work starts;
  - a team is a minimal set of responders whose skills together cover the incident;
  - the team arrival is the LAST member arrival: response time, the deadline and the work start use it;
  - every member is free again at team arrival + duration;
  - no responder is in two teams at the same decision moment.

Every world below is the line A - B - C of tests/builders.py: each road takes 10 s, so A to B is 10 s, A to C 20 s.
"""
from ers.allocation import allocate
from ers.config import Config
from ers.eligibility import DEADLINE, NO_CAPABLE, build_options
from ers.plan_io import plan_entries
from ers.state import ResponderState
from ers.stats import compute_statistics, format_statistics
from ers.validator import validate
from tests.builders import LINE, incident_line, leg, make_incident, make_world, responder_line, simulate, team


def responder(responder_id, position, skills, free_at=0.0):
    return ResponderState(responder_id, frozenset(skills.split(";")), position, free_at)


def labels(options):
    return [option.label for option in options]


# ---------------------------------------------------------------- loading
def test_required_skills_are_split_on_semicolons(tmp_path):
    # What: 'X;Y' in required_capability becomes the set {X, Y}. Why: the new data lists several skills per incident.
    world = make_world(tmp_path, LINE, incident_lines=[incident_line("I1", "B", capability="X;Y")])
    assert world.scenario.incidents[0].capabilities == frozenset({"X", "Y"})


# ---------------------------------------------------------------- eligibility: which teams are built
def test_teams_are_minimal_and_a_full_cover_is_a_team_of_one(tmp_path):
    # What: I1 at B needs X and Y. R3 has both; R1 has X, R2 has Y.
    # By hand: minimal covers are {R3} and {R1, R2}. {R1, R3} and {R2, R3} are not minimal (R3 alone covers).
    #   All arrive at B after 10 s (A to B, C to B), so both teams arrive at 10; the single comes first (fewer members).
    world = make_world(tmp_path, LINE)
    responders = [responder("R1", "A", "X"), responder("R2", "C", "Y"), responder("R3", "A", "X;Y")]
    options, reason = build_options(0.0, make_incident(skills="X;Y"), responders, world.oracle, world.config)
    assert reason is None and labels(options) == ["R3", "R1+R2"]


def test_without_teams_only_a_full_cover_is_eligible(tmp_path):
    # What: allow_teams false gives the Assignment 1 rule: one responder must have every skill.
    config = Config(allow_teams=False)
    world = make_world(tmp_path, LINE, config=config)
    responders = [responder("R1", "A", "X"), responder("R2", "C", "Y"), responder("R3", "A", "X;Y")]
    options, _ = build_options(0.0, make_incident(skills="X;Y"), responders, world.oracle, config)
    assert labels(options) == ["R3"]
    options, reason = build_options(0.0, make_incident(skills="X;Y"), responders[:2], world.oracle, config)
    assert (options, reason) == ([], NO_CAPABLE)


def test_max_team_options_cuts_teams_but_keeps_singles(tmp_path):
    # What: with max_team_options 0 the pair {R1, R2} is dropped, the single R3 stays.
    config = Config(max_team_options=0)
    world = make_world(tmp_path, LINE, config=config)
    responders = [responder("R1", "A", "X"), responder("R2", "C", "Y"), responder("R3", "A", "X;Y")]
    options, _ = build_options(0.0, make_incident(skills="X;Y"), responders, world.oracle, config)
    assert labels(options) == ["R3"]


def test_team_arrival_is_the_last_member_arrival(tmp_path):
    # What: I1 at C needs X and Y. R1 (X) drives A to C: 20 s. R2 (Y) is already at C: 0 s.
    # By hand: legs arrive at 20 and 0; work starts when both are there, so the team arrival is 20.
    world = make_world(tmp_path, LINE)
    options, _ = build_options(0.0, make_incident(location="C", skills="X;Y"),
                               [responder("R1", "A", "X"), responder("R2", "C", "Y")], world.oracle, world.config)
    assert labels(options) == ["R1+R2"]
    assert [(l.responder_id, l.arrival) for l in options[0].legs] == [("R1", 20.0), ("R2", 0.0)]
    assert (options[0].start, options[0].arrival) == (0.0, 20.0)


def test_hard_deadline_applies_to_the_last_member(tmp_path):
    # What: the same team with deadline 15: R2 is on time (0) but R1 arrives at 20 > 15, so the team is late.
    world = make_world(tmp_path, LINE)
    options, reason = build_options(0.0, make_incident(location="C", skills="X;Y", deadline=15.0),
                                    [responder("R1", "A", "X"), responder("R2", "C", "Y")], world.oracle, world.config)
    assert (options, reason) == ([], DEADLINE)


def test_no_capable_when_the_skills_together_do_not_cover(tmp_path):
    # What: I1 needs X and Z; R1 has X and R2 has Y, so even together they cannot resolve it.
    world = make_world(tmp_path, LINE)
    options, reason = build_options(0.0, make_incident(skills="X;Z"),
                                    [responder("R1", "A", "X"), responder("R2", "C", "Y")], world.oracle, world.config)
    assert (options, reason) == ([], NO_CAPABLE)


# ---------------------------------------------------------------- allocation
def test_teams_do_not_share_members():
    # What: Critical C can only use the team R1+R2; High H can only use R2. R2 cannot be in both.
    # By hand: priority is lexicographic, so C gets the team and H waits.
    eligible = {"C": [team(leg("R1", 10.0), leg("R2", 10.0))], "H": [team(leg("R2", 5.0))]}
    incidents = [make_incident("C", rank=0), make_incident("H", rank=1)]
    assert {i: o.label for i, o in allocate(incidents, eligible, Config()).chosen.items()} == {"C": "R1+R2"}


def test_equal_arrival_prefers_fewer_members():
    # What: R3 alone and the team R1+R2 both arrive at 10. By hand: response times tie, so the objective's
    #   'responders committed' term (1 < 2) picks R3 and keeps R1 and R2 free.
    eligible = {"I1": [team(leg("R1", 10.0), leg("R2", 10.0)), team(leg("R3", 10.0))]}
    assert allocate([make_incident("I1")], eligible, Config()).chosen["I1"].label == "R3"


def test_a_faster_team_beats_a_slow_single():
    # What: R3 alone arrives at 50 (busy, far away); the team arrives at 10. By hand: total response time 10 < 50.
    eligible = {"I1": [team(leg("R3", 50.0)), team(leg("R1", 10.0), leg("R2", 8.0))]}
    assert allocate([make_incident("I1")], eligible, Config()).chosen["I1"].label == "R1+R2"


# ---------------------------------------------------------------- simulation, plan, validator, statistics
def team_world(tmp_path, second_incident=True):
    # R1 (X) at A, R2 (Y) at C. I1 at C needs X and Y, appears at 0, duration 100.
    # I2 at C needs only Y, appears at 1 and is released at the 60 s tick: R2 is the only one with Y.
    incidents = [incident_line("I1", "C", capability="X;Y", timestamp=0, duration=100)]
    if second_incident:
        incidents.append(incident_line("I2", "C", capability="Y", timestamp=1, duration=5, deadline=500))
    return make_world(tmp_path, LINE, responder_lines=[responder_line("R1", "A", "X"), responder_line("R2", "C", "Y")],
                      incident_lines=incidents)


def test_every_member_is_free_after_the_work_not_after_its_own_arrival(tmp_path):
    # By hand: I1: R1 leaves A at 0 and arrives at 20; R2 is on scene at 0. Work runs 20 to 120, so both are free at 120.
    #   I2 (released at 60) needs R2: R2 may leave only at 120, not at 0 + 100 = 100 as its own arrival would suggest.
    #   R2 is already at C: arrival 120.
    result = simulate(team_world(tmp_path))
    entries = sorted((a.incident_id, a.responder_id, a.start, a.arrival, a.path) for a in result.started)
    assert entries == [("I1", "R1", 0.0, 20.0, ("A", "B", "C")),
                       ("I1", "R2", 0.0, 0.0, ("C",)),
                       ("I2", "R2", 120.0, 120.0, ("C",))]


def test_plan_has_one_entry_per_member(tmp_path):
    # What: plan.json keeps the Assignment 1 format; I1's team appears as two entries with the same incident_id.
    plan = plan_entries(simulate(team_world(tmp_path)).started)
    assert sorted((e["incident_id"], e["responder_id"]) for e in plan) == [("I1", "R1"), ("I1", "R2"), ("I2", "R2")]


def test_validator_accepts_the_team_plan_and_uses_the_last_arrival(tmp_path):
    world = team_world(tmp_path)
    report = validate(world.scenario, world.beliefs, plan_entries(simulate(world).started), None, world.config)
    assert report.ok and report.arrivals == {"I1": 20.0, "I2": 120.0}


def test_validator_rejects_a_team_that_misses_a_skill(tmp_path):
    # What: drop R1 from I1. R2 alone lacks X, so V04.
    world = team_world(tmp_path)
    plan = [e for e in plan_entries(simulate(world).started) if not (e["incident_id"] == "I1" and e["responder_id"] == "R1")]
    assert "V04" in validate(world.scenario, world.beliefs, plan, None, world.config).codes()


def test_validator_rejects_the_same_member_twice_on_one_incident(tmp_path):
    world = team_world(tmp_path)
    plan = plan_entries(simulate(world).started)
    plan.append(dict(next(e for e in plan if e["incident_id"] == "I1" and e["responder_id"] == "R2")))
    assert "V03" in validate(world.scenario, world.beliefs, plan, None, world.config).codes()


def test_validator_free_time_waits_for_the_whole_team(tmp_path):
    # What: R2 leaves for I2 at 100. With its own arrival (0) + 100 that would look fine, but the team only arrives at
    #   20, so R2 is busy until 120: V10.
    world = team_world(tmp_path)
    plan = plan_entries(simulate(world).started)
    for entry in plan:
        if entry["incident_id"] == "I2":
            entry["time"] = 100.0
    assert "V10" in validate(world.scenario, world.beliefs, plan, None, world.config).codes()


def test_statistics_count_incidents_not_entries(tmp_path):
    # By hand: one incident, two entries. Handled 1, responders used 2, response time = last arrival 20 - 0 = 20.
    #   R2 waits on scene from 0 to 20 for R1: 20 s of teammate wait. One team, size 2.
    world = team_world(tmp_path, second_incident=False)
    result = simulate(world)
    stats = compute_statistics(result.started, result.records, world.beliefs, world.config)
    assert (stats.handled, stats.responders_used, stats.average_response_time) == (1, 2, 20.0)
    assert (stats.team_incidents, stats.largest_team, stats.teammate_wait_total) == (1, 2, 20.0)
    text = format_statistics(stats, world.config)
    assert "* Incidents served by a team: 1 (largest team: 2)" in text
    report = validate(world.scenario, world.beliefs, plan_entries(result.started), text, world.config)
    assert report.ok    # the validator's own recomputation agrees with statistics.txt (no V13)
