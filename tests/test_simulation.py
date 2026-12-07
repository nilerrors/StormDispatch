import pytest

from ers.belief_model import BeliefModel
from ers.config import Config
from ers.eligibility import build_options
from ers.routing import RouteOracle
from ers.releases import CsvReplay
from ers.simulation import run_simulation
from ers.state import IncidentState
from tests.builders import LINE, incident_line, make_world, responder_line, simulate


def entries(result):
    """(incident, responder, start, arrival, path) in order of start."""
    ordered = sorted(result.started, key=lambda a: (a.start, a.incident_id))
    return [(a.incident_id, a.responder_id, a.start, a.arrival, a.path) for a in ordered]


def test_csv_replay_releases_each_incident_once_in_order(scenario1):
    # What: the replay follows the generator's rule: incidents with timestamp <= t, each once, times nondecreasing.
    # By hand: Scenario 1 timestamps are 0 (four incidents), 50 (two), 60 (one).
    replay = CsvReplay(scenario1.incidents)
    assert [i.id for i in replay.release_until(0.0)] == ["I1", "I2", "I3", "I4"]
    assert replay.release_until(0.0) == []
    assert [i.id for i in replay.release_until(55.0)] == ["I5", "I6"]
    assert replay.unreleased() == 1
    assert [i.id for i in replay.release_until(1000.0)] == ["I7"]
    with pytest.raises(ValueError):
        replay.release_until(999.0)     # time may not go back


def test_planning_scenario_must_not_contain_incidents(tmp_path):
    # What: run_simulation refuses a scenario that still holds incidents. Why: this is the structural no-future guarantee.
    world = make_world(tmp_path, LINE, responder_lines=[responder_line("R1", "A")], incident_lines=[incident_line("I1", "B")])
    with pytest.raises(ValueError):
        run_simulation(world.scenario.incidents, world.scenario, world.oracle, world.config)


def test_busy_responder_serves_a_second_incident_after_the_first(tmp_path):
    # What: R1 serves I1, and I2 is assigned to R1 in advance and starts when R1 is free.
    # By hand: I1 at B: start 0, A to B 10 s, arrival 10, handling 100, so R1 is free at 110 at B.
    #   I2 at C appears at 3 and is released at the 60 s tick. R1 is busy until 110, B to C 10 s: provisional start 110,
    #   arrival 120. Moments with open incidents: 0 (I1), 60 (I2 released) and 110 (R1 free, I2 starts).
    world = make_world(tmp_path, LINE, responder_lines=[responder_line("R1", "A")],
                       incident_lines=[incident_line("I1", "B", timestamp=0, duration=100),
                                       incident_line("I2", "C", timestamp=3, deadline=500)])
    result = simulate(world)
    assert entries(result) == [("I1", "R1", 0.0, 10.0, ("A", "B")), ("I2", "R1", 110.0, 120.0, ("B", "C"))]
    assert [m.time for m in result.moments] == [0.0, 60.0, 110.0]
    assert result.moments[1].chosen == {"I2": ("R1", 110.0)}     # provisional at time 60, started at time 110


def test_incident_waits_for_the_only_responder(tmp_path):
    # What: two incidents at the same time, one responder. The Critical one is served, the High one waits and is served later.
    # By hand: I1 (Critical, B): start 0, arrival 10, free at 15 at B. I2 (High, C) waits at time 0, then at 15 gets
    #   start 15 and B to C 10 s: arrival 25 (deadline 100 is fine).
    world = make_world(tmp_path, LINE, responder_lines=[responder_line("R1", "A")],
                       incident_lines=[incident_line("I1", "B", "Critical"), incident_line("I2", "C", "High")])
    result = simulate(world)
    assert result.moments[0].waiting == ("I2",)
    assert [(m.time) for m in result.moments] == [0.0, 15.0]
    assert entries(result)[1][:4] == ("I2", "R1", 15.0, 25.0)


def test_unhandled_when_the_deadline_can_no_longer_be_met(tmp_path):
    # What: I2 is eligible at time 0 (arrival exactly 20 = deadline) but must wait; at time 15 it is too late.
    # By hand: at time 0 R1 at A reaches C in 20 s: eligible (20 <= 20). R1 serves I1 and is at B from 15.
    #   At 15: arrival 15 + 10 = 25 > 20, so no option: UNHANDLED at time 15, reason DEADLINE.
    world = make_world(tmp_path, LINE, responder_lines=[responder_line("R1", "A")],
                       incident_lines=[incident_line("I1", "B", "Critical"), incident_line("I2", "C", "High", deadline=20)])
    record = simulate(world).records["I2"]
    assert (record.state, record.unhandled_at, record.unhandled_reason) == (IncidentState.UNHANDLED, 15.0, "DEADLINE")


def test_soft_mode_serves_the_late_incident(tmp_path):
    # What: the same situation in soft mode: I2 is served late instead of being dropped.
    world = make_world(tmp_path, LINE, config=Config(deadline_mode="soft"), responder_lines=[responder_line("R1", "A")],
                       incident_lines=[incident_line("I1", "B", "Critical"), incident_line("I2", "C", "High", deadline=20)])
    result = simulate(world)
    assert result.records["I2"].state is IncidentState.STARTED
    assert entries(result)[1][3] == 25.0


def test_unhandled_at_once_without_capability_or_route(tmp_path):
    # What: an incident nobody can serve is marked unhandled as soon as it is released, with the right reason.
    # By hand: timestamps 4 and 6 are both released at the 60 s tick.
    world = make_world(tmp_path, LINE, nodes=["A", "B", "C", "Z"], responder_lines=[responder_line("R1", "A")],
                       incident_lines=[incident_line("I1", "B", capability="Y", timestamp=4),
                                       incident_line("I2", "Z", timestamp=6)])
    records = simulate(world).records
    assert (records["I1"].released_at, records["I1"].unhandled_at, records["I1"].unhandled_reason) == (60.0, 60.0, "NO_CAPABLE")
    assert (records["I2"].released_at, records["I2"].unhandled_at, records["I2"].unhandled_reason) == (60.0, 60.0, "NO_ROUTE")


def test_no_incidents_gives_an_empty_run(tmp_path):
    # What: a scenario with no incidents runs to an empty plan. Why: a legal edge case.
    world = make_world(tmp_path, LINE, incident_lines=[])
    result = simulate(world)
    assert result.started == [] and result.records == {} and result.moments == []


def test_scenario1_full_plan(scenario1):
    # What: the whole plan for Scenario 1 with the traffic effect switched off (all traffic multipliers 1.0).
    # Why: a complete hand-checkable run. Times use free-flow times for roads without reports.
    # By hand:
    #   t=0 : I4 (Critical, deadline 60) only R2 can make it: H1 to N2 721/15 = 48.067. I2 (Critical): R1 N1, H1, N2 =
    #         30.533 + 48.067 = 78.6. I1 (High, Medical): R2 is taken, R4 is busy until 10 and goes N3 to N4 51.6: start 10,
    #         arrival 61.6. I3 (High): R3 N2, H1, N4, N3 = 48.067 + 11.333 + 51.6 = 111.0.
    #   t=50: I6 (High, First aid at N1, deadline 140) and I5 (High, Rescue at N1, deadline 200). I6 has the earlier deadline
    #         so it chooses first: R4 is free at 61.6 + 10 = 71.6 at N4 and goes N4, H1, N1 = 11.333 + 30.533 = 41.867,
    #         arrival 113.467. I5 needs R1, free at 78.6 + 30 = 108.6 at N2: N2 to N1 is a reported road (all three say Congested),
    #         about 1.5 times 51.667 = 77.3 s, arrival about 185.9.
    #   t=60: I7 (High, Traffic control at H1) needs R3, free at 111 + 20 = 131 at N3: N3 to H1 is excluded (P(Blocked) 0.998),
    #         so N3, N4, H1 = 51.6 + 11.333 = 62.933, arrival 193.933 <= 200.
    config = Config(traffic_multipliers={"Low": 1.0, "Medium": 1.0, "High": 1.0})
    planning = scenario1.without_incidents()
    beliefs = BeliefModel(planning, config)
    result = run_simulation(scenario1.incidents, planning, RouteOracle(planning, beliefs), config)
    by_incident = {e[0]: e for e in entries(result)}
    expected = {
        "I4": ("R2", 0.0, 48.0667, ("H1", "N2")),
        "I2": ("R1", 0.0, 78.6, ("N1", "H1", "N2")),
        "I3": ("R3", 0.0, 111.0, ("N2", "H1", "N4", "N3")),
        "I1": ("R4", 10.0, 61.6, ("N3", "N4")),
        "I6": ("R4", 71.6, 113.4667, ("N4", "H1", "N1")),
        "I5": ("R1", 108.6, 185.947, ("N2", "N1")),
        "I7": ("R3", 131.0, 193.9333, ("N3", "N4", "H1")),
    }
    assert set(by_incident) == set(expected)
    for incident_id, (responder, start, arrival, path) in expected.items():
        _, got_responder, got_start, got_arrival, got_path = by_incident[incident_id]
        assert (got_responder, got_path) == (responder, path)
        assert got_start == pytest.approx(start, abs=1e-3) and got_arrival == pytest.approx(arrival, abs=1e-3)
    assert all(record.state is IncidentState.STARTED for record in result.records.values())


def test_scenario1_with_the_default_traffic_effect_loses_i7(scenario1):
    # What: with the default traffic multipliers (1.0 / 1.1 / 1.25) Scenario 1 has one unhandled incident, I7.
    # Why: it shows how an assumed multiplier can decide an incident. This is the sensitivity the statistics must admit.
    # By hand: I7 (Traffic control at H1, deadline 200) can only be served by R3. R3 first serves I3 (arrival 111.92) and is
    #   free at 111.92 + 20 = 131.92 at N3. N3 to H1 is excluded (P(Blocked) 0.998), so R3 must go N3, N4, H1.
    #   The observed traffic on N3 to N4 is mostly Medium (multiplier 1.102, cost 56.86) and on N4 to H1 mostly High
    #   (multiplier 1.199, cost 13.59): arrival 131.92 + 70.45 = 202.37 > 200. Without the traffic effect it is
    #   131 + 62.93 = 193.93 and I7 is served. I7 is marked unhandled at its own timestamp, 60.
    config = Config()
    planning = scenario1.without_incidents()
    result = run_simulation(scenario1.incidents, planning, RouteOracle(planning, BeliefModel(planning, config)), config)
    record = result.records["I7"]
    assert (record.state, record.unhandled_reason, record.unhandled_at) == (IncidentState.UNHANDLED, "DEADLINE", 60.0)
    by_incident = {e[0]: e for e in entries(result)}
    assert by_incident["I4"][3] == pytest.approx(48.265, abs=1e-3) and by_incident["I3"][3] == pytest.approx(111.92, abs=1e-3)
    assert by_incident["I5"][3] == pytest.approx(186.879, abs=1e-3)


def test_scenario2_responder_is_already_at_the_incident(scenario2):
    # What: in Scenario 2, I12 (Rescue at N5, deadline 90) is served by R6 with a ONE-NODE path.
    # Why: shows the single-node path in real data, and that a responder moved by earlier work can already be in place.
    # By hand: R6 starts at N6 and serves I6 at N5 first: N6 to N5 is 25.53 s on a road with reports, arrival 34.53,
    #   handling 45 s, so R6 is free at 79.53 and is still at N5, where I12 (appears at 60) is. Arrival 79.53 <= 90.
    # Release step 10: every Scenario 2 timestamp is a multiple of 10 s, so each incident is released at its timestamp.
    #   With the default 60 s, I8 and I12 are released too late for their tight deadlines (see the next test).
    config = Config(release_step=10.0)
    planning = scenario2.without_incidents()
    result = run_simulation(scenario2.incidents, planning, RouteOracle(planning, BeliefModel(planning, config)), config)
    i12 = next(a for a in result.started if a.incident_id == "I12")
    assert i12.responder_id == "R6" and i12.path == ("N5",)
    assert i12.start == i12.arrival == pytest.approx(79.5, abs=0.1)


@pytest.mark.parametrize("pricing", ["free_flow", "expected_evidence_only", "expected_all"])
@pytest.mark.parametrize("deadline_mode", ["hard", "soft"])
@pytest.mark.parametrize("number", [1, 2, 3])
def test_every_incident_ends_in_a_final_state_and_unhandled_stays_unhandled(number, deadline_mode, pricing, scenario1, scenario2, scenario3):
    # What: on all three scenarios, every incident ends STARTED or UNHANDLED, and an incident that was marked unhandled
    #   would never have become eligible at any LATER decision moment (checked with the real eligibility code).
    # Why: this is the permanence property behind the rule that UNHANDLED is final. It holds because after an incident is
    #   known, a responder's own later assignments can only make it worse placed for that incident (triangle inequality
    #   and non-negative handling time). It does NOT hold for changes made before the incident was known (see I12 above).
    # By hand: nothing to derive; the argument is in the comment above.
    scenario = {1: scenario1, 2: scenario2, 3: scenario3}[number]
    config = Config(deadline_mode=deadline_mode, pricing_mode=pricing)
    planning = scenario.without_incidents()
    oracle = RouteOracle(planning, BeliefModel(planning, config))
    result = run_simulation(scenario.incidents, planning, oracle, config)
    assert all(r.state in (IncidentState.STARTED, IncidentState.UNHANDLED) for r in result.records.values())
    if deadline_mode == "soft":
        assert all(r.unhandled_reason in (None, "NO_ROUTE", "NO_CAPABLE") for r in result.records.values())
    for record in result.records.values():
        if record.state is not IncidentState.UNHANDLED:
            continue
        for moment in result.moments:
            if moment.time > record.unhandled_at:
                options, _ = build_options(moment.time, record.incident, list(moment.responders), oracle, config)
                assert options == [], f"{record.incident.id} became eligible again at {moment.time}"


def test_runs_are_deterministic(scenario3):
    # What: two runs give identical results. Why: ties are broken by fixed rules, never by chance.
    config = Config()
    planning = scenario3.without_incidents()
    first = run_simulation(scenario3.incidents, planning, RouteOracle(planning, BeliefModel(planning, config)), config)
    second = run_simulation(scenario3.incidents, planning, RouteOracle(planning, BeliefModel(planning, config)), config)
    assert first.started == second.started


# ------------------------------------------------------------------ allocation inside whole runs
from ers import planner  # noqa: E402
from ers.allocation import allocate, objective_key  # noqa: E402
from ers.simulation import initial_responder_states  # noqa: E402
from tests.baselines import greedy_allocate  # noqa: E402

FORK = [("A", "B", 300, 30), ("B", "A", 300, 30), ("B", "C", 600, 30), ("C", "B", 600, 30)]   # A to B 10 s, B to C 20 s


def fork_world(tmp_path):
    # R1 at A can do X and Y. R2 at C can only do X. I1 (Critical, X) is at B. I2 (High, Y) is at A with deadline 20.
    return make_world(tmp_path, FORK, responder_lines=[responder_line("R1", "A", "X;Y"), responder_line("R2", "C", "X")],
                      incident_lines=[incident_line("I1", "B", "Critical", "X", deadline=100),
                                      incident_line("I2", "A", "High", "Y", deadline=20)])


def test_exact_allocation_serves_both_incidents_where_greedy_drops_one(tmp_path, monkeypatch):
    # What: a whole run where the greedy baseline fails an incident and the CSP serves both.
    # By hand: I1 can be served by R1 (A to B, 10 s) or R2 (C to B, 20 s). I2 needs Y, so only R1, and R1 is already at A.
    #   CSP: I1 gets R2 (arrival 20), I2 gets R1 (one-node path, arrival 0): both served at time 0.
    #   Greedy: Critical I1 takes the nearer R1 (arrival 10). I2 waits for R1, which is free at 10 + 5 = 15 at B, and
    #   B to A takes 10 s: arrival 25 > 20, so I2 is UNHANDLED (DEADLINE) at time 15.
    world = fork_world(tmp_path)
    result = simulate(world)
    assert entries(result) == [("I1", "R2", 0.0, 20.0, ("C", "B")), ("I2", "R1", 0.0, 0.0, ("A",))]
    monkeypatch.setattr(planner, "allocate", greedy_allocate)
    baseline = simulate(world)
    assert entries(baseline) == [("I1", "R1", 0.0, 10.0, ("A", "B"))]
    assert (baseline.records["I2"].unhandled_reason, baseline.records["I2"].unhandled_at) == ("DEADLINE", 15.0)


@pytest.mark.parametrize("number", [1, 2, 3])
def test_first_decision_is_at_least_as_good_as_greedy(number, scenario1, scenario2, scenario3):
    # What: at the first decision moment of each real scenario, the CSP's assignment is never worse than the greedy one
    #   by the objective. Why: this is optimality on real data (the two are equal in all three scenarios).
    scenario = {1: scenario1, 2: scenario2, 3: scenario3}[number]
    config = Config()
    planning = scenario.without_incidents()
    oracle = RouteOracle(planning, BeliefModel(planning, config))
    states = list(initial_responder_states(planning).values())
    first = scenario.incidents[0].timestamp
    incidents = [i for i in scenario.incidents if i.timestamp == first]
    eligible = {}
    for incident in incidents:
        options, _ = build_options(first, incident, states, oracle, config)
        if options:
            eligible[incident.id] = options
    candidates = [i for i in incidents if i.id in eligible]
    ordered = sorted(candidates, key=lambda i: (i.rank, i.deadline, i.id))
    exact = allocate(candidates, eligible, config)
    greedy = greedy_allocate(candidates, eligible, config)
    assert objective_key(exact.chosen, ordered, config) <= objective_key(greedy.chosen, ordered, config)


def test_search_sizes_on_the_real_scenarios(scenario1, scenario2, scenario3):
    # What: every decision moment of the three real scenarios is solved exactly and stays far below the cap.
    # By hand (Scenario 1, time 0): I1 can use R2 or R4, I2 only R1, I3 only R3, I4 only R2 (R4 is too late for it).
    #   (I1, I4) can be (wait, wait), (wait, R2), (R2, wait), (R4, wait), (R4, R2) = 5, times 2 for I2, times 2 for I3 = 20.
    for scenario, biggest in ((scenario1, 20), (scenario2, None), (scenario3, None)):
        config = Config()
        planning = scenario.without_incidents()
        result = run_simulation(scenario.incidents, planning, RouteOracle(planning, BeliefModel(planning, config)), config)
        assert {m.mode for m in result.moments} == {"exact"}
        assert max(m.visited for m in result.moments) < config.enumeration_cap
        if biggest is not None:
            assert result.moments[0].visited == biggest


def test_unhandled_incidents_do_not_disturb_the_allocation(tmp_path):
    # What: an incident nobody can serve (here: no responder has capability Y) must not influence who is served among the others.
    # Why: it would wait in every candidate assignment, and if it were passed to the allocator its early deadline would
    #   hide the urgency tie-break (which looks at the waiting incident with the earliest deadline).
    # By hand: R1 at A can serve IA (at C, deadline 20, A to C takes exactly 20 s) or IB (at B, deadline 1000, 10 s), not both at once.
    #   Urgency says the incident with the later deadline waits, so IA goes first: arrival 20, R1 free at 25 at C.
    #   IB then starts at 25: C to B is 10 s, arrival 35 <= 1000. Without urgency, IB would go first (smaller arrival) and
    #   IA, reached at 25, would be lost. IU (capability Y, deadline 5) is unhandled at time 0 with reason NO_CAPABLE.
    world = make_world(tmp_path, LINE, responder_lines=[responder_line("R1", "A")],
                       incident_lines=[incident_line("IA", "C", deadline=20), incident_line("IB", "B", deadline=1000),
                                       incident_line("IU", "B", capability="Y", deadline=5)])
    result = simulate(world)
    assert entries(result) == [("IA", "R1", 0.0, 20.0, ("A", "B", "C")), ("IB", "R1", 25.0, 35.0, ("C", "B"))]
    assert (result.records["IU"].unhandled_reason, result.records["IU"].unhandled_at) == ("NO_CAPABLE", 0.0)


def test_class_by_class_objective_gives_the_greedy_result_in_the_fork_world(tmp_path):
    # What: in the fork world, priority_major sends R1 to the Critical incident I1 (arrival 10 instead of 20), so I2 loses.
    # Why: this is the price of never delaying a Critical incident: the exact allocator then behaves like greedy here.
    # By hand: see the fork-world test above. I1 takes R1 (A to B, arrival 10); R1 is free at 15 at B; I2 would arrive at 25 > 20.
    world = fork_world(tmp_path)
    world.config = Config(objective_order="priority_major")
    result = simulate(world)
    assert entries(result) == [("I1", "R1", 0.0, 10.0, ("A", "B"))]
    assert result.records["I2"].unhandled_reason == "DEADLINE"

