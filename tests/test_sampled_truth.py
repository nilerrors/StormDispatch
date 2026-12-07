import ast
import math
import random
from pathlib import Path

import pytest

import ers
import run
from ers.belief_model import BeliefModel
from ers.config import Config
from ers.pipeline import plan_scenario
from ers.state import StartedAssignment
from evaluation.sampled_truth import (TrueWorld, evaluate_plan, replay_entry, sample_from, sample_world)
from tests.builders import DEFAULT_CPT, LINE, incident_line, make_world, responder_line

ONES = {"Low": 1.0, "Medium": 1.0, "High": 1.0}


def test_sample_from_by_hand():
    # What: a uniform draw is turned into a value by walking the cumulative probabilities.
    # By hand: distribution (Open 0.2, Congested 0.3, Blocked 0.5) has cumulative 0.2, 0.5, 1.0. A draw of 0.1 is below 0.2: Open.
    #   0.25 is below 0.5: Congested. 0.5 is not below 0.5 (the test is strict): Blocked. 0.999 is Blocked.
    distribution = {"Open": 0.2, "Congested": 0.3, "Blocked": 0.5}
    assert [sample_from(distribution, d) for d in (0.0, 0.1, 0.25, 0.5, 0.999)] == ["Open", "Open", "Congested", "Blocked", "Blocked"]


def test_sampled_frequencies_follow_the_posterior(scenario1):
    # What: 20000 draws for the Scenario 1 road N1 to N2 reproduce its posterior (0.0143, 0.4588, 0.5269) within 3 standard errors.
    # By hand: standard error of a frequency is sqrt(p (1 - p) / n), about 0.0035 for p = 0.5 and n = 20000.
    posterior = BeliefModel(scenario1, Config()).belief(("N1", "N2")).posterior
    rng = random.Random(1)
    draws = [sample_from(posterior, rng.random()) for _ in range(20000)]
    for status, probability in posterior.items():
        error = 3 * math.sqrt(probability * (1 - probability) / 20000)
        assert abs(draws.count(status) / 20000 - probability) <= error


def test_worlds_depend_only_on_the_seed_and_the_posteriors(scenario1):
    # What: the same seed gives the same worlds; a different seed gives different ones; and the worlds do not change with the
    #   pricing mode (statuses are drawn from posteriors, which pricing does not touch), so comparisons are paired.
    # Also: asking for sampled traffic adds traffic levels but leaves the sampled statuses unchanged.
    first = sample_world(BeliefModel(scenario1, Config()), random.Random(5), False)
    again = sample_world(BeliefModel(scenario1, Config(pricing_mode="expected_all")), random.Random(5), False)
    other = sample_world(BeliefModel(scenario1, Config()), random.Random(6), False)
    with_traffic = sample_world(BeliefModel(scenario1, Config()), random.Random(5), True)
    assert first.statuses == again.statuses and first.statuses != other.statuses
    assert with_traffic.statuses == first.statuses and set(with_traffic.traffic_levels) == set(first.statuses)
    assert first.traffic_levels is None


def line_assignment():
    return StartedAssignment("R1", "I1", 0.0, 20.0, ("A", "B", "C"), 0.3)


def test_replay_of_one_entry_by_hand(tmp_path):
    # What: one plan entry replayed in three explicit worlds. Path A, B, C: each road is 10 s free flow.
    # By hand: all Open: arrival 20 (deadline 22: met). B to C Congested: 10 + 15 = 25 (late). B to C Blocked: failed.
    world = make_world(tmp_path, LINE, config=Config(traffic_multipliers=ONES),
                       responder_lines=[responder_line("R1", "A")], incident_lines=[incident_line("I1", "C", deadline=22)])
    incident = world.scenario.incidents[0]

    def replay(status_bc):
        statuses = {("A", "B"): "Open", ("B", "A"): "Open", ("B", "C"): status_bc, ("C", "B"): "Open"}
        return replay_entry(line_assignment(), incident, TrueWorld(statuses, None), world.beliefs, world.config)

    assert (replay("Open").passable, replay("Open").arrival, replay("Open").met) == (True, 20.0, True)
    assert (replay("Congested").passable, replay("Congested").arrival, replay("Congested").met) == (True, 25.0, False)
    blocked = replay("Blocked")
    assert (blocked.passable, blocked.arrival, blocked.met) == (False, math.inf, False)


def test_all_open_world_reproduces_the_plan_for_an_unreported_road(scenario1):
    # What: if every road is Open, the realised arrival of S1 incident I4 equals the planned arrival 48.265.
    # By hand: I4 uses H1 to N2, a road without reports (status multiplier 1.0 in evidence-only pricing) with a traffic
    #   sequence: 721/15 = 48.067 s times the traffic multiplier 1.00412 = 48.265, in the plan and in the replay.
    config = Config()
    outcome = plan_scenario(scenario1, config)
    entry = next(a for a in outcome.result.started if a.incident_id == "I4")
    all_open = TrueWorld({key: "Open" for key in outcome.beliefs.road_keys()}, None)
    result = replay_entry(entry, outcome.result.records["I4"].incident, all_open, outcome.beliefs, config)
    assert result.arrival == pytest.approx(48.265, abs=1e-3)
    assert result.arrival == pytest.approx(entry.arrival, abs=1e-9)


def test_end_to_end_with_a_hand_computed_answer(tmp_path):
    # What: planning plus sampling on a world whose realised results can be computed exactly.
    # Setup: every road has P(Open, Congested, Blocked) = (0.5, 0.25, 0.25). R1 at A serves I1 at C (deadline 22) along A, B, C,
    #   two roads of 10 s (15 s if Congested). Traffic effect off, free_flow pricing so that the plan is valid (estimate 20 <= 22).
    # By hand: a road is passable with 0.75, so the path with 0.75^2 = 0.5625: failure rate 0.4375.
    #   Passable combinations: OO 0.25 (arrival 20, met), OC and CO 0.125 each (25), CC 0.0625 (30).
    #   Met = 0.25, so realised deadlines met = 25.0%. Late among passable = 0.3125 / 0.5625 = 0.5556.
    #   Mean arrival among passable = (0.25*20 + 0.25*25 + 0.0625*30) / 0.5625 = 13.125 / 0.5625 = 23.333.
    cpt = dict(DEFAULT_CPT)
    cpt["road_status_given_weather"] = {w: {"Open": 0.5, "Congested": 0.25, "Blocked": 0.25} for w in ("Clear", "Rain", "Storm")}
    config = Config(pricing_mode="free_flow", traffic_multipliers=ONES)
    world = make_world(tmp_path, LINE, config=config, cpt=cpt, responder_lines=[responder_line("R1", "A")],
                       incident_lines=[incident_line("I1", "C", deadline=22)])
    outcome = plan_scenario(world.scenario, config)
    assert [(a.responder_id, a.path) for a in outcome.result.started] == [("R1", ("A", "B", "C"))]
    evaluation = evaluate_plan(outcome.result.started, outcome.result.records, outcome.beliefs, config, worlds=20000, seed=1)
    assert evaluation.expected_failure_rate == pytest.approx(0.4375)
    assert evaluation.path_failure_rate == pytest.approx(0.4375, abs=3 * math.sqrt(0.4375 * 0.5625 / 20000))
    assert evaluation.realised_met_percent == pytest.approx(25.0, abs=3 * 100 * math.sqrt(0.25 * 0.75 / 20000))
    assert evaluation.late_rate_among_passable == pytest.approx(0.3125 / 0.5625, abs=0.02)
    assert evaluation.mean_realised_response_time == pytest.approx(23.333, abs=0.2)


def test_entry_failure_frequencies_match_the_beliefs_on_scenario1(scenario1):
    # What: for every entry of the Scenario 1 plan, the failure frequency over 3000 worlds is within 3 standard errors of
    #   1 minus the passable probability computed from the beliefs.
    # By hand: I2 uses N1 to H1 and H1 to N2, both without reports (P(Blocked) 0.135): 1 - 0.865^2 = 0.2518.
    config = Config()
    outcome = plan_scenario(scenario1, config)
    evaluation = evaluate_plan(outcome.result.started, outcome.result.records, outcome.beliefs, config, worlds=3000, seed=2)
    for entry in outcome.result.started:
        expected = 1.0 - outcome.beliefs.passable_probability(entry.path)
        error = 3 * math.sqrt(max(expected * (1 - expected), 1e-12) / 3000)
        assert abs(evaluation.per_entry_failure[entry.incident_id] - expected) <= error + 1e-9


def test_evaluation_is_reproducible_and_seed_dependent(scenario1):
    # What: the same seed gives identical results, another seed gives (slightly) different ones.
    config = Config()
    outcome = plan_scenario(scenario1, config)
    args = (outcome.result.started, outcome.result.records, outcome.beliefs, config)
    assert evaluate_plan(*args, worlds=300, seed=1) == evaluate_plan(*args, worlds=300, seed=1)
    assert evaluate_plan(*args, worlds=300, seed=1) != evaluate_plan(*args, worlds=300, seed=2)


def test_the_system_never_imports_the_evaluation_tools():
    # What: run.py and every module of ers avoid the evaluation package. Why: sampled truth is for tests and the report only;
    #   the planner must never see sampled truths.
    files = [Path(run.__file__)] + list(Path(ers.__file__).parent.glob("*.py"))
    for path in files:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            names = [node.module] if isinstance(node, ast.ImportFrom) and node.module else [a.name for a in node.names] if isinstance(node, ast.Import) else []
            assert not any(name.split(".")[0] == "evaluation" for name in names), path.name


def line_world(tmp_path, incident_lines):
    return make_world(tmp_path, LINE, config=Config(traffic_multipliers=ONES, pricing_mode="free_flow"),
                      responder_lines=[responder_line("R1", "A")], incident_lines=incident_lines)


def test_replay_uses_the_start_time(tmp_path):
    # What: the arrival is the entry's start time plus the travel time, not the travel time alone.
    # By hand: start 5, two roads of 10 s, all Open: arrival 25. With deadline 22 this entry is late, with deadline 25 it is met.
    world = line_world(tmp_path, [incident_line("I1", "C", deadline=25)])
    all_open = TrueWorld({key: "Open" for key in world.beliefs.road_keys()}, None)
    entry = StartedAssignment("R1", "I1", 5.0, 25.0, ("A", "B", "C"), 0.3)
    outcome = replay_entry(entry, world.scenario.incidents[0], all_open, world.beliefs, world.config)
    assert (outcome.arrival, outcome.met) == (25.0, True)


def test_unhandled_incidents_count_as_missed_in_the_realised_percentage(tmp_path):
    # What: a second incident that nobody can serve halves the realised percentage.
    # By hand: same world and probabilities as the end-to-end test (met for I1 with probability 0.25), but now there are two
    #   incidents (I2 needs capability Y, which nobody has), so realised deadlines met = 0.25 / 2 = 12.5 percent.
    cpt = dict(DEFAULT_CPT)
    cpt["road_status_given_weather"] = {w: {"Open": 0.5, "Congested": 0.25, "Blocked": 0.25} for w in ("Clear", "Rain", "Storm")}
    config = Config(pricing_mode="free_flow", traffic_multipliers=ONES)
    world = make_world(tmp_path, LINE, config=config, cpt=cpt, responder_lines=[responder_line("R1", "A")],
                       incident_lines=[incident_line("I1", "C", deadline=22), incident_line("I2", "B", capability="Y")])
    outcome = plan_scenario(world.scenario, config)
    evaluation = evaluate_plan(outcome.result.started, outcome.result.records, outcome.beliefs, config, worlds=20000, seed=1)
    assert (evaluation.incidents, evaluation.entries) == (2, 1)
    assert evaluation.realised_met_percent == pytest.approx(12.5, abs=1.5 * 100 * math.sqrt(0.25 * 0.75 / 20000))


def test_aggregation_arithmetic_with_fixed_worlds(tmp_path, monkeypatch):
    # What: the counting in evaluate_plan, checked with worlds that are not random: a cycle of four worlds for road B to C:
    #   Open, Congested, Blocked, Open (every other road Open), over 8 worlds so each occurs twice.
    # Setup: R1 and R2 at A. I1 at C (deadline 26) and I2 at B (deadline 100), both appearing at time 4. With release_step 4
    #   the tick at 4 releases both at their timestamp, so every entry starts at 4.
    #   The plan is R1 to I1 along A, B, C (20 s) and R2 to I2 along A, B (10 s).
    # By hand: I1 arrives at 4 + 20 = 24 when Open (met), 4 + 25 = 29 when Congested (late), and fails when Blocked.
    #   I2 always arrives at 14 (met). Failures: 2 of 16 entry-world pairs = 0.125 (per entry: I1 0.25, I2 0.0).
    #   Passable pairs: 6 + 8 = 14, of which late 2: late rate 2/14. Met entries: 4 + 8 = 12 over 8 worlds * 2 incidents = 75.0 percent.
    #   Response times (arrival - 4): I1 4 * 20 + 2 * 25 = 130, I2 8 * 10 = 80; mean 210 / 14 = 15.0.
    world = make_world(tmp_path, LINE, config=Config(traffic_multipliers=ONES, pricing_mode="free_flow", release_step=4.0),
                       responder_lines=[responder_line("R1", "A"), responder_line("R2", "A")],
                       incident_lines=[incident_line("I1", "C", timestamp=4, deadline=26), incident_line("I2", "B", timestamp=4, deadline=100)])
    outcome = plan_scenario(world.scenario, world.config)
    assert sorted((a.responder_id, a.incident_id, a.path) for a in outcome.result.started) == [
        ("R1", "I1", ("A", "B", "C")), ("R2", "I2", ("A", "B"))]
    cycle = ["Open", "Congested", "Blocked", "Open"]
    calls = {"count": 0}

    def fixed_world(beliefs, rng, sample_traffic):
        status_bc = cycle[calls["count"] % 4]
        calls["count"] += 1
        return TrueWorld({("A", "B"): "Open", ("B", "A"): "Open", ("B", "C"): status_bc, ("C", "B"): "Open"}, None)

    monkeypatch.setattr("evaluation.sampled_truth.sample_world", fixed_world)
    evaluation = evaluate_plan(outcome.result.started, outcome.result.records, outcome.beliefs, world.config, worlds=8, seed=1)
    assert evaluation.path_failure_rate == 0.125 and evaluation.per_entry_failure == {"I1": 0.25, "I2": 0.0}
    assert evaluation.late_rate_among_passable == pytest.approx(2 / 14)
    assert evaluation.realised_met_percent == 75.0
    assert evaluation.mean_realised_response_time == pytest.approx(15.0)


def test_the_truth_can_differ_from_the_planners_assumptions(tmp_path, monkeypatch):
    # What: truth_config sets the multipliers of the sampled truth independently of the planner's config.
    # Why: sensitivity runs change the planner's multipliers but must judge every plan against the same truth.
    # By hand: one entry A, B, C (10 s per road), deadline 22, every road Open. With a truth whose traffic multipliers are all 2.0
    #   (no sequences, so the traffic belief is the initial distribution and the expectation is exactly 2.0) both roads take
    #   20 s: arrival 40, late. With the planner's own multipliers (1.0) it arrives at 20: met.
    world = line_world(tmp_path, [incident_line("I1", "C", deadline=22)])
    outcome = plan_scenario(world.scenario, world.config)
    monkeypatch.setattr("evaluation.sampled_truth.sample_world",
                        lambda beliefs, rng, sample_traffic: TrueWorld({key: "Open" for key in beliefs.road_keys()}, None))
    args = (outcome.result.started, outcome.result.records, outcome.beliefs, world.config)
    same = evaluate_plan(*args, worlds=4, seed=1)
    slower = evaluate_plan(*args, worlds=4, seed=1, truth_config=Config(traffic_multipliers={"Low": 2.0, "Medium": 2.0, "High": 2.0}))
    assert (same.realised_met_percent, same.mean_realised_response_time) == (100.0, 20.0)
    assert (slower.realised_met_percent, slower.mean_realised_response_time) == (0.0, 40.0)

