"""Repositioning (Assignment 2 learning component, the decision side).

Rules under test (see ers/reposition.py):
  - only idle responders move: free, on duty, not in a team chosen at this moment;
  - a responder moves to the zone with the highest gain in predicted demand per responder, if that gain is at least
    min_move_gain, the trip is at most max_move_time and fits in one shift; coverage is updated after each move;
  - a move is a trip: busy until arrival, then at the anchor; it is written to repositions.json, and the validator
    replays it together with plan.json.

World: the line A - B - C of tests/builders.py (each road 10 s). Nodes sit at x = 0, 100, 200, so with a 3 x 3 grid
A is in zone 0, B in zone 3 and C in zone 6, and each is its zone's anchor.
"""
from pathlib import Path

import numpy as np
import pytest

from ers.config import Config, config_from_dict
from ers.pipeline import make_repositioning
from ers.plan_io import move_entries, plan_entries
from ers.reposition import plan_moves
from ers.simulation import Repositioning, run_simulation
from ers.state import ResponderState
from ers.validator import validate
from ers.zones import make_zones
from tests.builders import LINE, incident_line, make_world, responder_line

ROOT = Path(__file__).resolve().parent.parent


def demand_at(zone, incidents=0.0, critical=0.0, zones=9):
    """A fake predictor: the same prediction at every moment."""
    def demand(t, released):
        a, c = np.zeros(zones), np.zeros(zones)
        a[zone], c[zone] = incidents, critical
        return a, c
    return demand


def states(*specs):
    """(id, position, free_at, shifts) tuples to a responder dictionary."""
    return {rid: ResponderState(rid, frozenset({"X"}), position, free_at, shifts)
            for rid, position, free_at, shifts in specs}


ALWAYS = ((0.0, float("inf")),)


@pytest.fixture
def world(tmp_path):
    return make_world(tmp_path, LINE)


def zones_of(world):
    return make_zones(world.scenario.nodes, 3)


def test_zones_of_the_line_world(world):
    zones = zones_of(world)
    assert (zones.zone_of("A"), zones.zone_of("B"), zones.zone_of("C")) == (0, 3, 6)
    assert (zones.anchors[0], zones.anchors[3], zones.anchors[6]) == ("A", "B", "C")


def test_idle_responder_moves_to_the_zone_with_predicted_demand(world):
    # By hand: zone 6 (C) expects 5 incidents and has no responder: gain 5 / (0 + 1) - 0 / 1 = 5 >= 0.5.
    #   A to C takes 20 s, so the move leaves at 0 and arrives at 20; R1 is then at C and busy until 20.
    responders = states(("R1", "A", 0.0, ALWAYS))
    moves = plan_moves(0.0, responders, set(), [], demand_at(6, 5.0), zones_of(world), world.oracle, Config())
    assert [(m.responder_id, m.start, m.arrival, m.path, m.zone) for m in moves] == [("R1", 0.0, 20.0, ("A", "B", "C"), 6)]
    assert (responders["R1"].position, responders["R1"].free_at) == ("C", 20.0)


def test_critical_demand_weighs_more(world):
    # By hand: one predicted Critical incident in zone 6 with critical_weight 3 gives pressure 3: gain 3 >= 2.
    #   With critical_weight 1 the pressure is 1, below min_move_gain 2: no move.
    zones = zones_of(world)
    moves = plan_moves(0.0, states(("R1", "A", 0.0, ALWAYS)), set(), [], demand_at(6, critical=1.0), zones,
                       world.oracle, Config(min_move_gain=2.0, critical_weight=3.0))
    assert len(moves) == 1
    moves = plan_moves(0.0, states(("R1", "A", 0.0, ALWAYS)), set(), [], demand_at(6, critical=1.0), zones,
                       world.oracle, Config(min_move_gain=2.0, critical_weight=1.0))
    assert moves == []


@pytest.mark.parametrize("responder, committed, config", [
    (("R1", "A", 5.0, ALWAYS), set(), Config()),                    # busy until 5
    (("R1", "A", 0.0, ALWAYS), {"R1"}, Config()),                   # in a team chosen at this moment
    (("R1", "A", 0.0, ((100.0, 200.0),)), set(), Config()),         # off duty at 0
    (("R1", "A", 0.0, ((0.0, 15.0),)), set(), Config()),            # the 20 s trip would end after the shift
    (("R1", "A", 0.0, ALWAYS), set(), Config(max_move_time=10.0)),  # the trip is longer than 10 s
    (("R1", "A", 0.0, ALWAYS), set(), Config(min_move_gain=6.0)),   # gain 5 < 6
])
def test_who_does_not_move(world, responder, committed, config):
    moves = plan_moves(0.0, states(responder), committed, [], demand_at(6, 5.0), zones_of(world), world.oracle, config)
    assert moves == []


def test_coverage_is_updated_after_each_move(world):
    # By hand: two idle responders at A, zone 6 expects 1 incident. R1 (first in id order): gain 1 / (0 + 1) - 0 / 2 = 1
    #   >= 0.6, so it moves. R2: zone 6 now has one responder: gain 1 / (1 + 1) - 0 / 1 = 0.5 < 0.6, so it stays.
    responders = states(("R1", "A", 0.0, ALWAYS), ("R2", "A", 0.0, ALWAYS))
    moves = plan_moves(0.0, responders, set(), [], demand_at(6, 1.0), zones_of(world), world.oracle,
                       Config(min_move_gain=0.6))
    assert [m.responder_id for m in moves] == ["R1"] and responders["R2"].position == "A"


# ---------------------------------------------------------------- in the simulation, and checked by the validator
def moved_world(tmp_path):
    # R1 at A. I1 at C appears at 100 (released at the 120 s tick). Zone 6 (C) is predicted busy all day.
    return make_world(tmp_path, LINE, config=Config(day_end=300.0), responder_lines=[responder_line("R1", "A")],
                      incident_lines=[incident_line("I1", "C", timestamp=100, deadline=500)])


def simulate_with_moves(world):
    planning = world.scenario.without_incidents()
    return run_simulation(world.scenario.incidents, planning, world.oracle, world.config,
                          Repositioning(demand_at(6, 5.0), make_zones(planning.nodes, 3)))


def test_a_moved_responder_serves_from_its_new_position(tmp_path):
    # By hand: at 0, R1 moves A to C (arrives at 20). I1 is released at 120; R1 is already at C: path (C), start 120.
    world = moved_world(tmp_path)
    result = simulate_with_moves(world)
    assert [(m.responder_id, m.start, m.arrival) for m in result.moves] == [("R1", 0.0, 20.0)]
    assert [(a.incident_id, a.start, a.arrival, a.path) for a in result.started] == [("I1", 120.0, 120.0, ("C",))]


def test_validator_replays_moves_with_the_plan(tmp_path):
    world = moved_world(tmp_path)
    result = simulate_with_moves(world)
    plan, moves = plan_entries(result.started), move_entries(result.moves)
    assert moves == [{"responder_id": "R1", "path": ["A", "B", "C"], "time": 0.0}]
    assert validate(world.scenario, world.beliefs, plan, None, world.config, moves).ok
    # Without repositions.json the plan's path starts at C while R1 should still be at A: V07.
    assert "V07" in validate(world.scenario, world.beliefs, plan, None, world.config).codes()


@pytest.mark.parametrize("move, code", [
    ({"responder_id": "R1", "path": ["B", "C"], "time": 0.0}, "V07"),         # R1 is at A, not B
    ({"responder_id": "R1", "path": ["A", "C"], "time": 0.0}, "V06"),         # no road A to C
    ({"responder_id": "R1", "path": ["A"], "time": 0.0}, "V15"),              # a move must go somewhere
    ({"responder_id": "R9", "path": ["A", "B"], "time": 0.0}, "V15"),         # unknown responder
    ({"responder_id": "R1", "path": ["A", "B"]}, "V15"),                      # missing time
])
def test_validator_rejects_bad_moves(tmp_path, move, code):
    world = moved_world(tmp_path)
    assert code in validate(world.scenario, world.beliefs, [], None, world.config, [move]).codes()


def test_validator_checks_free_time_and_shift_of_moves(tmp_path):
    # A move that leaves while the responder is still on the way (V10), and one outside its shift (V14).
    world = make_world(tmp_path, LINE, responder_lines=[responder_line("R1", "A")], shift_lines=["R1,0,12"])
    moves = [{"responder_id": "R1", "path": ["A", "B"], "time": 0.0}, {"responder_id": "R1", "path": ["B", "C"], "time": 5.0}]
    codes = validate(world.scenario, world.beliefs, [], None, world.config, moves).codes()
    assert {"V10", "V14"} <= codes      # the second leaves at 5, before R1 is at B (10), and ends at 15 > 12


# ---------------------------------------------------------------- configuration and loading the model
def test_reposition_settings_are_checked():
    with pytest.raises(ValueError):
        config_from_dict({"reposition": "sometimes"})
    with pytest.raises(ValueError):
        config_from_dict({"min_move_gain": -1})


def test_repositioning_is_only_loaded_when_on(world, tmp_path):
    assert make_repositioning(world.scenario, Config(reposition="off")) is None
    with pytest.raises(FileNotFoundError):
        make_repositioning(world.scenario, Config(reposition="mlp", demand_model=str(tmp_path / "missing.npz")))


@pytest.mark.skipif(not (ROOT / "models" / "demand_mlp.npz").is_file(), reason="trained model not in the repository")
def test_the_default_refuses_another_city(world):
    # What: repositioning is on by default, with the model of the Assignment 2 city. The line world is another city,
    #   so the default stops with a clear error instead of predicting nonsense.
    with pytest.raises(ValueError, match="no_reposition"):
        make_repositioning(world.scenario, Config())


@pytest.mark.skipif(not (ROOT / "models" / "demand_mlp.npz").is_file() or not (ROOT / "city").is_dir(),
                    reason="trained model or city not in the repository")
def test_run_py_repositions_by_default_on_a_generated_day(tmp_path):
    # A light generated day of the Assignment 2 city, with the default configuration: repositioning with the MLP.
    from run import main
    out = tmp_path / "out"
    code = main([str(ROOT / "city"), "--day", "0", "--split", "validation", "--demand-scale", "0.3",
                 "--output-dir", str(out)])
    assert code == 0 and (out / "repositions.json").is_file()     # written, and validated together with plan.json
    assert "Repositioning moves" in (out / "statistics.txt").read_text()


def test_run_py_on_another_city_needs_repositioning_off(tmp_path):
    from run import main
    scenario = ROOT / "tests" / "data" / "Scenario1"
    assert main([str(scenario), "--output-dir", str(tmp_path / "a")]) == 1
    assert main([str(scenario), "--output-dir", str(tmp_path / "b"), "--config", str(ROOT / "configs" / "no_reposition.json")]) == 0
    assert not (tmp_path / "b" / "repositions.json").exists()
