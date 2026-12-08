import ast
import copy
import json
from pathlib import Path

import pytest

import run
from ers import validator
from ers.belief_model import BeliefModel
from ers.config import Config
from ers.plan_io import plan_entries
from ers.routing import RouteOracle
from ers.simulation import run_simulation
from ers.stats import compute_statistics, format_statistics
from ers.validator import validate
from tests.builders import LINE, incident_line, make_world, responder_line, simulate

REPORTS_STORM_A_TO_B = ["A,B,Storm,Citizen,Blocked", "A,B,Storm,Police,Blocked", "A,B,Storm,Sensor,Blocked"]


def line_world(tmp_path, **args):
    # R1 (capability X) and R2 (capability Y) at A. I1 at B appears at 0, I2 at C appears at 3, both deadline 100.
    # The planner: R1 serves I1 (A to B, arrival 10, free at 15). I2 is released at the 60 s tick, so R1 leaves B at 60
    #   and arrives at C at 70. The hand-written plan E0, E1 below leaves at 15 instead: the validator accepts that too,
    #   because it checks the plan against the incident timestamps, not against when the planner could have seen them.
    return make_world(tmp_path, LINE, responder_lines=[responder_line("R1", "A"), responder_line("R2", "A", "Y")],
                      incident_lines=[incident_line("I1", "B", timestamp=0), incident_line("I2", "C", timestamp=3)], **args)


def good_plan(world):
    return plan_entries(simulate(world).started)


def check(world, plan, statistics_text=None):
    return validate(world.scenario, world.beliefs, plan, statistics_text, world.config)


def test_plan_of_the_line_world_is_valid(tmp_path):
    # What: the planner's plan for the small world passes, and the recomputed arrivals are 10 and 70.
    # By hand: I1 is released at 0 and arrives at 10. I2 (timestamp 3) is released at the 60 s tick: B to C, 60 + 10 = 70.
    world = line_world(tmp_path)
    report = check(world, good_plan(world))
    assert report.ok and report.arrivals == {"I1": 10.0, "I2": 70.0}


E0 = {"responder_id": "R1", "incident_id": "I1", "path": ["A", "B"], "time": 0.0}
E1 = {"responder_id": "R1", "incident_id": "I2", "path": ["B", "C"], "time": 15.0}


def mutated(entry, **changes):
    result = copy.deepcopy(entry)
    result.update(changes)
    return result


@pytest.mark.parametrize("name, plan, expected", [
    # (plan as written, the exact set of error codes). By hand: each plan breaks exactly one rule of the line world.
    ("missing key", [{k: v for k, v in E0.items() if k != "path"}], {"V01"}),
    ("time as text", [mutated(E0, time="0")], {"V01"}),
    ("extra key", [mutated(E0, note="x")], {"V01"}),
    ("negative time", [mutated(E0, time=-1.0)], {"V01"}),
    ("not a list", {"plan": []}, {"V01"}),
    ("unknown responder", [mutated(E0, responder_id="R9")], {"V02"}),
    ("unknown incident", [mutated(E0, incident_id="I9")], {"V02"}),
    ("unknown node", [mutated(E0, path=["A", "ZZ", "B"])], {"V05"}),
    ("empty path", [mutated(E0, path=[])], {"V05"}),
    ("hop is no road (A to C does not exist)", [E0, mutated(E1, path=["B", "A", "C"])], {"V06"}),
    ("wrong first node", [mutated(E0, path=["C", "B"])], {"V07"}),
    ("wrong last node", [mutated(E0, path=["A", "B", "C"])], {"V08"}),
    ("start before the incident appears (2 < 3)", [mutated(E1, path=["A", "B", "C"], time=2.0)], {"V09"}),
    ("start before the responder is free (10 < 15)", [E0, mutated(E1, time=10.0)], {"V10"}),
    ("arrival after the deadline in hard mode (95 + 10 > 100)", [E0, mutated(E1, time=95.0)], {"V12"}),
])
def test_each_rule_is_detected(tmp_path, name, plan, expected):
    # What: a plan that breaks one rule yields exactly the matching error code.
    # Why: shows each check works, and does not fire for other reasons.
    world = line_world(tmp_path)
    assert check(world, plan).codes() == expected


def test_duplicate_incident(tmp_path):
    # What: the same incident twice gives V03. (The second entry also overlaps in time, so V10 appears too.)
    world = line_world(tmp_path)
    assert "V03" in check(world, [E0, copy.deepcopy(E0)]).codes()


def test_capability_mismatch(tmp_path):
    # What: R2 only has capability Y, I1 needs X. R1's later entry then also starts from the wrong place (V07).
    world = line_world(tmp_path)
    assert "V04" in check(world, [mutated(E0, responder_id="R2"), E1]).codes()


def test_road_at_the_highest_level_is_an_error(tmp_path):
    # What: a path over a road with P(Blocked) at or above the highest level (0.9) gives V11.
    # By hand: three Blocked reports in Storm give P(Blocked) = 0.998 on A to B, and 0.998 >= 0.9.
    world = make_world(tmp_path, LINE, report_lines=REPORTS_STORM_A_TO_B, responder_lines=[responder_line("R1", "A")],
                       incident_lines=[incident_line("I1", "B")])
    assert check(world, [E0]).codes() == {"V11"}


def test_soft_mode_reports_lateness_as_a_warning(tmp_path):
    # What: the same late plan that is an error (V12) in hard mode is only a warning (W03) in soft mode.
    world = line_world(tmp_path, config=Config(deadline_mode="soft"))
    report = check(world, [E0, mutated(E1, time=95.0)])
    assert report.ok and "W03" in {w.code for w in report.warnings}


def test_revisited_node_is_a_warning(tmp_path):
    # What: A, B, A, B is a legal but wasteful path: warning W01 and no error.
    # By hand: three roads of 10 s = 30 s, arrival 30, deadline 100, start A is where R1 is, end B is the incident.
    world = line_world(tmp_path)
    report = check(world, [mutated(E0, path=["A", "B", "A", "B"])])
    assert report.ok and report.arrivals == {"I1": 30.0}
    assert {w.code for w in report.warnings} == {"W01"}


def test_statistics_file_is_compared_with_the_recomputation(tmp_path):
    # What: statistics.txt must agree with what the plan implies. A changed count or a missing line gives V13.
    world = line_world(tmp_path)
    result = simulate(world)
    text = format_statistics(compute_statistics(result.started, result.records, world.beliefs, world.config), world.config)
    plan = plan_entries(result.started)
    assert check(world, plan, text).ok
    assert check(world, plan, text.replace("* 2 incidents handled", "* 3 incidents handled")).codes() == {"V13"}
    assert check(world, plan, text.replace("* Deadlines met: 100.0%", "* Deadlines met: 50.0%")).codes() == {"V13"}
    assert check(world, plan, text.replace("* Average response time", "* Mean time")).codes() == {"V13"}


@pytest.mark.parametrize("pricing", ["free_flow", "expected_evidence_only", "expected_all"])
@pytest.mark.parametrize("deadline_mode", ["hard", "soft"])
@pytest.mark.parametrize("number", [1, 2, 3])
def test_validator_accepts_the_planner_on_all_scenarios(number, deadline_mode, pricing, scenario1, scenario2, scenario3):
    # What: for every scenario, pricing mode and deadline mode, the independent validator finds no error in the planner's
    #   plan and statistics, and its recomputed arrival of every incident equals the planner's own arrival.
    # Why: the validator re-adds road times edge by edge without route search, so agreement is real evidence that the
    #   search, the event loop and the statistics are consistent with the belief model.
    # By hand: pick one entry and add up the road times along its path.
    scenario = {1: scenario1, 2: scenario2, 3: scenario3}[number]
    config = Config(deadline_mode=deadline_mode, pricing_mode=pricing)
    planning = scenario.without_incidents()
    beliefs = BeliefModel(planning, config)
    result = run_simulation(scenario.incidents, planning, RouteOracle(planning, beliefs), config)
    text = format_statistics(compute_statistics(result.started, result.records, beliefs, config), config)
    report = validate(scenario, beliefs, plan_entries(result.started), text, config)
    assert report.ok, report.format_lines()
    for assignment in result.started:
        assert report.arrivals[assignment.incident_id] == pytest.approx(assignment.arrival, abs=1e-9)


def test_validator_does_not_import_the_planning_modules():
    # What: validator.py imports none of route search, eligibility, allocation, planner, simulation, statistics,
    #   plan writer or run state. Why: the validator must be independent of the code it checks.
    forbidden = {"ers.routing", "ers.eligibility", "ers.allocation", "ers.planner", "ers.simulation", "ers.stats",
                 "ers.plan_io", "ers.state"}
    tree = ast.parse(Path(validator.__file__).read_text(encoding="utf-8"))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)
        elif isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
    assert not (imported & forbidden), imported & forbidden


def test_validator_command_line(scenario1_path, tmp_path, capsys):
    # What: python -m ers.validator accepts a good plan and rejects a hand-edited one with exit code 1.
    # By hand: open plan.json and change the first node of an entry; V07 is reported.
    assert run.main([str(scenario1_path), "--output-dir", str(tmp_path), "--set", "reposition=off"]) == 0
    capsys.readouterr()
    assert validator.main([str(scenario1_path), str(tmp_path / "plan.json"), "--stats", str(tmp_path / "statistics.txt")]) == 0
    plan = json.loads((tmp_path / "plan.json").read_text())
    plan[0]["path"][0] = "N3"
    (tmp_path / "edited.json").write_text(json.dumps(plan))
    assert validator.main([str(scenario1_path), str(tmp_path / "edited.json")]) == 1
    assert "V07" in capsys.readouterr().out

