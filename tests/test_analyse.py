"""experiments/analyse.py: the miss categories, matching moves with the next trip, and the full commands."""
import sys
from pathlib import Path

import pytest

from ers.config import Config
from ers.eligibility import can_be_covered
from ers.loading import load_scenario
from ers.models import Incident
from ers.pipeline import plan_scenario
from ers.plan_io import plan_entries
from ers.shifts import on_duty
from ers.state import ResponderState
from experiments.analyse import classify, main, misses_of_day, next_trips
from tests.conftest import SCENARIOS_ROOT

ROOT = Path(__file__).resolve().parent.parent
ALWAYS = ((0.0, float("inf")),)


def responder(rid, skills, free_at):
    return ResponderState(rid, frozenset(skills.split(";")), "A", free_at, ALWAYS)


def incident(rank=0, skills="X"):
    return Incident("I", "B", ("Critical", "High", "Medium", "Low")[rank], rank, frozenset(skills.split(";")), 0.0, 5.0, 60.0)


def category(inc, responders, busy_with, t=10.0):
    return classify(inc, responders, t, busy_with, can_be_covered, on_duty)


def test_miss_categories():
    # A free responder with the skill exists: it was too far (no team arrived in time).
    assert category(incident(), [responder("R1", "X", 0.0)], {}) == "free_but_far"
    # The only skilled responder is busy until 50 ...
    busy = [responder("R1", "X", 50.0)]
    assert category(incident(), busy, {"R1": ("move", 50.0, -1)}) == "busy_moving"           # ... driving a move
    assert category(incident(0), busy, {"R1": ("job", 50.0, 2)}) == "busy_lower"             # ... on a Medium incident
    assert category(incident(2), busy, {"R1": ("job", 50.0, 0)}) == "busy_same_or_higher"    # ... a Medium miss, busy on Critical
    # A free responder without the needed skill does not count: R2 is free but has only Y, so R1 being busy decides.
    assert category(incident(), [*busy, responder("R2", "Y", 0.0)], {"R1": ("job", 50.0, 3)}) == "busy_lower"


def test_next_trip_after_each_move():
    moves = [{"responder_id": "R1", "time": 0.0}, {"responder_id": "R1", "time": 100.0},
             {"responder_id": "R2", "time": 5.0}]
    jobs = [{"responder_id": "R1", "incident_id": "I1", "time": 300.0}]
    nxt = next_trips(moves, jobs)
    assert nxt[0] is moves[1]                   # R1 moved again
    assert nxt[1]["incident_id"] == "I1"         # then it was used for I1
    assert nxt[2] is None                        # R2 never did anything after its move


@pytest.mark.skipif(not (SCENARIOS_ROOT / "Scenario2").is_dir(), reason="test scenarios missing")
def test_every_unhandled_incident_is_counted_once():
    config = Config(reposition="off")
    scenario = load_scenario(SCENARIOS_ROOT / "Scenario2")
    counts, observed_plan = misses_of_day(SCENARIOS_ROOT / "Scenario2", config)
    plain = plan_scenario(scenario, config).result
    assert sum(counts.values()) == len([r for r in plain.records.values() if r.unhandled_reason])
    assert observed_plan == plan_entries(plain.started)      # observing does not change the plan


@pytest.mark.skipif(not (ROOT / "incident_generator.py").is_file() or not (ROOT / "models" / "demand_mlp.npz").is_file(),
                    reason="generator or trained model not in the repository")
def test_both_commands_on_a_light_generated_day(tmp_path):
    sys.path.insert(0, str(ROOT))
    import incident_generator
    from experiments.evaluate_days import main as evaluate
    root = tmp_path / "days"
    root.mkdir()
    incident_generator.write_scenario(root / "Scenario1", seed=11, day=0, split="evaluation", demand_scale=0.3,
                                      city=ROOT / "city")
    (root / "splits.csv").write_text("scenario,split\nScenario1,evaluation\n")
    results = tmp_path / "results"
    assert evaluate([str(root), "--split", "evaluation", "--label", "base", "--results-dir", str(results),
                     "--set", "reposition=off"]) == 0
    assert evaluate([str(root), "--split", "evaluation", "--label", "mlp", "--results-dir", str(results)]) == 0
    out = tmp_path / "analysis"
    assert main(["moves", str(results / "mlp"), str(results / "base"), str(root), "--results-dir", str(out)]) == 0
    assert "what follows a move" in (out / "moves.txt").read_text()
    assert main(["misses", str(root), "--jobs", "1", "--results-dir", str(out)]) == 0
    assert (out / "misses.csv").is_file() and "free_but_far" in (out / "misses.txt").read_text()
