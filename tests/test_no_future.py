from pathlib import Path

import pytest

import ers
from ers import planner
from ers.allocation import Allocation
from ers.belief_model import BeliefModel
from ers.config import Config
from ers.routing import RouteOracle
from ers.simulation import run_simulation
from tests.builders import LINE, incident_line, make_world, responder_line, simulate


def prefix_differences(full, truncated, cutoff):
    """What differs between a full run and a run without the incidents after `cutoff`, looking only at decisions
    taken at times up to the cutoff: assignments that started by then, and incidents marked unhandled by then."""
    def started(result):
        return sorted((a.start, a.responder_id, a.incident_id, a.path) for a in result.started if a.start <= cutoff)

    def unhandled(result):
        return sorted((r.unhandled_at, r.incident.id, r.unhandled_reason) for r in result.records.values()
                      if r.unhandled_at is not None and r.unhandled_at <= cutoff)

    differences = []
    if started(full) != started(truncated):
        differences.append("started assignments differ")
    if unhandled(full) != unhandled(truncated):
        differences.append("unhandled incidents differ")
    return differences


def runs(scenario, config):
    planning = scenario.without_incidents()
    oracle = RouteOracle(planning, BeliefModel(planning, config))
    full = run_simulation(scenario.incidents, planning, oracle, config)
    return planning, oracle, full


@pytest.mark.parametrize("config", [Config(), Config(pricing_mode="free_flow"), Config(deadline_mode="soft")],
                         ids=["default", "free_flow", "soft"])
@pytest.mark.parametrize("number", [1, 2, 3])
def test_deleting_later_incidents_does_not_change_earlier_decisions(number, config, scenario1, scenario2, scenario3):
    # What: for every distinct incident timestamp T, remove all incidents after T and rerun. Everything decided at times
    #   up to T (started assignments and unhandled marks) must be identical to the full run.
    # Why: if a decision at time t used an incident that appears after t, deleting that incident would change it.
    # By hand: Scenario 1 with T = 0 keeps only I1 to I4; the full run's entries starting at 0 (R2 I4, R1 I2, R3 I3) and the
    #   start-10 entry (R4 I1) must be the same in both runs.
    scenario = {1: scenario1, 2: scenario2, 3: scenario3}[number]
    planning, oracle, full = runs(scenario, config)
    for cutoff in sorted({incident.timestamp for incident in scenario.incidents}):
        kept = [incident for incident in scenario.incidents if incident.timestamp <= cutoff]
        truncated = run_simulation(kept, planning, oracle, config)
        assert prefix_differences(full, truncated, cutoff) == [], f"cutoff {cutoff}"


def leaking_allocate(all_incidents, real_allocate):
    """A cheating allocator: it withholds a responder from an incident if a MORE urgent incident is still to come."""
    def leak(incidents, eligible, config):
        result = real_allocate(incidents, eligible, config)
        chosen = dict(result.chosen)
        for incident in incidents:
            option = chosen.get(incident.id)
            if option and any(o.timestamp > option.start and o.rank < incident.rank for o in all_incidents):
                del chosen[incident.id]
        return Allocation(chosen, "leaking", 0)
    return leak


def test_the_test_detects_a_planner_that_looks_ahead(tmp_path, monkeypatch):
    # What: negative control. With the honest planner the comparison finds no difference; with a cheating allocator that
    #   peeks at a later, more urgent incident, the same comparison reports a difference.
    # Why: proves that the truncation test above is able to fail, so its passing means something.
    # By hand: R1 at A. I1 (High, at B) appears at 0. I2 (Critical, at C) appears at 50. The honest planner sends R1 to I1 at 0.
    #   The cheater knows about I2 and keeps R1 idle at time 0, so its full run has no assignment starting at 0.
    world = make_world(tmp_path, LINE, responder_lines=[responder_line("R1", "A")],
                       incident_lines=[incident_line("I1", "B", "High", timestamp=0, deadline=1000),
                                       incident_line("I2", "C", "Critical", timestamp=50, deadline=1000)])
    all_incidents = world.scenario.incidents
    kept = [i for i in all_incidents if i.timestamp <= 0]
    honest_full, honest_cut = simulate(world), simulate(world, kept)
    assert prefix_differences(honest_full, honest_cut, 0.0) == []
    real_allocate = planner.allocate        # keep the real one, so that each cheater wraps the real allocator
    monkeypatch.setattr(planner, "allocate", leaking_allocate(all_incidents, real_allocate))
    cheat_full = simulate(world)
    monkeypatch.setattr(planner, "allocate", leaking_allocate(kept, real_allocate))
    cheat_cut = simulate(world, kept)
    assert prefix_differences(cheat_full, cheat_cut, 0.0) == ["started assignments differ"]


def test_only_the_simulation_side_touches_the_incident_sources():
    # What: only releases.py (the sources), simulation.py (asks them) and pipeline.py (builds them) mention the incident
    #   sources or release_until. Why: planning code (eligibility, allocation, planner, beliefs) must have no way to
    #   reach unreleased incidents.
    folder = Path(ers.__file__).parent
    allowed = {"releases.py", "simulation.py", "pipeline.py"}
    names = ("CsvReplay", "GeneratorSource", "release_until", "IncidentGenerator")
    offenders = [path.name for path in folder.glob("*.py")
                 if path.name not in allowed and any(name in path.read_text(encoding="utf-8") for name in names)]
    assert offenders == []

