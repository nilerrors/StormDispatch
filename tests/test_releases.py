"""Incident releases (Assignment 2).

Rules under test (see ers/releases.py and ers/simulation.py):
  - release_until(t) returns each incident once, the first time t reaches its timestamp; t never goes back;
  - the simulation asks at every decision moment, at least every release_step seconds, so an incident is seen at most
    release_step seconds late, and never before its timestamp;
  - the simulation never asks when the next incident comes;
  - a CSV replay and the live generator give the same run for the same day;
  - after day_end the run stops once nothing is open; an incident after day_end is an error.

Worlds use the line A - B - C of tests/builders.py: each road takes 10 s.
"""
import sys
from pathlib import Path

import pytest

from ers.config import Config
from ers.loading import load_scenario
from ers.pipeline import plan_generated_day, plan_scenario
from ers.plan_io import plan_entries
from ers.releases import CsvReplay, GeneratorSource
from ers.stats import compute_statistics
from tests.builders import LINE, incident_line, make_incident, make_world, responder_line, simulate

ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------- the release rule
def test_release_time_must_not_go_back():
    replay = CsvReplay([make_incident(timestamp=5.0)])
    replay.release_until(10.0)
    for bad in (9.0, float("inf"), float("nan")):
        with pytest.raises(ValueError):
            replay.release_until(bad)


def three_incidents(tmp_path, responders):
    # Incidents at B appearing at 41, 60 and 61 (deadline 500); responders R1, R2, ... at A.
    return make_world(tmp_path, LINE, responder_lines=[responder_line(f"R{k}", "A") for k in range(1, responders + 1)],
                      incident_lines=[incident_line("I1", "B", timestamp=41, deadline=500),
                                      incident_line("I2", "B", timestamp=60, deadline=500),
                                      incident_line("I3", "B", timestamp=61, deadline=500)])


def test_incident_is_seen_at_the_first_tick_at_or_after_its_timestamp(tmp_path):
    # By hand: step 60, three responders, so nothing stays open and the only moments are the ticks.
    #   I1 at 41 is released at 60, I2 at 60 at 60 (exactly), I3 at 61 at 120. Never before the timestamp.
    world = three_incidents(tmp_path, 3)
    records = simulate(world).records
    assert {iid: record.released_at for iid, record in records.items()} == {"I1": 60.0, "I2": 60.0, "I3": 120.0}
    for record in records.values():
        assert record.incident.timestamp <= record.released_at < record.incident.timestamp + world.config.release_step


def test_release_delay_is_in_the_statistics(tmp_path):
    # By hand: delays 60 - 41 = 19, 60 - 60 = 0, 120 - 61 = 59: average 26.0.
    world = three_incidents(tmp_path, 3)
    result = simulate(world)
    assert compute_statistics(result.started, result.records, world.beliefs, world.config).average_release_delay == 26.0


def test_incidents_are_also_released_at_moments_between_ticks(tmp_path):
    # By hand: one responder. At 60, I1 and I2 are open: R1 serves I2 (A to B, arrival 70, free at 75) and I1 waits for it.
    #   75 is a decision moment (R1 free while I1 is open), and the simulation asks for new incidents there too,
    #   so I3 (timestamp 61) is released at 75, before the 120 s tick.
    records = simulate(three_incidents(tmp_path, 1)).records
    assert {iid: record.released_at for iid, record in records.items()} == {"I1": 60.0, "I2": 60.0, "I3": 75.0}


def test_a_smaller_step_sees_incidents_sooner(tmp_path):
    # By hand: step 15: I1 at 41 is released at 45 and served at once (A to B 10 s): arrival 55 instead of 70.
    world = make_world(tmp_path, LINE, config=Config(release_step=15.0), responder_lines=[responder_line("R1", "A")],
                       incident_lines=[incident_line("I1", "B", timestamp=41, deadline=500)])
    result = simulate(world)
    assert (result.records["I1"].released_at, result.started[0].arrival) == (45.0, 55.0)


def test_run_stops_after_day_end_and_a_later_incident_is_an_error(tmp_path):
    world = make_world(tmp_path, LINE, config=Config(day_end=100.0), responder_lines=[responder_line("R1", "A")],
                       incident_lines=[incident_line("I1", "B", timestamp=50, deadline=500)])
    assert [a.incident_id for a in simulate(world).started] == ["I1"]
    late = make_world(tmp_path / "late", LINE, config=Config(day_end=100.0), responder_lines=[responder_line("R1", "A")],
                      incident_lines=[incident_line("I1", "B", timestamp=150, deadline=500)])
    with pytest.raises(ValueError, match="after day_end"):
        simulate(late)


def test_tight_deadlines_suffer_from_a_coarse_step(scenario2):
    # What: Scenario 2 (Assignment 1) has deadlines only 20 to 90 s after the timestamps. With the 60 s step I8
    #   (appears at 20, deadline 60) and I12 (appears at 60, deadline 90) can no longer be reached in time; with a
    #   10 s step every Scenario 2 incident is released at its timestamp and both are served.
    def unhandled(step):
        outcome = plan_scenario(scenario2, Config(release_step=step, reposition="off"))
        return sorted(iid for iid, r in outcome.result.records.items() if r.unhandled_reason is not None)
    assert unhandled(60.0) == ["I12", "I8"]
    assert unhandled(10.0) == []


# ---------------------------------------------------------------- the generator source
class FakeGenerator:
    """Behaves like IncidentGenerator.release_until: rows as dicts with numbers, each row once."""

    def __init__(self, rows):
        self.rows, self.index = rows, 0

    def release_until(self, t):
        out = []
        while self.index < len(self.rows) and self.rows[self.index]["timestamp"] <= t:
            out.append(dict(self.rows[self.index]))
            self.index += 1
        return out


def row(incident_id, timestamp, skills="X"):
    return {"incident_id": incident_id, "location": "B", "priority": "High", "deadline": 500,
            "required_capability": skills, "timestamp": timestamp, "time_required": 5}


def test_generator_rows_become_incidents_and_are_kept_for_validation(tmp_path):
    world = make_world(tmp_path, LINE)
    source = GeneratorSource(FakeGenerator([row("I1", 0), row("I2", 30, "X;Y")]), world.scenario.nodes)
    assert [i.id for i in source.release_until(0.0)] == ["I1"]
    second = source.release_until(60.0)
    assert second[0].capabilities == frozenset({"X", "Y"}) and second[0].timestamp == 30.0
    assert [i.id for i in source.released] == ["I1", "I2"] and source.release_until(60.0) == []


def generator_folder():
    if (ROOT / "incident_generator.py").is_file():
        return ROOT
    return None


@pytest.mark.skipif(generator_folder() is None, reason="the Assignment 2 generator package is not in the repository")
def test_csv_replay_and_live_generator_give_the_same_day(tmp_path):
    # What: the README asks that a CSV replay follows the same release rule as the generator. Same seed, split and day
    #   (light demand to keep it quick): the written incidents.csv replayed, and the live generator, give the same plan.
    folder = generator_folder()
    sys.path.insert(0, str(folder))
    import incident_generator
    day = dict(seed=7, day=0, split="validation", demand_scale=0.3)
    incident_generator.write_scenario(tmp_path / "day", city=folder / "city", **day)
    config = Config(reposition="off")     # the same rule for both; repositioning is tested in test_reposition.py
    replayed = plan_scenario(load_scenario(tmp_path / "day"), config)
    live, played = plan_generated_day(load_scenario(folder / "city", with_incidents=False),
                                      incident_generator.IncidentGenerator(city=folder / "city", **day), config)
    assert plan_entries(live.result.started) == plan_entries(replayed.result.started)
    assert len(played.incidents) == len(replayed.result.records)
