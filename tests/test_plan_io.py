import json
import re

import run
from ers.plan_io import plan_entries
from ers.state import StartedAssignment


def test_entries_have_exactly_the_four_keys_in_a_fixed_order():
    # What: each entry has responder_id, incident_id, path (a list) and time; entries are sorted by (time, responder, incident).
    # Why: the assignment prescribes this structure; sorted output makes runs comparable byte for byte.
    started = [StartedAssignment("R2", "I2", 10.0, 20.0, ("H1", "N2"), 0.3),
               StartedAssignment("R1", "I1", 0.0, 5.0, ("N1", "H1", "N2"), 0.3),
               StartedAssignment("R3", "I3", 0.0, 6.0, ("N2",), 0.3)]
    entries = plan_entries(started)
    assert [(e["responder_id"], e["incident_id"]) for e in entries] == [("R1", "I1"), ("R3", "I3"), ("R2", "I2")]
    assert all(list(e) == ["responder_id", "incident_id", "path", "time"] for e in entries)
    assert entries[0]["path"] == ["N1", "H1", "N2"] and entries[1]["path"] == ["N2"] and entries[2]["time"] == 10.0


def test_run_writes_both_files_and_output_is_reproducible(scenario1_path, tmp_path, capsys):
    # What: run.py writes plan.json and statistics.txt, validation passes, and two runs give identical bytes.
    # By hand: open the files; the number of plan entries equals the "incidents handled" line (6 in Scenario 1 with the
    #   default traffic effect, because I7 is unhandled; see the simulation test).
    for name in ("first", "second"):
        assert run.main([str(scenario1_path), "--output-dir", str(tmp_path / name), "--set", "reposition=off"]) == 0
    output = capsys.readouterr().out
    assert "Validation: OK" in output
    first, second = tmp_path / "first", tmp_path / "second"
    assert (first / "plan.json").read_bytes() == (second / "plan.json").read_bytes()
    assert (first / "statistics.txt").read_bytes() == (second / "statistics.txt").read_bytes()
    plan = json.loads((first / "plan.json").read_text())
    handled = int(re.search(r"\* (\d+) incidents handled", (first / "statistics.txt").read_text()).group(1))
    assert len(plan) == handled == 6

