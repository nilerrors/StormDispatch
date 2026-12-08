"""experiments/evaluate_days.py: runs many days exactly like run.py and keeps every output.

The Assignment 1 scenarios are another city than the one the demand model was trained on, so these runs are
without repositioning.

The days root is built from the Assignment 1 scenarios in tests/data, with a splits.csv like the generator writes.
"""
import csv
import shutil

import pytest

from experiments.evaluate_days import days_of_split, main
from tests.conftest import SCENARIOS_ROOT as SCENARIOS_DIR

pytestmark = pytest.mark.skipif(not (SCENARIOS_DIR / "Scenario1").is_dir(), reason="test scenarios missing")


@pytest.fixture
def days_root(tmp_path):
    root = tmp_path / "days"
    for name in ("Scenario1", "Scenario2", "Scenario3"):
        shutil.copytree(SCENARIOS_DIR / name, root / name)
    (root / "splits.csv").write_text("scenario,split\nScenario1,validation\nScenario2,evaluation\nScenario3,evaluation\n")
    return root


def test_days_of_a_split_follow_splits_csv(days_root):
    assert days_of_split(days_root, "evaluation") == ["Scenario2", "Scenario3"]
    assert days_of_split(days_root, None) == ["Scenario1", "Scenario2", "Scenario3"]
    with pytest.raises(ValueError):
        days_of_split(days_root, "training")


def test_run_keeps_every_output_and_summarises(days_root, tmp_path):
    results = tmp_path / "results"
    assert main([str(days_root), "--split", "evaluation", "--label", "base", "--results-dir", str(results), "--set", "reposition=off"]) == 0
    run = results / "base"
    for name in ("Scenario2", "Scenario3"):
        assert (run / name / "plan.json").is_file() and (run / name / "statistics.txt").is_file()
    assert not (run / "Scenario1").exists()     # validation day, not asked for
    with (run / "days.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert [row["day"] for row in rows] == ["Scenario2", "Scenario3"] and all(row["valid"] == "True" for row in rows)
    summary = (run / "summary.txt").read_text()
    assert "All days valid: yes" in summary and "deadlines_met_percent" in summary


def test_the_files_of_a_day_equal_run_py(days_root, tmp_path):
    from run import main as run_main
    results = tmp_path / "results"
    main([str(days_root), "--split", "validation", "--label", "base", "--results-dir", str(results), "--set", "reposition=off"])
    run_main([str(days_root / "Scenario1"), "--output-dir", str(tmp_path / "single"), "--set", "reposition=off"])
    for name in ("plan.json", "statistics.txt"):
        assert (results / "base" / "Scenario1" / name).read_text() == (tmp_path / "single" / name).read_text()


def test_skip_and_limit_choose_a_window_of_days(days_root, tmp_path):
    # splits.csv lists Scenario1 (validation), Scenario2 and Scenario3 (evaluation): skip 1, limit 1 -> Scenario3 only.
    results = tmp_path / "results"
    assert main([str(days_root), "--split", "evaluation", "--skip", "1", "--limit", "1", "--label", "w",
                 "--results-dir", str(results), "--set", "reposition=off"]) == 0
    assert (results / "w" / "Scenario3").is_dir() and not (results / "w" / "Scenario2").exists()
    assert main([str(days_root), "--split", "evaluation", "--skip", "5", "--label", "x",
                 "--results-dir", str(results)]) == 1      # nothing left: an error, not an empty run
