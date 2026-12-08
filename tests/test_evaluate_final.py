"""experiments/evaluate_final.py and evaluate_days --jobs.

The real evaluation takes minutes; here the commands are checked, and --jobs is checked to give exactly the same
results as one day after another, on the Assignment 1 scenarios (without repositioning: another city).
"""
import csv
import filecmp
import shutil

import pytest

from experiments.evaluate_days import main as evaluate_main
from experiments.evaluate_final import RUNS, generate_command, run_command
from tests.conftest import SCENARIOS_ROOT


def test_the_final_runs_and_the_held_out_days():
    assert [label for label, _ in RUNS] == ["baseline", "reposition_mlp", "reposition_historical"]
    assert generate_command(2027, 8, "Evaluation2")[1:] == ["incident_generator.py", "--seed", "2027",
                                                           "--evaluation", "8", "--output", "Evaluation2"]
    baseline = run_command("baseline", RUNS[0][1], "Evaluation2", "results/evaluation2", 8)
    assert baseline[2:] == ["experiments.evaluate_days", "Evaluation2", "--split", "evaluation", "--label", "baseline",
                            "--results-dir", "results/evaluation2", "--jobs", "8",
                            "--config", "configs/no_reposition.json"]
    assert run_command("reposition_mlp", RUNS[1][1], "E", "r", 2)[-2:] == ["--jobs", "2"]    # the default config


@pytest.mark.skipif(not (SCENARIOS_ROOT / "Scenario1").is_dir(), reason="test scenarios missing")
def test_parallel_days_give_the_same_results_as_one_after_another(tmp_path):
    root = tmp_path / "days"
    for name in ("Scenario1", "Scenario2", "Scenario3"):
        shutil.copytree(SCENARIOS_ROOT / name, root / name)
    (root / "splits.csv").write_text("scenario,split\nScenario1,evaluation\nScenario2,evaluation\nScenario3,evaluation\n")
    common = [str(root), "--split", "evaluation", "--results-dir", str(tmp_path / "r"), "--set", "reposition=off"]
    assert evaluate_main(common + ["--label", "one", "--jobs", "1"]) == 0
    assert evaluate_main(common + ["--label", "three", "--jobs", "3"]) == 0
    one, three = tmp_path / "r" / "one", tmp_path / "r" / "three"
    for name in ("Scenario1", "Scenario2", "Scenario3"):
        for file in ("plan.json", "statistics.txt"):
            assert filecmp.cmp(one / name / file, three / name / file, shallow=False)
    rows = [list(csv.DictReader((folder / "days.csv").open())) for folder in (one, three)]
    assert [r["day"] for r in rows[1]] == ["Scenario1", "Scenario2", "Scenario3"]      # day order kept
    for a, b in zip(*rows):
        a.pop("runtime_s"), b.pop("runtime_s")
        assert a == b
    assert evaluate_main(common + ["--label", "bad", "--jobs", "0"]) == 1
