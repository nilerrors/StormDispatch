"""experiments/validate_critical_weight.py: the runs it starts, and the parallel runner.

The real runs take minutes, so the runner is tested with tiny Python commands; the run list is checked against the
README commands it reproduces.
"""
import sys
import time

from experiments.validate_critical_weight import RUNS, command, main, run_commands


def test_the_runs_are_the_readme_commands():
    runs = {label: command(label, arguments, "Generated", "results/validation") for label, arguments in RUNS}
    assert set(runs) == {"val_base", "val_cw3", "val_cw10", "val_cw20", "confirm_base", "confirm_cw10"}
    assert runs["val_cw3"][2:] == ["experiments.evaluate_days", "Generated", "--split", "validation", "--label", "val_cw3",
                                   "--results-dir", "results/validation", "--skip", "6", "--limit", "12",
                                   "--set", "critical_weight=3"]
    assert runs["confirm_base"][-6:] == ["--skip", "18", "--limit", "6", "--config", "configs/no_reposition.json"]
    assert runs["val_cw10"][-4:] == ["--skip", "6", "--limit", "12"]      # the default weight, no override


def test_runs_are_separate_processes_in_parallel(tmp_path):
    # Two commands that each sleep 1 s and print their own process id. In parallel they take about 1 s, not 2.
    sleeper = [sys.executable, "-c", "import os, time; time.sleep(1); print(os.getpid())"]
    began = time.perf_counter()
    codes = run_commands({"a": sleeper, "b": sleeper}, jobs=2, log_dir=tmp_path)
    assert time.perf_counter() - began < 1.9
    assert codes == {"a": 0, "b": 0}
    pids = {(tmp_path / f"{label}.log").read_text().strip() for label in ("a", "b")}
    assert len(pids) == 2       # two different processes


def test_a_failed_run_is_reported(tmp_path):
    codes = run_commands({"ok": [sys.executable, "-c", "print('fine')"],
                          "bad": [sys.executable, "-c", "import sys; print('broken'); sys.exit(2)"]},
                         jobs=1, log_dir=tmp_path)
    assert codes == {"ok": 0, "bad": 2}
    assert (tmp_path / "bad.log").read_text().strip() == "broken"


def test_missing_days_is_an_error(tmp_path):
    assert main(["--days-root", str(tmp_path / "nowhere"), "--results-dir", str(tmp_path / "r")]) == 1
    assert main(["--days-root", str(tmp_path), "--jobs", "0"]) == 1
