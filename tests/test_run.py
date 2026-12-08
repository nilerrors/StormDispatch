import run


def test_run_prints_scenario_counts(scenario1_path, tmp_path, capsys):
    # What: run.py prints the scenario counts and exits with 0.
    # Why: the counts are printed first, before the planner runs.
    # By hand: Scenario 1 has 5 nodes, 14 directed roads, 4 responders (1 busy), 7 incidents (2 Critical, 5 High),
    #   reports on 6 directed roads and traffic sequences on 14.
    assert run.main([str(scenario1_path), "--output-dir", str(tmp_path / "out"), "--set", "reposition=off"]) == 0
    output = capsys.readouterr().out
    for line in ("Nodes: 5", "Directed roads: 14", "Responders: 4 (busy: 1)", "Incidents: 7 (Critical: 2, High: 5)",
                 "Directed roads with reports: 6", "Directed roads with traffic sequences: 14", "Warnings: 0"):
        assert line in output


def test_run_rejects_bad_configuration(scenario1_path, capsys):
    # What: a bad --set value gives exit code 1 and a message on the error stream.
    # Why: configuration mistakes must be loud.
    assert run.main([str(scenario1_path), "--set", "pricing_mode=cheap"]) == 1
    assert "pricing_mode" in capsys.readouterr().err


def test_run_reports_a_missing_folder(tmp_path, capsys):
    # What: a folder without scenario files gives exit code 1, not a traceback.
    assert run.main([str(tmp_path)]) == 1
    assert "missing required files" in capsys.readouterr().err


def test_exit_code_2_when_the_validator_finds_errors(scenario1_path, tmp_path, capsys, monkeypatch):
    # What: if the validator reports an error, run.py exits with 2 but keeps the output files (as the README says).
    # Why: a plan that fails validation must not look like a success, and must still be available for inspection.
    from ers.validator import ValidationReport
    report = ValidationReport()
    report.error("V99", "forced for the test")
    monkeypatch.setattr(run, "validate", lambda *args: report)
    assert run.main([str(scenario1_path), "--output-dir", str(tmp_path), "--set", "reposition=off"]) == 2
    assert (tmp_path / "plan.json").is_file() and (tmp_path / "statistics.txt").is_file()
    assert "V99" in capsys.readouterr().out


def test_default_output_goes_to_the_current_directory(scenario1_path, tmp_path, capsys):
    # What: without --output-dir the files are written to the current directory (the README says so).
    # Why: this is also why the autouse fixture in conftest.py runs every test in a temporary directory.
    assert run.main([str(scenario1_path), "--set", "reposition=off"]) == 0
    capsys.readouterr()
    assert (tmp_path / "plan.json").is_file() and (tmp_path / "statistics.txt").is_file()

