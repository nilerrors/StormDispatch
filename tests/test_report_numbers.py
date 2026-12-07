from evaluation.report_numbers import build_report, main


def test_report_numbers_for_scenario1(scenario1_path):
    # What: the report script produces the default results row and the sensitivity tables for Scenario 1.
    # By hand: Scenario 1 under the default configuration handles 6 incidents and loses I7 (reason DEADLINE),
    #   uses 4 responders, and the validator accepts the plan; the largest search tries 20 assignments (see the simulation test).
    text = build_report([str(scenario1_path)], worlds=50, seed=1)
    row = next(line for line in text.splitlines() if line.startswith("| Scenario1 |"))
    cells = [cell.strip() for cell in row.strip("|").split("|")]
    assert cells[1:4] == ["6", "1 (DEADLINE: 1)", "4"] and cells[9] == "OK" and cells[10] == "20" and cells[11] == "exact"
    assert "traffic multipliers (Low / Medium / High)" in text and "relax on late routes" in text


def test_report_numbers_are_reproducible(scenario1_path):
    # What: the same inputs give the same text. Why: the numbers in the report must be reproducible.
    assert build_report([str(scenario1_path)], 30, 7) == build_report([str(scenario1_path)], 30, 7)


def test_report_numbers_command_line(scenario1_path, tmp_path, capsys):
    # What: the command writes the file; a missing folder gives exit code 1.
    output = tmp_path / "numbers.md"
    assert main([str(scenario1_path), "--worlds", "20", "--output", str(output)]) == 0
    assert output.read_text(encoding="utf-8").startswith("# Numbers for the report")
    assert main([str(tmp_path / "missing"), "--output", str(output)]) == 1


def test_validator_errors_show_in_the_table(scenario1_path, monkeypatch):
    # What: if the validator reports errors, the table says so instead of "OK". Why: the table must never hide a bad plan.
    from ers.validator import ValidationReport
    report = ValidationReport()
    report.error("V99", "forced for the test")
    monkeypatch.setattr("evaluation.report_numbers.validate", lambda *args: report)
    text = build_report([str(scenario1_path)], worlds=10, seed=1)
    row = next(line for line in text.splitlines() if line.startswith("| Scenario1 |"))
    assert "| 1 errors |" in row

