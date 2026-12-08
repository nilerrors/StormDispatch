"""experiments/compare_runs.py: paired day-by-day comparison of evaluate_days runs."""
import pytest

from experiments.compare_runs import load_run, main, paired

HEADER = "day,deadlines_met_percent,met_percent_Critical,average_response_time\n"


def write_run(folder, rows):
    folder.mkdir(parents=True)
    (folder / "days.csv").write_text(HEADER + "".join(f"{r}\n" for r in rows))
    return folder


def test_paired_differences_by_hand(tmp_path):
    base = write_run(tmp_path / "base", ["D1,70,40,500", "D2,72,30,520", "D3,74,50,510"])
    run = write_run(tmp_path / "run", ["D1,71,45,490", "D2,72,28,530", "D3,76,56,500"])
    # Deadlines met: differences 1, 0, 2 -> mean 1.0; sample std 1.0; standard error 1 / sqrt(3).
    met = paired(load_run(base), load_run(run), "deadlines_met_percent")
    assert (met["days"], met["difference"], met["better"], met["worse"]) == (3, 1.0, 2, 0)
    assert met["standard_error"] == pytest.approx(1 / 3 ** 0.5)
    # Critical: +5, -2, +6 -> mean 3.0, better on 2 days, worse on 1.
    critical = paired(load_run(base), load_run(run), "met_percent_Critical")
    assert (critical["difference"], critical["better"], critical["worse"]) == (3.0, 2, 1)
    # Response time: lower is better. -10, +10, -10 -> better on 2 days, worse on 1.
    response = paired(load_run(base), load_run(run), "average_response_time")
    assert (response["better"], response["worse"]) == (2, 1)


def test_only_shared_days_are_compared(tmp_path):
    base = write_run(tmp_path / "base", ["D1,70,40,500", "D2,72,30,520"])
    run = write_run(tmp_path / "run", ["D2,73,31,519", "D9,99,99,1"])
    assert paired(load_run(base), load_run(run), "deadlines_met_percent")["days"] == 1


def test_command_writes_a_markdown_table(tmp_path, capsys):
    base = write_run(tmp_path / "base", ["D1,70,40,500", "D2,72,30,520"])
    run = write_run(tmp_path / "run", ["D1,71,45,490", "D2,72,28,530"])
    out = tmp_path / "table.md"
    assert main([str(base), str(run), "--output", str(out)]) == 0
    text = out.read_text()
    assert "| run | deadlines_met_percent | 2 | 71.00 | 71.50 | +0.50 |" in text
    assert main([str(base)]) == 1 and main([str(base), str(tmp_path / "missing")]) == 1
