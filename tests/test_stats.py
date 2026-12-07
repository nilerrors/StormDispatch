import pytest

from ers.config import Config
from ers.stats import compute_statistics, format_statistics
from tests.builders import LINE, incident_line, make_world, responder_line, simulate
from tests.test_eligibility import REPORTS_A_TO_B, RELAX_ROADS


def stats_for(world):
    result = simulate(world)
    return compute_statistics(result.started, result.records, world.beliefs, world.config), result


def two_incident_world(tmp_path, second_deadline=100, config=None):
    return make_world(tmp_path, LINE, config=config, responder_lines=[responder_line("R1", "A")],
                      incident_lines=[incident_line("I1", "B", "Critical", timestamp=0), incident_line("I2", "C", "High", timestamp=0, deadline=second_deadline)])


def test_statistics_of_a_fully_handled_run(tmp_path):
    # What: counts and averages for a run where everything is served.
    # By hand: I1: arrival 10, response time 10. I2 waits, then R1 (free at 15 at B) arrives at 25, response time 25.
    #   Average (10 + 25) / 2 = 17.5. One responder used. Both deadlines (100) met: 100.0 percent.
    stats, _ = stats_for(two_incident_world(tmp_path))
    assert (stats.total, stats.handled, stats.unhandled, stats.responders_used) == (2, 2, 0, 1)
    assert stats.average_response_time == 17.5 and stats.deadlines_met_percent == 100.0 and stats.handled_late == 0


def test_unhandled_counts_as_missed_but_not_in_the_average(tmp_path):
    # What: an unhandled incident lowers the deadline percentage but is left out of the average response time.
    # By hand: I2 (deadline 20) cannot be served in time (see the simulation test), so 1 of 2 is handled.
    #   Average over handled only: 10.0. Deadlines met 1 of 2 = 50.0 percent. Reason DEADLINE: 1.
    world = two_incident_world(tmp_path, second_deadline=20)
    stats, _ = stats_for(world)
    assert (stats.handled, stats.unhandled, stats.average_response_time, stats.deadlines_met_percent) == (1, 1, 10.0, 50.0)
    assert stats.unhandled_by_reason == {"DEADLINE": 1}
    text = format_statistics(stats, world.config)
    assert "* 1 incidents handled" in text and "* Incidents unhandled: 1" in text and "* Deadlines met: 50.0%" in text
    assert "* Unhandled reasons: DEADLINE: 1" in text


def test_hard_mode_says_handled_late_is_zero_by_construction(tmp_path):
    # What: in hard mode the text explains why handled-late is 0; in soft mode it prints the real count.
    # By hand: soft mode serves I2 at 25 after its deadline 20: handled late 1, deadlines met 1 of 2 = 50.0 percent.
    hard_world = two_incident_world(tmp_path / "hard", second_deadline=20)
    hard_text = format_statistics(stats_for(hard_world)[0], hard_world.config)
    assert "* Handled late: 0 (by construction" in hard_text
    soft_world = two_incident_world(tmp_path / "soft", second_deadline=20, config=Config(deadline_mode="soft"))
    soft_stats, _ = stats_for(soft_world)
    soft_text = format_statistics(soft_stats, soft_world.config)
    assert soft_stats.handled_late == 1 and soft_stats.deadlines_met_percent == 50.0
    assert "* Handled late: 1\n" in soft_text and "by construction" not in soft_text


def test_arrival_exactly_on_the_deadline_is_met(tmp_path):
    # What: arrival 10.0 with deadline 10.0 counts as met in the statistics (same rule as the planner).
    world = make_world(tmp_path, LINE, responder_lines=[responder_line("R1", "A")], incident_lines=[incident_line("I1", "B", deadline=10)])
    assert stats_for(world)[0].deadlines_met_percent == 100.0


def test_relaxed_assignments_are_counted(tmp_path):
    # What: an assignment whose path uses a road with P(Blocked) >= 0.3 is counted as relaxed.
    # By hand: same graph as the eligibility test: the on-time route A, B, D uses A to B (P(Blocked) 0.527), so 1 relaxed.
    config = Config(pricing_mode="free_flow")
    world = make_world(tmp_path, RELAX_ROADS, config=config, report_lines=REPORTS_A_TO_B,
                       responder_lines=[responder_line("R1", "A")], incident_lines=[incident_line("I1", "D", deadline=30)])
    stats, result = stats_for(world)
    assert result.started[0].path == ("A", "B", "D") and stats.relaxed_assignments == 1


def test_no_incidents(tmp_path):
    # What: with no incidents the percentage is 100.0 (nothing missed) and the average is n/a.
    world = make_world(tmp_path, LINE, incident_lines=[])
    stats, _ = stats_for(world)
    text = format_statistics(stats, world.config)
    assert "* 0 incidents handled" in text and "* Average response time: n/a" in text and "* Deadlines met: 100.0%" in text


def test_text_layout_and_parameters(tmp_path):
    # What: the required lines come first, then the extra lines, then the parameters the estimates depend on.
    world = two_incident_world(tmp_path)
    lines = format_statistics(stats_for(world)[0], world.config).splitlines()
    assert lines[0] == "System statistics:"
    assert lines[2:6] == ["* 2 incidents handled", "* 1 responders used", "* Average response time: 17.5 s", "* Deadlines met: 100.0%"]
    assert lines[-1].startswith("Parameters: deadline_mode=hard") and "pricing_mode=expected_evidence_only" in lines[-1]

