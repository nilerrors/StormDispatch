"""Responder shifts (Assignment 2).

Rules under test (see ers/shifts.py and ers/eligibility.py):
  - a shift is [start, end): on duty at start, off duty at end;
  - being free (not busy) and being on duty are separate;
  - a job must fit inside ONE shift of every member, from its departure until team arrival + duration;
  - if it does not fit, the member moves to its next shift; with no shift left the incident is OFF_DUTY;
  - the simulation wakes up at shift starts, so a waiting incident is served when someone comes on duty.

Worlds use the line A - B - C of tests/builders.py: each road takes 10 s.
"""
import math

import pytest

from ers.config import Config
from ers.eligibility import DEADLINE, OFF_DUTY, build_options
from ers.plan_io import plan_entries
from ers.shifts import ALWAYS_ON_DUTY, fits_in_shift, next_on_duty, next_shift_start, on_duty
from ers.state import ResponderState
from ers.stats import compute_statistics
from ers.validator import validate
from tests.builders import LINE, incident_line, make_incident, make_world, responder_line, simulate

TWO_SHIFTS = ((0.0, 100.0), (200.0, 300.0))


def responder(responder_id, position, skills, shifts, free_at=0.0):
    return ResponderState(responder_id, frozenset(skills.split(";")), position, free_at, shifts)


def legs_of(option):
    return [(leg.responder_id, leg.start, leg.arrival) for leg in option.legs]


# ---------------------------------------------------------------- the shift helpers
def test_shift_end_is_exclusive_and_gaps_are_off_duty():
    assert on_duty(TWO_SHIFTS, 0.0) and on_duty(TWO_SHIFTS, 99.9)
    assert not on_duty(TWO_SHIFTS, 100.0)       # shift_end itself is off duty
    assert not on_duty(TWO_SHIFTS, 150.0)       # the gap between two shifts
    assert on_duty(TWO_SHIFTS, 200.0)


def test_next_on_duty():
    assert next_on_duty(TWO_SHIFTS, 50.0) == 50.0       # on duty: now
    assert next_on_duty(TWO_SHIFTS, 100.0) == 200.0     # at shift end: the next shift
    assert next_on_duty(TWO_SHIFTS, 300.0) is None      # after the last shift: none today


def test_a_job_fits_only_inside_one_shift():
    assert fits_in_shift(TWO_SHIFTS, 10.0, 100.0)       # may end exactly at shift_end
    assert not fits_in_shift(TWO_SHIFTS, 90.0, 110.0)   # runs past shift_end
    assert not fits_in_shift(TWO_SHIFTS, 90.0, 210.0)   # spans the gap into the next shift


def test_next_shift_start_is_strictly_later():
    assert next_shift_start(TWO_SHIFTS, 0.0) == 200.0 and next_shift_start(TWO_SHIFTS, 200.0) is None


# ---------------------------------------------------------------- loading
def test_shifts_are_loaded_and_sorted(tmp_path):
    world = make_world(tmp_path, LINE, responder_lines=[responder_line("R1", "A")],
                       shift_lines=["R1,200,300", "R1,0,100"])
    assert world.scenario.shifts == {"R1": TWO_SHIFTS}
    assert world.planning.shifts == {"R1": TWO_SHIFTS}      # public: the planning scenario keeps the roster


def test_without_shifts_file_everyone_is_always_on_duty(tmp_path):
    world = make_world(tmp_path, LINE, responder_lines=[responder_line("R1", "A")])
    assert world.scenario.shifts == {"R1": ALWAYS_ON_DUTY} and ALWAYS_ON_DUTY == ((0.0, math.inf),)


def test_responder_without_rows_is_never_on_duty_with_a_warning(tmp_path):
    world = make_world(tmp_path, LINE, responder_lines=[responder_line("R1", "A"), responder_line("R2", "A")],
                       shift_lines=["R1,0,100"])
    assert world.scenario.shifts["R2"] == ()
    assert any("R2 has no shift" in warning for warning in world.scenario.warnings)


@pytest.mark.parametrize("lines, message", [
    (["R1,0,100", "R1,50,150"], "overlapping"),
    (["R1,100,100"], "empty or negative"),
    (["R9,0,100"], "unknown responder"),
])
def test_bad_shift_rows_are_refused(tmp_path, lines, message):
    with pytest.raises(ValueError, match=message):
        make_world(tmp_path, LINE, responder_lines=[responder_line("R1", "A")], shift_lines=lines)


# ---------------------------------------------------------------- eligibility
def test_off_duty_responder_leaves_when_its_shift_starts(tmp_path):
    # By hand: R1 is free at 0 but off duty until 100. A to B takes 10 s: leaves at 100, arrives at 110.
    world = make_world(tmp_path, LINE)
    options, reason = build_options(0.0, make_incident(deadline=500.0), [responder("R1", "A", "X", ((100.0, 1000.0),))],
                                    world.oracle, world.config)
    assert reason is None and legs_of(options[0]) == [("R1", 100.0, 110.0)]


def test_job_that_would_run_past_shift_end_moves_to_the_next_shift(tmp_path):
    # By hand: leaving at 0, R1 arrives at 10 and is done at 15, but its first shift ends at 12.
    #   The job fits in the second shift: leave at 50, arrive at 60, done at 65 < 200.
    world = make_world(tmp_path, LINE)
    options, _ = build_options(0.0, make_incident(), [responder("R1", "A", "X", ((0.0, 12.0), (50.0, 200.0)))],
                               world.oracle, world.config)
    assert legs_of(options[0]) == [("R1", 50.0, 60.0)]


def test_no_shift_left_that_fits_is_off_duty(tmp_path):
    world = make_world(tmp_path, LINE)
    options, reason = build_options(0.0, make_incident(), [responder("R1", "A", "X", ((0.0, 12.0),))],
                                    world.oracle, world.config)
    assert (options, reason) == ([], OFF_DUTY)


def test_team_waits_for_the_member_that_comes_on_duty_later(tmp_path):
    # By hand: I1 at B needs X and Y. R1 (X, at A) leaves at 0 and arrives at 10.
    #   R2 (Y, at C) starts its shift at 30, arrives at 40. Team arrival 40, done at 45.
    world = make_world(tmp_path, LINE)
    team = [responder("R1", "A", "X", ALWAYS_ON_DUTY), responder("R2", "C", "Y", ((30.0, 1000.0),))]
    options, _ = build_options(0.0, make_incident(skills="X;Y"), team, world.oracle, world.config)
    assert legs_of(options[0]) == [("R1", 0.0, 10.0), ("R2", 30.0, 40.0)] and options[0].arrival == 40.0


def test_a_member_whose_shift_ends_before_the_work_is_done_moves_the_whole_team(tmp_path):
    # By hand: leaving at 0, both arrive at 10 and the work is done at 15, but R2's shift ends at 12.
    #   R2 moves to its next shift (100): arrives at 110, so the team arrival is 110 and the work is done at 115.
    #   R1's shift (0 to 1000) still covers its departure at 0 until 115, so R1 keeps leaving at 0 (and waits on scene).
    world = make_world(tmp_path, LINE)
    team = [responder("R1", "A", "X", ((0.0, 1000.0),)), responder("R2", "C", "Y", ((0.0, 12.0), (100.0, 1000.0)))]
    options, _ = build_options(0.0, make_incident(skills="X;Y", deadline=500.0), team, world.oracle, world.config)
    assert legs_of(options[0]) == [("R1", 0.0, 10.0), ("R2", 100.0, 110.0)]
    late, reason = build_options(0.0, make_incident(skills="X;Y", deadline=50.0), team, world.oracle, world.config)
    assert (late, reason) == ([], DEADLINE)     # hard mode: the shifted team arrives after the deadline


# ---------------------------------------------------------------- simulation, validator, statistics
def shift_world(tmp_path, shift="R1,100,1000"):
    # R1 (X) at A, on duty from 100. I1 at B appears at 0 (duration 5, deadline 500).
    return make_world(tmp_path, LINE, responder_lines=[responder_line("R1", "A")],
                      incident_lines=[incident_line("I1", "B", timestamp=0, deadline=500, duration=5)],
                      shift_lines=[shift])


def test_waiting_incident_is_served_when_the_shift_starts(tmp_path):
    # By hand: at 0 the option starts at 100, so it is not frozen. The clock must wake up at the shift start (100),
    #   not only at incidents or free times; then R1 leaves at 100 and arrives at 110.
    result = simulate(shift_world(tmp_path))
    assert [(a.incident_id, a.start, a.arrival) for a in result.started] == [("I1", 100.0, 110.0)]
    assert 100.0 in [moment.time for moment in result.moments]


def test_validator_accepts_the_plan_and_rejects_a_job_outside_a_shift(tmp_path):
    world = shift_world(tmp_path)
    plan = plan_entries(simulate(world).started)
    assert validate(world.scenario, world.beliefs, plan, None, world.config).ok
    plan[0]["time"] = 0.0       # leave while off duty
    assert "V14" in validate(world.scenario, world.beliefs, plan, None, world.config).codes()


def test_off_duty_is_counted_as_an_unhandled_reason(tmp_path):
    # By hand: R1's only shift ends at 12, the job needs until 15: no team can finish it on duty.
    world = shift_world(tmp_path, shift="R1,0,12")
    result = simulate(world)
    stats = compute_statistics(result.started, result.records, world.beliefs, world.config)
    assert stats.unhandled_by_reason == {"OFF_DUTY": 1}

