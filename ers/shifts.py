"""Responder shifts: when a responder is on duty.

A shift is an interval [start, end) in seconds: on duty at start, already off duty at end.
A responder may have several shifts with off-duty gaps between them. The roster is public.

Rule used by the planner (Assignment 2): a job must fit inside ONE shift, from the responder's departure
until the work is done (team arrival + incident duration). A responder never starts a job it cannot finish
on duty, so there is no overtime. Being free (not busy) is tracked separately, in ResponderState.free_at.

Without shifts.csv every responder is always on duty (ALWAYS_ON_DUTY), so Assignment 1 scenarios behave
as before.
"""
from __future__ import annotations

import math
from typing import Optional

Shifts = tuple[tuple[float, float], ...]    # sorted by start, not overlapping

ALWAYS_ON_DUTY: Shifts = ((0.0, math.inf),)


def on_duty(shifts: Shifts, t: float) -> bool:
    """True if t lies in a shift. shift_end itself is already off duty."""
    return any(start <= t < end for start, end in shifts)


def next_on_duty(shifts: Shifts, t: float) -> Optional[float]:
    """The earliest moment at or after t when the responder is on duty, or None when no shift is left."""
    for start, end in shifts:
        if t < end:
            return max(t, start)
    return None


def fits_in_shift(shifts: Shifts, begin: float, end: float, tolerance: float = 0.0) -> bool:
    """True if the whole job [begin, end] lies inside one shift.

    The job may end exactly at shift_end: the work is done at that moment, and the responder is off duty from then on.
    """
    return any(start - tolerance <= begin and end <= stop + tolerance for start, stop in shifts)


def next_shift_start(shifts: Shifts, t: float) -> Optional[float]:
    """The first shift start strictly after t, or None. Used as a decision moment by the simulation."""
    for start, _ in shifts:
        if start > t:
            return start
    return None

