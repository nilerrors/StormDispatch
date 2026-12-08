"""plan.json: writing the plan and reading it back as plain JSON.

One entry per responder per incident. An incident served by a team has one entry per member, all with the
same incident_id, each with that member's own path and departure time. The format is unchanged from
Assignment 1; the team of an incident is simply the set of entries that share its incident_id.

repositions.json: the repositioning trips (only written when repositioning is on). They are not responder-incident
assignments, so they stay out of plan.json. Each entry has responder_id, path and time (departure), like a plan entry
without incident_id. plan.json and repositions.json together give every trip a responder makes.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

from ers.reposition import Move
from ers.state import StartedAssignment


def plan_sort_key(assignment: StartedAssignment) -> tuple[float, str, str]:
    return (assignment.start, assignment.responder_id, assignment.incident_id)


def plan_entries(started: Sequence[StartedAssignment]) -> list[dict[str, Any]]:
    """Exactly the four required keys per entry, in a fixed order so that output is reproducible."""
    return [
        {"responder_id": a.responder_id, "incident_id": a.incident_id, "path": list(a.path), "time": a.start}
        for a in sorted(started, key=plan_sort_key)
    ]


def write_plan(path: Path, started: Sequence[StartedAssignment]) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(plan_entries(started), handle, indent=2)
        handle.write("\n")


def load_plan_json(path: Path) -> Any:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)



def move_entries(moves: Sequence[Move]) -> list[dict[str, Any]]:
    return [{"responder_id": m.responder_id, "path": list(m.path), "time": m.start}
            for m in sorted(moves, key=lambda m: (m.start, m.responder_id))]


def write_moves(path: Path, moves: Sequence[Move]) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(move_entries(moves), handle, indent=2)
        handle.write("\n")
