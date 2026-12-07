"""plan.json: writing the plan and reading it back as plain JSON."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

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

