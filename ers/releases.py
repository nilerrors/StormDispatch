"""Incident releases: how incidents reach the simulation.

The simulation only talks to an incident source through release_until(t), the interface of the supplied
IncidentGenerator:
    release_until(t) returns every incident with timestamp <= t that was not returned before, each exactly once.
    t must be finite, nonnegative and nondecreasing.
The simulation calls it at every decision moment (at least every config.release_step seconds), so an incident is
seen at most release_step seconds after its timestamp. Nothing tells the simulation when the next incident comes.

Two sources, with the same rule:
    CsvReplay        incidents.csv of a scenario folder (Assignment 1 scenarios and generated folders)
    GeneratorSource  a live IncidentGenerator (seed, split, day); rows become Incident objects as they are released
"""
from __future__ import annotations

import math
from typing import Any, Protocol, Sequence

from ers.loading import make_incident
from ers.models import Incident, Node


class IncidentSource(Protocol):
    def release_until(self, t: float) -> list[Incident]: ...

    def unreleased(self) -> int: ...


def check_time(t: float, previous: float) -> None:
    if not math.isfinite(t) or t < 0 or t < previous:
        raise ValueError(f"release time must be finite, nonnegative and nondecreasing (got {t} after {previous})")


def release_order(incident: Incident) -> tuple[float, str]:
    return (incident.timestamp, incident.id)


class CsvReplay:
    """Replays a list of incidents (from incidents.csv) with the generator's release rule."""

    def __init__(self, incidents: Sequence[Incident]) -> None:
        self._incidents = sorted(incidents, key=release_order)
        self._next_index = 0
        self._time = 0.0

    def release_until(self, t: float) -> list[Incident]:
        check_time(t, self._time)
        released: list[Incident] = []
        while self._next_index < len(self._incidents) and self._incidents[self._next_index].timestamp <= t:
            released.append(self._incidents[self._next_index])
            self._next_index += 1
        self._time = t
        return released

    def unreleased(self) -> int:
        """Only for the check after a run: incidents later than day_end were never released."""
        return len(self._incidents) - self._next_index


class GeneratorSource:
    """Wraps a supplied IncidentGenerator. Released rows are parsed like incidents.csv rows.

    Only the released rows are used. The generator's seed and internal state never reach the planner.
    `released` keeps every incident handed out, so statistics and the validator can check the run afterwards.
    """

    def __init__(self, generator: Any, nodes: dict[str, Node]) -> None:
        self._generator = generator
        self._nodes = nodes
        self._time = 0.0
        self.released: list[Incident] = []

    def release_until(self, t: float) -> list[Incident]:
        check_time(t, self._time)
        rows = self._generator.release_until(t)
        incidents = [make_incident({key: str(value) for key, value in row.items()}, self._nodes, "generator")
                     for row in rows]
        self._time = t
        self.released.extend(incidents)
        return sorted(incidents, key=release_order)

    def unreleased(self) -> int:
        """Unknown without looking ahead; a generated day has no incident after its 12 hours (day_end)."""
        return 0
