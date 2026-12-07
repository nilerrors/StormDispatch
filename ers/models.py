"""Plain data objects shared by all modules, plus the one deadline rule."""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Optional

RoadKey = tuple[str, str]  # (from node id, to node id): one directed road

STATUSES = ("Open", "Congested", "Blocked")
PRIORITY_RANK = {"Critical": 0, "High": 1, "Medium": 2, "Low": 3}


@dataclass(frozen=True)
class Node:
    id: str
    name: str
    x: float
    y: float
    kind: str


@dataclass(frozen=True)
class Road:
    source: str
    target: str
    distance: float   # metres
    speed: float      # metres per second
    road_type: str

    @property
    def key(self) -> RoadKey:
        return (self.source, self.target)

    @property
    def free_flow_time(self) -> float:
        """Seconds to drive the road when it is Open: distance / speed."""
        return self.distance / self.speed


@dataclass(frozen=True)
class Responder:
    id: str
    kind: str
    start_location: str
    capabilities: frozenset[str]
    availability: str               # "Available" or "Busy"
    time_until_available: float     # seconds from time 0


@dataclass(frozen=True)
class Incident:
    id: str
    location: str
    priority: str
    rank: int                       # 0 = Critical ... 3 = Low
    capabilities: frozenset[str]    # every skill that must be on scene (split on ';')
    timestamp: float
    duration: float                 # handling time after arrival
    deadline: float                 # absolute latest arrival time


@dataclass(frozen=True)
class RoadReports:
    weather: Optional[str]                      # None if absent, conflicting or unknown
    reports: tuple[tuple[str, str], ...]        # (source, reported status), any number


@dataclass(frozen=True)
class RoadCPT:
    weather_prior: dict[str, float]                                 # P(Weather)
    status_given_weather: dict[str, dict[str, float]]               # P(Status | Weather)
    report_given_status: dict[str, dict[str, dict[str, float]]]     # [source lower case][status][reported]


@dataclass(frozen=True)
class HMMParams:
    initial: dict[str, float]
    transition: dict[str, dict[str, float]]
    emission: dict[str, dict[str, float]]


@dataclass(frozen=True)
class Scenario:
    name: str
    nodes: dict[str, Node]
    roads: dict[RoadKey, Road]
    responders: tuple[Responder, ...]
    incidents: tuple[Incident, ...]             # sorted by (timestamp, id)
    reports: dict[RoadKey, RoadReports]
    traffic: dict[RoadKey, tuple[str, ...]]     # observation labels in observation_nr order
    road_cpt: RoadCPT
    hmm: HMMParams
    warnings: tuple[str, ...]
    shifts: dict[str, tuple[tuple[float, float], ...]] = dataclasses.field(default_factory=dict)
    # responder id to its on-duty intervals [start, end), sorted; public, so planning code may use it

    def without_incidents(self) -> "Scenario":
        """A copy that has no incident list. Planning code gets this one, so it cannot see any incident."""
        return dataclasses.replace(self, incidents=())


def meets_deadline(arrival: float, deadline: float, tolerance: float) -> bool:
    """The one deadline rule: arriving exactly on the deadline counts as met, up to the tolerance."""
    return arrival <= deadline + tolerance

