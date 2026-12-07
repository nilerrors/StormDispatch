"""Helpers that write small scenario folders, so tests can use data whose answers are easy to derive by hand."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional, Sequence

# The probability tables of the three given scenarios (road_probabilities.json is identical in all three).
DEFAULT_CPT: dict[str, Any] = {
    "weather_prior": {"Clear": 0.5, "Rain": 0.3, "Storm": 0.2},
    "road_status_given_weather": {
        "Clear": {"Open": 0.95, "Congested": 0.04, "Blocked": 0.01},
        "Rain": {"Open": 0.6, "Congested": 0.3, "Blocked": 0.1},
        "Storm": {"Open": 0.15, "Congested": 0.35, "Blocked": 0.5},
    },
    "citizen_report": {
        "Open": {"Open": 0.7, "Congested": 0.2, "Blocked": 0.1},
        "Congested": {"Open": 0.2, "Congested": 0.6, "Blocked": 0.2},
        "Blocked": {"Open": 0.1, "Congested": 0.2, "Blocked": 0.7},
    },
    "police_report": {
        "Open": {"Open": 0.92, "Congested": 0.06, "Blocked": 0.02},
        "Congested": {"Open": 0.08, "Congested": 0.84, "Blocked": 0.08},
        "Blocked": {"Open": 0.02, "Congested": 0.08, "Blocked": 0.9},
    },
    "sensor_report": {
        "Open": {"Open": 0.88, "Congested": 0.1, "Blocked": 0.02},
        "Congested": {"Open": 0.1, "Congested": 0.8, "Blocked": 0.1},
        "Blocked": {"Open": 0.03, "Congested": 0.07, "Blocked": 0.9},
    },
}

# The traffic matrices of Scenario 1 (identical in Scenario 3).
DEFAULT_HMM: dict[str, Any] = {
    "initial": {"Low": 0.6, "Medium": 0.3, "High": 0.1},
    "transition": {
        "Low": {"Low": 0.8, "Medium": 0.18, "High": 0.02},
        "Medium": {"Low": 0.15, "Medium": 0.7, "High": 0.15},
        "High": {"Low": 0.05, "Medium": 0.2, "High": 0.75},
    },
    "emission": {
        "Low": {"Low": 0.85, "Medium": 0.14, "High": 0.01},
        "Medium": {"Low": 0.1, "Medium": 0.8, "High": 0.1},
        "High": {"Low": 0.02, "Medium": 0.18, "High": 0.8},
    },
}

REPORT_HEADER = "from,to,weather,source,reported_status"
TRAFFIC_HEADER = "observation_nr,from,to,traffic_observation"
RESPONDER_HEADER = "responder_id,type,start_location,capabilities,availability,time_until_available"
INCIDENT_HEADER = "incident_id,location,priority,required_capability,timestamp,deadline,time_required"
SHIFT_HEADER = "responder_id,shift_start,shift_end"

Road = tuple[str, str, float, float]  # from, to, distance in metres, speed in metres per second


def write_lines(path: Path, header: str, lines: Sequence[str]) -> None:
    path.write_text("\n".join([header] + list(lines)) + "\n", encoding="utf-8")


def write_scenario(
    folder: Path,
    roads: Sequence[Road],
    *,
    nodes: Optional[Sequence[str]] = None,
    responder_lines: Optional[Sequence[str]] = None,
    incident_lines: Optional[Sequence[str]] = None,
    report_lines: Sequence[str] = (),
    traffic_lines: Sequence[str] = (),
    cpt: Optional[dict[str, Any]] = None,
    hmm: Optional[dict[str, Any]] = None,
    skip_files: Sequence[str] = (),
    shift_lines: Optional[Sequence[str]] = None,
) -> Path:
    """Write a complete scenario folder. By default: one responder at the first node, one incident at the second."""
    folder.mkdir(parents=True, exist_ok=True)
    node_ids = list(nodes) if nodes is not None else sorted({name for road in roads for name in road[:2]})
    graph = {
        "nodes": [{"id": name, "name": name, "x": 100.0 * index, "y": 0.0, "type": "normal"}
                  for index, name in enumerate(node_ids)],
        "roads": [{"from": a, "to": b, "distance": distance, "road_type": "main", "speed": speed}
                  for a, b, distance, speed in roads],
    }
    (folder / "city_graph.json").write_text(json.dumps(graph), encoding="utf-8")
    (folder / "road_probabilities.json").write_text(json.dumps(cpt or DEFAULT_CPT), encoding="utf-8")
    (folder / "traffic_probabilities.json").write_text(json.dumps(hmm or DEFAULT_HMM), encoding="utf-8")
    if responder_lines is None:
        responder_lines = [f"R1,Ambulance,{node_ids[0]},First aid,Available,0"]
    if incident_lines is None:
        incident_lines = [f"I1,{node_ids[1]},High,First aid,0,100,10"]
    write_lines(folder / "responders.csv", RESPONDER_HEADER, responder_lines)
    write_lines(folder / "incidents.csv", INCIDENT_HEADER, incident_lines)
    write_lines(folder / "road_reports.csv", REPORT_HEADER, report_lines)
    write_lines(folder / "observed_traffic.csv", TRAFFIC_HEADER, traffic_lines)
    if shift_lines is not None:      # no shifts.csv: every responder is always on duty
        write_lines(folder / "shifts.csv", SHIFT_HEADER, shift_lines)
    for name in skip_files:
        (folder / name).unlink()
    return folder


# ------------------------------------------------------------------ small worlds for the simulation tests
from dataclasses import dataclass  # noqa: E402

from ers.belief_model import BeliefModel  # noqa: E402
from ers.config import Config  # noqa: E402
from ers.loading import load_scenario  # noqa: E402
from ers.models import Incident, Scenario  # noqa: E402
from ers.routing import RouteOracle  # noqa: E402
from ers.simulation import SimulationResult, run_simulation  # noqa: E402
from ers.state import Leg, Option  # noqa: E402

PRIORITIES = ("Critical", "High", "Medium", "Low")


# A line A - B - C. Each road is 300 m at 30 m/s = 10 s, in both directions: A to B 10 s, A to C 20 s.
LINE: list[Road] = [("A", "B", 300, 30), ("B", "A", 300, 30), ("B", "C", 300, 30), ("C", "B", 300, 30)]


def responder_line(responder_id: str, node: str, capabilities: str = "X", availability: str = "Available",
                   wait: float = 0) -> str:
    return f"{responder_id},Ambulance,{node},{capabilities},{availability},{wait}"


def incident_line(incident_id: str, node: str, priority: str = "High", capability: str = "X",
                  timestamp: float = 0, deadline: float = 100, duration: float = 5) -> str:
    """capability may hold several skills separated by ';', for example "X;Y"."""
    return f"{incident_id},{node},{priority},{capability},{timestamp},{deadline},{duration}"


@dataclass
class World:
    scenario: Scenario
    planning: Scenario
    beliefs: BeliefModel
    oracle: RouteOracle
    config: Config


def make_world(folder: Path, roads: Sequence[Road], *, config: Optional[Config] = None, **scenario_args: Any) -> World:
    config = config or Config()
    scenario = load_scenario(write_scenario(folder, roads, **scenario_args))
    planning = scenario.without_incidents()
    beliefs = BeliefModel(planning, config)
    return World(scenario, planning, beliefs, RouteOracle(planning, beliefs), config)


def make_incident(incident_id: str = "I1", location: str = "B", rank: int = 1, skills: str = "X",
                  timestamp: float = 0.0, duration: float = 5.0, deadline: float = 100.0) -> Incident:
    """An Incident object without a scenario folder. skills is ';'-separated, like the CSV column."""
    return Incident(incident_id, location, PRIORITIES[rank], rank, frozenset(skills.split(";")),
                    timestamp, duration, deadline)


def leg(responder_id: str, arrival: float, start: float = 0.0, path: tuple[str, ...] = ("A", "B"),
        level: float = 0.3) -> Leg:
    return Leg(responder_id, start, arrival, path, level)


def team(*legs: Leg) -> Option:
    """An Option from legs, sorted by responder id like ers.eligibility builds them."""
    return Option(tuple(sorted(legs, key=lambda item: item.responder_id)))


def simulate(world: World, incidents: Optional[Sequence[Any]] = None) -> SimulationResult:
    chosen = world.scenario.incidents if incidents is None else incidents
    return run_simulation(chosen, world.planning, world.oracle, world.config)

