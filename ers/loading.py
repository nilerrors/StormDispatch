"""Load one scenario folder into immutable data objects.

Policy for imperfect data:
  - Data that planning cannot do without (graph, responders, incidents, probability tables)
    must be valid, otherwise a ValueError naming the file is raised.
  - Evidence that can be left out without hiding an incident (a report with an unknown source,
    a report for a road that does not exist, ...) is skipped and a message is added to
    scenario.warnings.
Nothing here assumes a fixed number of reports per road, symmetric roads or full coverage.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Optional

from ers.shifts import ALWAYS_ON_DUTY, Shifts

from ers.models import (
    PRIORITY_RANK, STATUSES, HMMParams, Incident, Node, Responder, Road, RoadCPT,
    RoadKey, RoadReports, Scenario,
)

REQUIRED_FILES = (
    "city_graph.json", "incidents.csv", "responders.csv",
    "road_probabilities.json", "traffic_probabilities.json",
)
SUM_TOLERANCE = 1e-6


# ---------------------------------------------------------------- reading helpers
def read_rows(path: Path) -> list[dict[str, str]]:
    """Read a CSV by column name. Completely blank rows are skipped."""
    rows: list[dict[str, str]] = []
    with open(path, newline="", encoding="utf-8-sig") as handle:
        for raw in csv.DictReader(handle):
            row = {}
            for key, value in raw.items():
                if key is not None:
                    row[key.strip()] = (value or "").strip()
            if any(row.values()):
                rows.append(row)
    return rows


def read_json(path: Path) -> Any:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def text_of(row: dict[str, str], column: str, source: str) -> str:
    value = row.get(column, "")
    if value == "":
        raise ValueError(f"{source}: missing value in column '{column}' (row: {row})")
    return value


def number_of(row: dict[str, str], column: str, source: str) -> float:
    text = text_of(row, column, source)
    try:
        return float(text)
    except ValueError:
        raise ValueError(f"{source}: column '{column}' is not a number: {text!r}")


def optional_number(row: dict[str, str], column: str, default: float, source: str) -> float:
    if row.get(column, "") == "":
        return default
    return number_of(row, column, source)


def split_capabilities(text: str) -> frozenset[str]:
    return frozenset(part.strip() for part in text.split(";") if part.strip())


# ---------------------------------------------------------------- graph
def make_road(item: dict[str, Any], nodes: dict[str, Node], name: str, warnings: list[str]) -> Optional[Road]:
    source, target = str(item["from"]), str(item["to"])
    if source not in nodes or target not in nodes:
        warnings.append(f"{name}: road {source} to {target} mentions an unknown node, skipped")
        return None
    distance, speed = float(item["distance"]), float(item["speed"])
    if speed <= 0 or distance < 0:
        raise ValueError(f"{name}: road {source} to {target} needs speed > 0 and distance >= 0")
    return Road(source, target, distance, speed, str(item.get("road_type", "")))


def load_graph(path: Path, warnings: list[str]) -> tuple[dict[str, Node], dict[RoadKey, Road]]:
    try:
        data = read_json(path)
        nodes: dict[str, Node] = {}
        for item in data["nodes"]:
            node = Node(str(item["id"]), str(item.get("name", item["id"])),
                        float(item["x"]), float(item["y"]), str(item.get("type", "")))
            if node.id in nodes:
                warnings.append(f"{path.name}: duplicate node {node.id}, first one kept")
            else:
                nodes[node.id] = node
        roads: dict[RoadKey, Road] = {}
        for item in data["roads"]:
            road = make_road(item, nodes, path.name, warnings)
            if road is None:
                continue
            if road.key in roads:
                warnings.append(f"{path.name}: duplicate road {road.source} to {road.target}, first one kept")
            else:
                roads[road.key] = road
        return nodes, roads
    except (KeyError, TypeError) as error:
        raise ValueError(f"{path.name}: invalid graph data, problem with {error!r}")


# ---------------------------------------------------------------- responders and incidents
def load_responders(path: Path, nodes: dict[str, Node], warnings: list[str]) -> tuple[Responder, ...]:
    responders: list[Responder] = []
    seen: set[str] = set()
    for row in read_rows(path):
        responder_id = text_of(row, "responder_id", path.name)
        start = text_of(row, "start_location", path.name)
        wait = optional_number(row, "time_until_available", 0.0, path.name)
        availability = row.get("availability", "") or "Available"
        if responder_id in seen:
            raise ValueError(f"{path.name}: duplicate responder id {responder_id}")
        if start not in nodes:
            raise ValueError(f"{path.name}: responder {responder_id} starts at unknown node {start}")
        if wait < 0:
            raise ValueError(f"{path.name}: responder {responder_id} has a negative time_until_available")
        if availability == "Available" and wait > 0:
            warnings.append(f"{path.name}: responder {responder_id} is Available but has time_until_available {wait}")
        seen.add(responder_id)
        responders.append(Responder(responder_id, row.get("type", ""), start,
                                    split_capabilities(row.get("capabilities", "")), availability, wait))
    return tuple(responders)


def make_incident(row: dict[str, str], nodes: dict[str, Node], name: str) -> Incident:
    incident_id = text_of(row, "incident_id", name)
    location = text_of(row, "location", name)
    priority = text_of(row, "priority", name)
    if location not in nodes:
        raise ValueError(f"{name}: incident {incident_id} is at unknown node {location}")
    if priority not in PRIORITY_RANK:
        raise ValueError(f"{name}: incident {incident_id} has unknown priority {priority!r}")
    duration = number_of(row, "time_required", name)
    if duration < 0:
        raise ValueError(f"{name}: incident {incident_id} has a negative time_required")
    required = split_capabilities(text_of(row, "required_capability", name))
    if not required:
        raise ValueError(f"{name}: incident {incident_id} has no required capability")
    return Incident(incident_id, location, priority, PRIORITY_RANK[priority],
                    required, number_of(row, "timestamp", name),
                    duration, number_of(row, "deadline", name))


def incident_order(incident: Incident) -> tuple[float, str]:
    return (incident.timestamp, incident.id)


def load_incidents(path: Path, nodes: dict[str, Node]) -> tuple[Incident, ...]:
    incidents = [make_incident(row, nodes, path.name) for row in read_rows(path)]
    ids = [incident.id for incident in incidents]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{path.name}: duplicate incident ids")
    return tuple(sorted(incidents, key=incident_order))


# ---------------------------------------------------------------- probability tables
def to_distribution(values: dict[str, Any], name: str, source: str) -> dict[str, float]:
    distribution = {str(key): float(value) for key, value in values.items()}
    if any(value < 0 for value in distribution.values()):
        raise ValueError(f"{source}: {name} has a negative probability")
    if abs(sum(distribution.values()) - 1.0) > SUM_TOLERANCE:
        raise ValueError(f"{source}: {name} does not sum to 1")
    return distribution


def check_cpt_coverage(cpt: RoadCPT, source: str) -> None:
    for weather in cpt.weather_prior:
        if weather not in cpt.status_given_weather:
            raise ValueError(f"{source}: no road_status_given_weather row for weather {weather}")
    for row in cpt.status_given_weather.values():
        if set(row) != set(STATUSES):
            raise ValueError(f"{source}: road_status_given_weather rows must cover {list(STATUSES)}")
    for name, table in cpt.report_given_status.items():
        if set(table) != set(STATUSES):
            raise ValueError(f"{source}: the {name} report table needs one row per status {list(STATUSES)}")


def load_road_cpt(path: Path) -> RoadCPT:
    try:
        data = read_json(path)
        prior = to_distribution(data["weather_prior"], "weather_prior", path.name)
        status_given_weather = {
            weather: to_distribution(row, f"road_status_given_weather/{weather}", path.name)
            for weather, row in data["road_status_given_weather"].items()
        }
        reports: dict[str, dict[str, dict[str, float]]] = {}
        for key, table in data.items():
            if key.endswith("_report"):
                source = key[: -len("_report")].lower()
                reports[source] = {
                    status: to_distribution(row, f"{key}/{status}", path.name)
                    for status, row in table.items()
                }
    except (KeyError, TypeError, AttributeError) as error:
        raise ValueError(f"{path.name}: invalid probability file, problem with {error!r}")
    cpt = RoadCPT(prior, status_given_weather, reports)
    check_cpt_coverage(cpt, path.name)
    return cpt


def load_hmm(path: Path) -> HMMParams:
    try:
        data = read_json(path)
        initial = to_distribution(data["initial"], "initial", path.name)
        transition = {state: to_distribution(row, f"transition/{state}", path.name)
                      for state, row in data["transition"].items()}
        emission = {state: to_distribution(row, f"emission/{state}", path.name)
                    for state, row in data["emission"].items()}
    except (KeyError, TypeError, AttributeError) as error:
        raise ValueError(f"{path.name}: invalid traffic probability file, problem with {error!r}")
    if set(transition) != set(initial) or set(emission) != set(initial):
        raise ValueError(f"{path.name}: initial, transition and emission must use the same states")
    if any(set(row) != set(initial) for row in transition.values()):
        raise ValueError(f"{path.name}: every transition row must cover all states")
    if len({frozenset(row) for row in emission.values()}) != 1:
        raise ValueError(f"{path.name}: every emission row must cover the same observation labels")
    return HMMParams(initial, transition, emission)


# ---------------------------------------------------------------- reports and traffic
def choose_weather(key: RoadKey, values: list[str], cpt: RoadCPT, warnings: list[str]) -> Optional[str]:
    """One agreed, known weather label, or None (which later means: sum over the weather prior)."""
    distinct = set(values)
    if len(distinct) > 1:
        warnings.append(f"road_reports: conflicting weather {sorted(distinct)} on {key[0]} to {key[1]}, weather treated as unknown")
        return None
    if len(distinct) == 1:
        weather = next(iter(distinct))
        if weather in cpt.weather_prior:
            return weather
        warnings.append(f"road_reports: unknown weather {weather!r} on {key[0]} to {key[1]}, weather treated as unknown")
    return None


def load_reports(path: Path, roads: dict[RoadKey, Road], cpt: RoadCPT,
                 warnings: list[str]) -> dict[RoadKey, RoadReports]:
    reports: dict[RoadKey, list[tuple[str, str]]] = {}
    weathers: dict[RoadKey, list[str]] = {}
    for row in read_rows(path):
        key = (text_of(row, "from", path.name), text_of(row, "to", path.name))
        source = text_of(row, "source", path.name)
        status = text_of(row, "reported_status", path.name)
        if key not in roads:
            warnings.append(f"{path.name}: report for {key[0]} to {key[1]} is not a road in the graph, skipped")
        elif source.lower() not in cpt.report_given_status or status not in STATUSES:
            warnings.append(f"{path.name}: report ({source}, {status}) on {key[0]} to {key[1]} has an unknown source or status, skipped")
        else:
            reports.setdefault(key, []).append((source, status))
            if row.get("weather", ""):
                weathers.setdefault(key, []).append(row["weather"])
    return {key: RoadReports(choose_weather(key, weathers.get(key, []), cpt, warnings), tuple(items))
            for key, items in reports.items()}


def observation_labels(hmm: HMMParams) -> set[str]:
    return {label for row in hmm.emission.values() for label in row}


def observation_order(item: tuple[float, str]) -> float:
    return item[0]


def load_traffic(path: Path, roads: dict[RoadKey, Road], hmm: HMMParams,
                 warnings: list[str]) -> dict[RoadKey, tuple[str, ...]]:
    labels = observation_labels(hmm)
    collected: dict[RoadKey, list[tuple[float, str]]] = {}
    for row in read_rows(path):
        key = (text_of(row, "from", path.name), text_of(row, "to", path.name))
        label = text_of(row, "traffic_observation", path.name)
        number = number_of(row, "observation_nr", path.name)
        if key not in roads:
            warnings.append(f"{path.name}: observation for {key[0]} to {key[1]} is not a road in the graph, skipped")
        elif label not in labels:
            warnings.append(f"{path.name}: unknown traffic label {label!r} on {key[0]} to {key[1]}, skipped")
        else:
            collected.setdefault(key, []).append((number, label))
    return {key: tuple(label for _, label in sorted(items, key=observation_order))
            for key, items in collected.items()}


# ---------------------------------------------------------------- shifts
def load_shifts(path: Path, responders: tuple[Responder, ...], warnings: list[str]) -> dict[str, Shifts]:
    """shifts.csv: responder_id, shift_start, shift_end. Each row is an on-duty interval [start, end) in seconds.

    Without the file every responder is always on duty. With the file, a responder without rows is never on duty.
    """
    known = {responder.id for responder in responders}
    if not path.is_file():
        return {responder_id: ALWAYS_ON_DUTY for responder_id in known}
    collected: dict[str, list[tuple[float, float]]] = {responder_id: [] for responder_id in known}
    for row in read_rows(path):
        responder_id = text_of(row, "responder_id", path.name)
        if responder_id not in known:
            raise ValueError(f"{path.name}: shift for unknown responder {responder_id}")
        start, end = number_of(row, "shift_start", path.name), number_of(row, "shift_end", path.name)
        if start < 0 or end <= start:
            raise ValueError(f"{path.name}: responder {responder_id} has an empty or negative shift [{start}, {end})")
        collected[responder_id].append((start, end))
    shifts: dict[str, Shifts] = {}
    for responder_id, intervals in collected.items():
        intervals.sort()
        for (_, first_end), (second_start, _) in zip(intervals, intervals[1:]):
            if second_start < first_end:
                raise ValueError(f"{path.name}: responder {responder_id} has overlapping shifts")
        if not intervals:
            warnings.append(f"{path.name}: responder {responder_id} has no shift and is never on duty")
        shifts[responder_id] = tuple(intervals)
    return shifts


# ---------------------------------------------------------------- the whole scenario
def load_scenario(folder: str | Path, with_incidents: bool = True) -> Scenario:
    """Load a scenario folder. with_incidents=False loads only the city (graph, responders, shifts, roads), for a day
    whose incidents come from the generator; incidents.csv is then not needed."""
    folder = Path(folder)
    required = REQUIRED_FILES if with_incidents else tuple(n for n in REQUIRED_FILES if n != "incidents.csv")
    missing = [name for name in required if not (folder / name).is_file()]
    if missing:
        raise FileNotFoundError(f"{folder}: missing required files {missing}")
    warnings: list[str] = []
    nodes, roads = load_graph(folder / "city_graph.json", warnings)
    cpt = load_road_cpt(folder / "road_probabilities.json")
    hmm = load_hmm(folder / "traffic_probabilities.json")
    reports_path, traffic_path = folder / "road_reports.csv", folder / "observed_traffic.csv"
    reports: dict[RoadKey, RoadReports] = {}
    traffic: dict[RoadKey, tuple[str, ...]] = {}
    if reports_path.is_file():
        reports = load_reports(reports_path, roads, cpt, warnings)
    else:
        warnings.append("road_reports.csv not found, no road has reports")
    if traffic_path.is_file():
        traffic = load_traffic(traffic_path, roads, hmm, warnings)
    else:
        warnings.append("observed_traffic.csv not found, no road has a traffic sequence")
    responders = load_responders(folder / "responders.csv", nodes, warnings)
    shifts = load_shifts(folder / "shifts.csv", responders, warnings)     # before warnings is frozen below
    return Scenario(
        name=folder.name, nodes=nodes, roads=roads,
        responders=responders,
        incidents=load_incidents(folder / "incidents.csv", nodes) if with_incidents else (),
        reports=reports, traffic=traffic, road_cpt=cpt, hmm=hmm, warnings=tuple(warnings),
        shifts=shifts,
    )

