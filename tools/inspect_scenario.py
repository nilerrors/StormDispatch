"""inspect_scenario.py

Prints raw facts about one scenario folder, so that claims about the data can
be checked by hand. It uses only the Python standard library.

This script is NOT part of the emergency response system. It makes no decisions.
Almost everything it prints is a plain count or a plain consistency check.
The one derived section is the last one (best-case feasibility); it is labelled.

Usage:
    python inspect_scenario.py Scenarios/Scenario1
"""
import csv
import heapq
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

EXPECTED_FILES = [
    "city_graph.json", "incidents.csv", "responders.csv", "road_reports.csv",
    "observed_traffic.csv", "road_probabilities.json", "traffic_probabilities.json",
]


# ----------------------------------------------------------------- helpers
def read_csv(path):
    """csv.DictReader silently skips completely blank lines.
    road_reports.csv and observed_traffic.csv contain such lines as separators."""
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def read_json(path):
    with open(path) as f:
        return json.load(f)


def count_blank_lines(path):
    with open(path) as f:
        return sum(1 for line in f if not line.strip())


def title(text):
    print()
    print("== " + text + " ==")


def show(label, value):
    print("  " + label + ": " + str(value))


def road_name(key):
    return key[0] + " to " + key[1]


# ------------------------------------------------------------------ graph
def facts_graph(graph):
    title("City graph")
    nodes = {n["id"]: n for n in graph["nodes"]}
    roads = {}
    duplicates = 0
    for r in graph["roads"]:
        key = (r["from"], r["to"])
        if key in roads:
            duplicates += 1
        roads[key] = r

    show("nodes", len(nodes))
    show("node types", dict(Counter(n["type"] for n in nodes.values())))
    show("directed roads", len(roads))
    show("duplicate directed roads", duplicates)
    show("road type and speed (m/s)", dict(Counter((r["road_type"], r["speed"]) for r in roads.values())))
    show("roads that mention an unknown node", [road_name(k) for k in roads if k[0] not in nodes or k[1] not in nodes])
    show("roads without a reverse road", [road_name(k) for k in roads if (k[1], k[0]) not in roads])
    show("roads whose reverse has another distance",
         [road_name(k) for k in roads if (k[1], k[0]) in roads and roads[(k[1], k[0])]["distance"] != roads[k]["distance"]])

    times = [r["distance"] / r["speed"] for r in roads.values()]
    show("free-flow travel time per road, min / max (s)", "%.1f / %.1f" % (min(times), max(times)))

    # road distance divided by straight-line distance between the node coordinates
    ratios = []
    for (a, b), r in roads.items():
        straight = math.dist((nodes[a]["x"], nodes[a]["y"]), (nodes[b]["x"], nodes[b]["y"]))
        ratios.append(r["distance"] / straight)
    show("road distance / straight-line distance, min / max", "%.3f / %.3f" % (min(ratios), max(ratios)))
    show("roads shorter than the straight line", sum(1 for x in ratios if x < 1.0))

    # how many nodes can each node reach when every road is open?
    neighbours = defaultdict(list)
    for (a, b) in roads:
        neighbours[a].append(b)
    smallest = len(nodes)
    for start in nodes:
        seen, stack = {start}, [start]
        while stack:
            u = stack.pop()
            for v in neighbours[u]:
                if v not in seen:
                    seen.add(v)
                    stack.append(v)
        smallest = min(smallest, len(seen))
    show("fewest nodes reachable from any node (all roads open)", "%d of %d" % (smallest, len(nodes)))
    show("dead ends (nodes with exactly one outgoing road)", sorted(n for n in nodes if len(neighbours[n]) == 1))
    return nodes, roads


# -------------------------------------------------------------- responders
def facts_responders(responders, nodes):
    title("Responders")
    show("count", len(responders))
    show("by type", dict(Counter(r["type"] for r in responders)))
    show("by availability", dict(Counter(r["availability"] for r in responders)))
    show("start location not in graph", [r["responder_id"] for r in responders if r["start_location"] not in nodes])
    show("Busy with time_until_available = 0, or Available with time > 0",
         [r["responder_id"] for r in responders
          if (r["availability"] == "Busy" and float(r["time_until_available"]) == 0)
          or (r["availability"] == "Available" and float(r["time_until_available"]) > 0)])
    for r in responders:
        print("  %s %s at %s, %s (%s s), capabilities: %s" % (
            r["responder_id"], r["type"], r["start_location"], r["availability"],
            r["time_until_available"], r["capabilities"]))


# --------------------------------------------------------------- incidents
def facts_incidents(incidents, responders, nodes):
    title("Incidents")
    show("count", len(incidents))
    show("by priority", dict(Counter(i["priority"] for i in incidents)))
    show("by required capability", dict(Counter(i["required_capability"] for i in incidents)))
    offered = set()
    for r in responders:
        offered.update(r["capabilities"].split(";"))
    show("required capabilities that no responder has", sorted({i["required_capability"] for i in incidents} - offered))
    show("location not in graph", [i["incident_id"] for i in incidents if i["location"] not in nodes])
    stamps = [float(i["timestamp"]) for i in incidents]
    show("file sorted by timestamp", stamps == sorted(stamps))
    show("deadline earlier than timestamp", [i["incident_id"] for i in incidents if float(i["deadline"]) < float(i["timestamp"])])
    show("smallest (deadline - timestamp) in s", min(float(i["deadline"]) - float(i["timestamp"]) for i in incidents))
    same = Counter((i["location"], i["timestamp"]) for i in incidents)
    show("several incidents at the same node and time", [k for k, v in same.items() if v > 1])
    for i in incidents:
        print("  %s at %s, %s, needs '%s', appears %s, deadline %s, handling %s s" % (
            i["incident_id"], i["location"], i["priority"], i["required_capability"],
            i["timestamp"], i["deadline"], i["time_required"]))


# ------------------------------------------------------------ road reports
def facts_reports(reports, roads, path):
    title("Road reports")
    show("rows", len(reports))
    show("blank lines in the file", count_blank_lines(path))
    by_road = defaultdict(list)
    for r in reports:
        by_road[(r["from"], r["to"])].append(r)

    show("directed roads with reports", "%d of %d" % (len(by_road), len(roads)))
    show("reported roads that are not in the graph", [road_name(k) for k in by_road if k not in roads])
    show("rows per source", dict(Counter(r["source"] for r in reports)))
    show("rows per reported status", dict(Counter(r["reported_status"] for r in reports)))
    show("weather per reported road", dict(Counter(v[0]["weather"] for v in by_road.values())))
    show("roads not reported by exactly Citizen, Police and Sensor once each",
         [road_name(k) for k, v in by_road.items() if sorted(x["source"] for x in v) != ["Citizen", "Police", "Sensor"]])
    show("roads with more than one weather value", [road_name(k) for k, v in by_road.items() if len({x["weather"] for x in v}) > 1])
    show("reported roads whose reverse road has no report", [road_name(k) for k in by_road if (k[1], k[0]) not in by_road])
    show("reverse roads with a different weather",
         [road_name(k) for k in by_road if k[0] < k[1] and (k[1], k[0]) in by_road
          and by_road[k][0]["weather"] != by_road[(k[1], k[0])][0]["weather"]])
    disagree = []
    for k in by_road:
        rev = (k[1], k[0])
        if k[0] < k[1] and rev in by_road:
            mine = sorted((x["source"], x["reported_status"]) for x in by_road[k])
            theirs = sorted((x["source"], x["reported_status"]) for x in by_road[rev])
            if mine != theirs:
                disagree.append(k[0] + " and " + k[1])
    show("road pairs where the two directions have different reports", disagree)
    show("roads where the three sources do not all agree",
         [road_name(k) for k, v in by_road.items() if len({x["reported_status"] for x in v}) > 1])
    return by_road


# -------------------------------------------------------- observed traffic
def facts_traffic(observations, roads, path):
    title("Observed traffic (historic)")
    show("rows", len(observations))
    show("blank lines in the file", count_blank_lines(path))
    by_road = defaultdict(list)
    for o in observations:
        by_road[(o["from"], o["to"])].append(o)

    show("directed roads with observations", "%d of %d" % (len(by_road), len(roads)))
    show("observed roads that are not in the graph", [road_name(k) for k in by_road if k not in roads])
    show("sequence lengths (length: number of roads)", dict(Counter(len(v) for v in by_road.values())))
    show("sequences whose observation_nr is not 1, 2, 3, ... in file order",
         [road_name(k) for k, v in by_road.items() if [int(x["observation_nr"]) for x in v] != list(range(1, len(v) + 1))])
    show("observed roads whose reverse is also observed", [road_name(k) for k in by_road if (k[1], k[0]) in by_road])
    show("all observation levels", dict(Counter(o["traffic_observation"] for o in observations)))
    for k, v in by_road.items():
        print("  %s: %s" % (road_name(k), " ".join(x["traffic_observation"][0] for x in v)))
    print("  (L = Low, M = Medium, H = High, in observation_nr order)")
    return by_road


# ------------------------------------------------------------ probabilities
def check_sums(name, table):
    """Walk through nested dictionaries and report every distribution that does not sum to 1."""
    if all(isinstance(v, (int, float)) for v in table.values()):
        total = sum(table.values())
        if abs(total - 1.0) > 1e-9:
            print("  NOT 1.0: %s sums to %s" % (name, total))
        return 1
    return sum(check_sums(name + "/" + k, v) for k, v in table.items())


def facts_probabilities(road_p, traffic_p, observations):
    title("Probability files")
    show("road_probabilities.json keys", list(road_p.keys()))
    show("traffic_probabilities.json keys", list(traffic_p.keys()))
    n1 = check_sums("road", road_p)
    n2 = check_sums("traffic", traffic_p)
    show("distributions checked for sum = 1 (a line above appears only if one fails)", n1 + n2)
    show("traffic emission labels", sorted(traffic_p["emission"].keys()))
    show("observed labels not known to the emission table",
         sorted({o["traffic_observation"] for o in observations} - set(traffic_p["emission"].keys())))
    show("do the report tables depend on weather?",
         "citizen_report keys are " + str(list(road_p["citizen_report"].keys())))


# ---------------------------------------------------------------- coverage
def facts_coverage(roads, reports_by_road, traffic_by_road):
    title("Information coverage per directed road")
    r = set(reports_by_road) & set(roads)
    t = set(traffic_by_road) & set(roads)
    show("total roads", len(roads))
    show("with reports only", len(r - t))
    show("with traffic observations only", len(t - r))
    show("with both", len(r & t))
    show("with neither", len(set(roads) - r - t))


# ------------------------------------------------- derived: best-case check
def free_flow_times(roads, source):
    """Dijkstra (uniform cost search) on distance / speed, every road open."""
    neighbours = defaultdict(list)
    for (a, b), r in roads.items():
        neighbours[a].append((b, r["distance"] / r["speed"]))
    best = {source: 0.0}
    queue = [(0.0, source)]
    while queue:
        t, u = heapq.heappop(queue)
        if t > best[u]:
            continue
        for v, w in neighbours[u]:
            if t + w < best.get(v, math.inf):
                best[v] = t + w
                heapq.heappush(queue, (t + w, v))
    return best


def facts_best_case(incidents, responders, roads):
    title("DERIVED: best-case arrival per incident")
    print("  Assumes all roads open, the responder is still at its start node, and no other")
    print("  incident competes for it. This is an optimistic lower bound, not a plan.")
    cache = {}
    for i in incidents:
        best = None
        for r in responders:
            if i["required_capability"] not in r["capabilities"].split(";"):
                continue
            if r["start_location"] not in cache:
                cache[r["start_location"]] = free_flow_times(roads, r["start_location"])
            leave = max(float(i["timestamp"]), float(r["time_until_available"]))
            arrive = leave + cache[r["start_location"]].get(i["location"], math.inf)
            if best is None or arrive < best[0]:
                best = (arrive, r["responder_id"])
        if best is None:
            print("  %s: no capable responder exists" % i["incident_id"])
            continue
        verdict = "within deadline" if best[0] <= float(i["deadline"]) else "DEADLINE MISSED even in best case"
        print("  %s: best arrival %.1f s by %s, deadline %s s, %s" % (
            i["incident_id"], best[0], best[1], i["deadline"], verdict))


# -------------------------------------------------------------------- main
def main():
    if len(sys.argv) != 2:
        print("Usage: python inspect_scenario.py <scenario folder>")
        sys.exit(1)
    folder = Path(sys.argv[1])
    print("Scenario folder: " + str(folder))

    title("Files")
    missing = [f for f in EXPECTED_FILES if not (folder / f).exists()]
    for f in EXPECTED_FILES:
        show(f, "MISSING" if f in missing else "found")
    extra = sorted(p.name for p in folder.iterdir() if p.name not in EXPECTED_FILES)
    show("other files in the folder", extra)
    if missing:
        print("Cannot continue, files are missing.")
        sys.exit(1)

    graph = read_json(folder / "city_graph.json")
    incidents = read_csv(folder / "incidents.csv")
    responders = read_csv(folder / "responders.csv")
    reports = read_csv(folder / "road_reports.csv")
    observations = read_csv(folder / "observed_traffic.csv")
    road_p = read_json(folder / "road_probabilities.json")
    traffic_p = read_json(folder / "traffic_probabilities.json")

    nodes, roads = facts_graph(graph)
    facts_responders(responders, nodes)
    facts_incidents(incidents, responders, nodes)
    reports_by_road = facts_reports(reports, roads, folder / "road_reports.csv")
    traffic_by_road = facts_traffic(observations, roads, folder / "observed_traffic.csv")
    facts_probabilities(road_p, traffic_p, observations)
    facts_coverage(roads, reports_by_road, traffic_by_road)
    facts_best_case(incidents, responders, roads)


if __name__ == "__main__":
    main()
