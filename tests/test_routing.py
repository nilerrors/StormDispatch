import itertools

import pytest

from ers.belief_model import BeliefModel
from ers.config import Config
from ers.loading import load_scenario
from ers.routing import Route, RouteOracle
from tests.builders import write_scenario

LEVEL = 0.3


def build(tmp_path, roads, report_lines=(), nodes=None, pricing="free_flow"):
    scenario = load_scenario(write_scenario(tmp_path, roads, report_lines=report_lines, nodes=nodes))
    beliefs = BeliefModel(scenario, Config(pricing_mode=pricing))
    return scenario, beliefs, RouteOracle(scenario, beliefs)


def both_ways(a, b, distance, speed):
    return [(a, b, distance, speed), (b, a, distance, speed)]


def test_cheapest_route_is_not_the_one_with_fewest_roads(tmp_path):
    # What: UCS picks the cheapest route even when another route uses fewer roads.
    # Why: this is exactly where BFS fails; costs are times, not step counts.
    # By hand: A to D directly is 1000 m at 15 m/s = 66.67 s (1 road). A, B, C, D is 3 roads of 300 m at
    #   30 m/s = 10 s each = 30 s. So UCS must return A, B, C, D with cost 30.
    roads = both_ways("A", "D", 1000, 15) + both_ways("A", "B", 300, 30) + both_ways("B", "C", 300, 30) + both_ways("C", "D", 300, 30)
    _, _, oracle = build(tmp_path, roads)
    assert oracle.route("A", "D", LEVEL) == Route(pytest.approx(30.0), ("A", "B", "C", "D"))


def test_one_way_roads_are_respected(tmp_path):
    # What: with only the road A to B, B cannot reach A. Why: roads are never assumed symmetric.
    _, _, oracle = build(tmp_path, [("A", "B", 100, 10), ("B", "C", 100, 10), ("C", "B", 100, 10)])
    assert oracle.route("A", "B", LEVEL) is not None
    assert oracle.route("B", "A", LEVEL) is None


def test_unreachable_node_and_trivial_route(tmp_path):
    # What: an isolated node gives None; a route from a node to itself costs 0 and is the single node.
    # Why: a responder already at the incident needs no travel; an unreachable incident must not crash the search.
    _, _, oracle = build(tmp_path, both_ways("A", "B", 100, 10), nodes=["A", "B", "Z"])
    assert oracle.route("A", "Z", LEVEL) is None
    assert oracle.route("A", "A", LEVEL) == Route(0.0, ("A",))


def test_unknown_node_is_an_error(tmp_path):
    # What: asking for a node that is not in the graph raises ValueError. Why: a typo must not look like 'unreachable'.
    _, _, oracle = build(tmp_path, both_ways("A", "B", 100, 10))
    with pytest.raises(ValueError):
        oracle.route("A", "Q", LEVEL)


def test_equal_cost_routes_are_broken_by_node_id(tmp_path):
    # What: when two routes cost the same, the one through the alphabetically first node wins, every time.
    # Why: reproducible results (the project requires deterministic output).
    # By hand: A, B, D and A, C, D both cost 10 + 10 = 20. Neighbours are visited in alphabetical order,
    #   so D is first reached through B, and C offers no strictly cheaper way.
    roads = both_ways("A", "B", 300, 30) + both_ways("B", "D", 300, 30) + both_ways("A", "C", 300, 30) + both_ways("C", "D", 300, 30)
    _, _, oracle = build(tmp_path, roads)
    assert oracle.route("A", "D", LEVEL).path == ("A", "B", "D")


def test_exclusion_level_decides_reachability(tmp_path):
    # What: a road with high P(Blocked) is unusable at low levels and usable once the level is above its P(Blocked).
    # Why: this is the relaxation mechanism; the comparison is strict (P(Blocked) must be below the level).
    # By hand: three Blocked reports in Storm give P(Blocked) = 0.998 (see the status test). At levels 0.3, 0.6
    #   and 0.9 the only road A to B is excluded; at level 1.0 it is allowed since 0.998 < 1.0.
    reports = ["A,B,Storm,Citizen,Blocked", "A,B,Storm,Police,Blocked", "A,B,Storm,Sensor,Blocked"]
    _, _, oracle = build(tmp_path, both_ways("A", "B", 100, 10), report_lines=reports)
    assert oracle.route("A", "B", 0.3) is None and oracle.route("A", "B", 0.9) is None
    assert oracle.route("A", "B", 1.0) == Route(pytest.approx(10.0), ("A", "B"))
    assert oracle.route("B", "A", 0.3) is not None    # the reverse road has no reports


@pytest.mark.parametrize("mode, cost_low, path_low, cost_high, path_high", [
    ("free_flow", 111.0, ("N2", "H1", "N4", "N3"), 92.6, ("N2", "N4", "N3")),
    ("expected_evidence_only", 111.0, ("N2", "H1", "N4", "N3"), 111.0, ("N2", "H1", "N4", "N3")),
    ("expected_all", 122.549, ("N2", "H1", "N4", "N3"), 117.848, ("N2", "N4", "N3")),
])
def test_scenario1_routes_from_n2_to_n3(scenario1, mode, cost_low, path_low, cost_high, path_high):
    # What: the route N2 to N3 at level 0.3 and at level 0.6, in each pricing mode.
    # Why: shows how relaxing the level and the pricing mode interact on a real case.
    # (The traffic effect is switched off here, so the hand numbers below apply; the next test uses the default multipliers.)
    # By hand: at 0.3 the roads N2 to N4 (0.527) and H1 to N3 (0.998) are excluded, so the route is N2, H1, N4, N3.
    #   Free flow: 721/15 + 340/30 + 774/15 = 48.067 + 11.333 + 51.6 = 111.0.
    #   At 0.6 the road N2 to N4 is allowed: free flow 615/15 + 774/15 = 41 + 51.6 = 92.6, which is cheaper.
    #   expected_all: the three roads of the first route have no reports, so each is multiplied by 1.10405:
    #   111.0 * 1.10405 = 122.55. The second route is 41 * 1.48485 (N2 to N4 has reports) + 51.6 * 1.10405
    #   = 60.88 + 56.97 = 117.85. expected_evidence_only: the unreported roads stay at free flow, so the
    #   second route costs 60.88 + 51.6 = 112.48, which is MORE than 111.0, so relaxing the level does not help.
    beliefs = BeliefModel(scenario1, Config(pricing_mode=mode, traffic_multipliers={"Low": 1.0, "Medium": 1.0, "High": 1.0}))
    oracle = RouteOracle(scenario1, beliefs)
    low, high = oracle.route("N2", "N3", 0.3), oracle.route("N2", "N3", 0.6)
    assert low.path == path_low and low.time == pytest.approx(cost_low, rel=1e-4)
    assert high.path == path_high and high.time == pytest.approx(cost_high, rel=1e-4)


@pytest.mark.parametrize("mode, cost_low, path_low, cost_high, path_high", [
    ("free_flow", 111.0, ("N2", "H1", "N4", "N3"), 92.6, ("N2", "N4", "N3")),
    ("expected_evidence_only", 111.920, ("N2", "H1", "N4", "N3"), 111.920, ("N2", "H1", "N4", "N3")),
    ("expected_all", 123.565, ("N2", "H1", "N4", "N3"), 122.375, ("N2", "N4", "N3")),
])
def test_scenario1_routes_with_the_default_traffic_effect(scenario1, mode, cost_low, path_low, cost_high, path_high):
    # What: the same routes with the default traffic multipliers (1.0 / 1.1 / 1.25).
    # By hand: each leg is multiplied by the expected traffic multiplier of its road, between 1.004 and 1.013 on these
    #   roads (the sequences are mostly Low). For example evidence_only, first route: 48.067 * 1.0133 + 11.333 * 1.0044
    #   + 51.6 * 1.0044 = 48.708 + 11.383 + 51.828 = 111.92. The ranking of the routes does not change.
    beliefs = BeliefModel(scenario1, Config(pricing_mode=mode))
    oracle = RouteOracle(scenario1, beliefs)
    low, high = oracle.route("N2", "N3", 0.3), oracle.route("N2", "N3", 0.6)
    assert low.path == path_low and low.time == pytest.approx(cost_low, rel=1e-4)
    assert high.path == path_high and high.time == pytest.approx(cost_high, rel=1e-4)


def cheapest_by_brute_force(scenario, beliefs, source, level):
    """Try every simple path (no repeated node) from source and keep the cheapest cost to each node."""
    best = {source: 0.0}

    def walk(node, cost, visited):
        for (a, b) in scenario.roads:
            if a == node and b not in visited and beliefs.allowed((a, b), level):
                new_cost = cost + beliefs.edge_time((a, b))
                if new_cost < best.get(b, float("inf")):
                    best[b] = new_cost
                walk(b, new_cost, visited | {b})

    walk(source, 0.0, {source})
    return best


@pytest.mark.parametrize("level", [0.3, 0.6])
def test_ucs_equals_brute_force_on_scenario1(scenario1, level):
    # What: UCS gives the same cheapest cost as trying every path, for every pair of nodes of Scenario 1.
    # Why: this is the optimality claim of UCS, tested directly on a graph small enough to enumerate (5 nodes).
    # By hand: pick one pair and list its few simple paths, as in the N2 to N3 test above.
    beliefs = BeliefModel(scenario1, Config(pricing_mode="expected_evidence_only"))
    oracle = RouteOracle(scenario1, beliefs)
    for source in scenario1.nodes:
        expected = cheapest_by_brute_force(scenario1, beliefs, source, level)
        for target in scenario1.nodes:
            route = oracle.route(source, target, level)
            if target in expected:
                assert route is not None and route.time == pytest.approx(expected[target], abs=1e-9)
            else:
                assert route is None


def test_route_time_equals_the_sum_of_its_road_times(scenario1, scenario2, scenario3):
    # What: for every pair of nodes in all three scenarios, the route cost equals the sum of the belief model's
    #   road times along the returned path, and every hop is a real, allowed road.
    # Why: the validator will recompute travel time edge by edge; this proves the search and the belief model agree.
    # By hand: add up edge_time along any returned path.
    for scenario in (scenario1, scenario2, scenario3):
        beliefs = BeliefModel(scenario, Config())
        oracle = RouteOracle(scenario, beliefs)
        for source, target in itertools.product(scenario.nodes, repeat=2):
            route = oracle.route(source, target, 0.9)
            if route is None:
                continue
            hops = list(zip(route.path, route.path[1:]))
            assert route.path[0] == source and route.path[-1] == target
            assert all(hop in scenario.roads and beliefs.allowed(hop, 0.9) for hop in hops)
            assert route.time == pytest.approx(sum(beliefs.edge_time(hop) for hop in hops), abs=1e-9)


def test_searches_are_cached_per_source_and_level(scenario1):
    # What: one search per (source, level), however many targets are asked for.
    # Why: the oracle is called many times per decision; beliefs never change, so repeating a search is wasted work.
    # By hand: three targets from N2 at 0.3 need 1 search; the same source at 0.6 needs a second; another source a third.
    oracle = RouteOracle(scenario1, BeliefModel(scenario1, Config()))
    for target in ("N1", "N3", "N4"):
        oracle.route("N2", target, 0.3)
    assert oracle.search_count == 1
    oracle.route("N2", "N3", 0.6)
    assert oracle.search_count == 2
    oracle.route("N1", "N3", 0.3)
    assert oracle.search_count == 3
    assert oracle.route("N2", "N3", 0.3) == oracle.route("N2", "N3", 0.3)
    assert oracle.search_count == 3

