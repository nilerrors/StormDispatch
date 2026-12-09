"""Route search: uniform cost search with graph search, and a cache of its results.

Uniform cost search (UCS) always expands the node with the smallest path cost g(n) so far.
Graph search keeps a closed set so that a node is expanded at most once. With non-negative
road costs the first time a node is removed from the frontier its cost is the cheapest possible.
(This is Dijkstra's algorithm.) The search is not stopped at a goal, so one run from a source
gives the cheapest cost to every node that can be reached.
"""
from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from typing import Callable, Optional

from ers.belief_model import BeliefModel
from ers.models import RoadKey, Scenario

OutEdges = dict[str, list[str]]
EdgeCost = Callable[[str, str], Optional[float]]


@dataclass(frozen=True)
class Route:
    time: float                 # seconds
    path: tuple[str, ...]       # node ids from source to target, both included


def build_out_edges(scenario: Scenario) -> OutEdges:
    """Neighbours of every node, sorted by id so that ties are always broken the same way."""
    out_edges: OutEdges = {node_id: [] for node_id in scenario.nodes}
    for source, target in scenario.roads:
        out_edges[source].append(target)
    for neighbours in out_edges.values():
        neighbours.sort()
    return out_edges


def uniform_cost_search(source: str, out_edges: OutEdges, edge_cost: EdgeCost) -> tuple[dict[str, float], dict[str, str]]:
    """Cheapest cost from source to every reachable node, and the parent of each node on its cheapest path.

    edge_cost(a, b) returns the cost of the road a to b, or None if the road may not be used.
    """
    frontier: list[tuple[float, str]] = [(0.0, source)]   # (path cost, node), cheapest first
    best_known: dict[str, float] = {source: 0.0}
    parent: dict[str, str] = {}
    closed: dict[str, float] = {}                          # expanded nodes and their final cost
    while frontier:
        cost, node = heapq.heappop(frontier)
        if node in closed:
            continue                                       # an older, more expensive frontier entry
        closed[node] = cost
        for neighbour in out_edges.get(node, []):
            if neighbour in closed:
                continue
            step = edge_cost(node, neighbour)
            if step is None:
                continue
            new_cost = cost + step
            if new_cost < best_known.get(neighbour, math.inf):
                best_known[neighbour] = new_cost
                parent[neighbour] = node
                heapq.heappush(frontier, (new_cost, neighbour))
    return closed, parent


def rebuild_path(source: str, target: str, parent: dict[str, str]) -> tuple[str, ...]:
    path = [target]
    while path[-1] != source:
        path.append(parent[path[-1]])
    path.reverse()
    return tuple(path)


class RouteOracle:
    """Answers 'cheapest route from source to target at exclusion level L' and remembers the searches.

    The beliefs are fixed for the whole run, so a search result never goes out of date.
    """

    def __init__(self, scenario: Scenario, beliefs: BeliefModel) -> None:
        self._nodes = set(scenario.nodes)
        self._out_edges = build_out_edges(scenario)
        self._beliefs = beliefs
        self._cache: dict[tuple[str, float], tuple[dict[str, float], dict[str, str]]] = {}
        self._routes: dict[tuple[str, str, float], Optional[Route]] = {}   # answers already given (Route is immutable)
        self.search_count = 0   # number of searches actually run (for tests and diagnostics)

    def route(self, source: str, target: str, level: float) -> Optional[Route]:
        """The cheapest route, or None if the target cannot be reached without a road that level excludes."""
        key = (source, target, level)
        if key in self._routes:
            return self._routes[key]
        route = self._route(source, target, level)
        self._routes[key] = route
        return route

    def _route(self, source: str, target: str, level: float) -> Optional[Route]:
        for node in (source, target):
            if node not in self._nodes:
                raise ValueError(f"unknown node {node!r}")
        if source == target:
            return Route(0.0, (source,))
        costs, parent = self._search(source, level)
        if target not in costs:
            return None
        return Route(costs[target], rebuild_path(source, target, parent))

    def _search(self, source: str, level: float) -> tuple[dict[str, float], dict[str, str]]:
        cache_key = (source, level)
        if cache_key not in self._cache:
            self._cache[cache_key] = uniform_cost_search(source, self._out_edges, self._edge_cost_at(level))
            self.search_count += 1
        return self._cache[cache_key]

    def _edge_cost_at(self, level: float) -> EdgeCost:
        beliefs = self._beliefs

        def edge_cost(source: str, target: str) -> Optional[float]:
            key: RoadKey = (source, target)
            if not beliefs.allowed(key, level):
                return None
            return beliefs.edge_time(key)

        return edge_cost

