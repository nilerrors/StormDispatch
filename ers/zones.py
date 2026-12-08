"""Zones: a coarse partition of the city used to count and predict demand.

The zones are a G x G grid over the bounding box of the public node coordinates (city_graph.json). This is a
choice of this project, made from public data only; the generator's own district definition is not used.
Zone ids run column by column: zone = column * G + row, with column from x and row from y.

Each zone has an anchor: the node closest to the zone's centre (Euclidean distance on the coordinates).
A repositioned responder waits at an anchor.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass

from ers.models import Node


@dataclass(frozen=True)
class Zones:
    grid: int
    of_node: dict[str, int]         # node id to zone id
    anchors: tuple[str, ...]        # zone id to anchor node id ("" for a zone without nodes)

    @property
    def count(self) -> int:
        return self.grid * self.grid

    def zone_of(self, node: str) -> int:
        return self.of_node[node]


def make_zones(nodes: dict[str, Node], grid: int) -> Zones:
    if grid < 1:
        raise ValueError("the zone grid must be at least 1 x 1")
    xs = [node.x for node in nodes.values()]
    ys = [node.y for node in nodes.values()]
    low_x, high_x, low_y, high_y = min(xs), max(xs), min(ys), max(ys)
    width, height = (high_x - low_x) or 1.0, (high_y - low_y) or 1.0

    def cell(value: float, low: float, size: float) -> int:
        return min(grid - 1, int((value - low) / size * grid))

    of_node = {node_id: cell(node.x, low_x, width) * grid + cell(node.y, low_y, height)
               for node_id, node in nodes.items()}
    anchors = []
    for zone in range(grid * grid):
        column, row = divmod(zone, grid)
        centre = (low_x + (column + 0.5) * width / grid, low_y + (row + 0.5) * height / grid)
        members = sorted(node_id for node_id, z in of_node.items() if z == zone)
        anchors.append(min(members, key=lambda n: (math.dist((nodes[n].x, nodes[n].y), centre), n)) if members else "")
    return Zones(grid, of_node, tuple(anchors))


def city_fingerprint(nodes: dict[str, Node]) -> str:
    """A short hash of the node ids and coordinates. A demand model stores the fingerprint of the city it was trained
    on, so it is never used for another city, where its zones would mean something else."""
    text = ";".join(f"{node_id}:{nodes[node_id].x!r}:{nodes[node_id].y!r}" for node_id in sorted(nodes))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
