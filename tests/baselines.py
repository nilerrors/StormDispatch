"""A deliberately simple allocator used as a baseline in tests (the placeholder of step 4)."""
from __future__ import annotations

from typing import Sequence

from ers.allocation import Allocation, canonical_order, option_key
from ers.config import Config
from ers.models import Incident
from ers.state import Option


def greedy_allocate(incidents: Sequence[Incident], eligible: dict[str, list[Option]], config: Config) -> Allocation:
    """Serve incidents in canonical order, each taking the unused eligible responder that arrives first."""
    chosen: dict[str, Option] = {}
    used: set[str] = set()
    for incident in canonical_order(incidents):
        free_options = [o for o in eligible.get(incident.id, []) if o.responder_id not in used]
        if free_options:
            best = min(free_options, key=option_key)
            chosen[incident.id] = best
            used.add(best.responder_id)
    return Allocation(chosen, "greedy", 0)

