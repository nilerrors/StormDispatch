"""The planning pipeline shared by run.py and the evaluation tools: scenario and config to beliefs and a simulated plan."""
from __future__ import annotations

from dataclasses import dataclass

from ers.belief_model import BeliefModel
from ers.config import Config
from ers.models import Scenario
from ers.routing import RouteOracle
from ers.simulation import SimulationResult, run_simulation


@dataclass(frozen=True)
class PlanOutcome:
    beliefs: BeliefModel
    result: SimulationResult


def plan_scenario(scenario: Scenario, config: Config) -> PlanOutcome:
    """Build the beliefs and the route oracle from the incident-free scenario, then run the event loop."""
    planning = scenario.without_incidents()       # planning code never receives an incident list
    beliefs = BeliefModel(planning, config)
    oracle = RouteOracle(planning, beliefs)
    return PlanOutcome(beliefs, run_simulation(scenario.incidents, planning, oracle, config))

