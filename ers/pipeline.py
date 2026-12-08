"""The planning pipeline shared by run.py and the evaluation tools: scenario and config to beliefs and a simulated plan.

plan_scenario       a scenario folder: its incidents.csv is replayed with the release rule (ers/releases.py)
plan_generated_day  the city plus a live IncidentGenerator: incidents are released as the day runs
Both move idle responders when config.reposition is mlp or historical (the trained model file is then loaded).
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from ers.belief_model import BeliefModel
from ers.config import Config
from ers.models import Scenario
from ers.releases import GeneratorSource
from ers.routing import RouteOracle
from ers.simulation import Repositioning, SimulationResult, run_simulation


@dataclass(frozen=True)
class PlanOutcome:
    beliefs: BeliefModel
    result: SimulationResult


def make_repositioning(planning: Scenario, config: Config) -> Optional[Repositioning]:
    """None when reposition is off; otherwise the demand function of the trained model file.
    numpy (for the model) is only imported here, so the planner without repositioning needs only the standard library."""
    if config.reposition == "off":
        return None
    from ers.demand import DemandModel
    path = Path(config.demand_model)
    if not path.is_file() and not path.is_absolute():
        path = Path(__file__).resolve().parent.parent / path      # relative to the repository, not the current folder
    if not path.is_file():
        raise FileNotFoundError(f"{config.demand_model} not found: train it with python -m experiments.train_demand "
                                f"train ..., or run without repositioning (--config configs/no_reposition.json)")
    model = DemandModel.load(path, planning.nodes)
    if config.reposition == "mlp":
        return Repositioning(model.predict, model.zones)
    return Repositioning(lambda t, released: model.predict_historical(t), model.zones)


def plan_scenario(scenario: Scenario, config: Config) -> PlanOutcome:
    """Build the beliefs and the route oracle from the incident-free scenario, then run the event loop."""
    planning = scenario.without_incidents()       # planning code never receives an incident list
    beliefs = BeliefModel(planning, config)
    oracle = RouteOracle(planning, beliefs)
    return PlanOutcome(beliefs, run_simulation(scenario.incidents, planning, oracle, config,
                                               make_repositioning(planning, config)))


def plan_generated_day(city: Scenario, generator: Any, config: Config) -> tuple[PlanOutcome, Scenario]:
    """Run one generated day. Returns the outcome and the scenario with the released incidents filled in, so that
    statistics and the validator can check the run exactly as for a scenario folder."""
    planning = city.without_incidents()
    beliefs = BeliefModel(planning, config)
    source = GeneratorSource(generator, planning.nodes)
    result = run_simulation(source, planning, RouteOracle(planning, beliefs), config,
                            make_repositioning(planning, config))
    played = dataclasses.replace(city, incidents=tuple(sorted(source.released, key=lambda i: (i.timestamp, i.id))))
    return PlanOutcome(beliefs, result), played

