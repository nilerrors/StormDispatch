"""Per-road beliefs and the road costs derived from them.

Built once per run. The beliefs never change during a run, so every cost is a constant.

Two beliefs are kept per road: the status belief (Bayes, ers/status_belief.py) and the traffic belief
(HMM, ers/traffic_belief.py). Two separate things are derived from them:
  - p_blocked: used to EXCLUDE the road (and in the risk summary). Always computed from the
    reports if there are any, and from the weather prior (summed over weather) if there are none.
  - the cost multiplier: used to PRICE the road. Depends on config.pricing_mode:
        free_flow               every road costs its free-flow time
        expected_evidence_only  status multiplier only for roads with reports,
                                traffic multiplier only for roads with a traffic sequence
        expected_all            expected multipliers on every road (prior and initial HMM
                                distribution as fallback)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from ers.config import Config
from ers.models import Road, RoadKey, Scenario
from ers.status_belief import status_posterior
from ers.traffic_belief import filter_traffic


@dataclass(frozen=True)
class RoadBelief:
    free_flow_time: float       # seconds
    p_blocked: float
    status_multiplier: float
    traffic_multiplier: float
    has_reports: bool           # the status belief comes from evidence, not from the prior
    has_traffic: bool           # the road has an observed traffic sequence
    posterior: dict[str, float]         # status belief
    traffic_belief: dict[str, float]    # traffic belief: filtered if there is a sequence, else the initial distribution

    @property
    def edge_time(self) -> float:
        return self.free_flow_time * self.status_multiplier * self.traffic_multiplier


def expected_multiplier_given_not_blocked(posterior: dict[str, float], multipliers: dict[str, float]) -> float:
    """Expected status multiplier over Open and Congested, ignoring the Blocked mass.

    (P(Open) * m_open + P(Congested) * m_congested) / (P(Open) + P(Congested))
    """
    usable = posterior["Open"] + posterior["Congested"]
    if usable <= 0:
        return 1.0  # the road is blocked for sure; it is excluded at every level, so this value is never used
    weighted = posterior["Open"] * multipliers["Open"] + posterior["Congested"] * multipliers["Congested"]
    return weighted / usable


def status_multiplier_for(has_reports: bool, posterior: dict[str, float], config: Config) -> float:
    if config.pricing_mode == "free_flow":
        return 1.0
    if config.pricing_mode == "expected_evidence_only" and not has_reports:
        return 1.0
    return expected_multiplier_given_not_blocked(posterior, config.status_multipliers)


def traffic_multiplier_for(has_traffic: bool, traffic_belief: dict[str, float], config: Config) -> float:
    """Expected traffic multiplier of a road under its traffic belief.

        free_flow               1.0
        expected_evidence_only  the expectation if the road has a traffic sequence, else 1.0
        expected_all            the expectation; roads without a sequence use the initial distribution
    """
    if config.pricing_mode == "free_flow":
        return 1.0
    if config.pricing_mode == "expected_evidence_only" and not has_traffic:
        return 1.0
    return sum(probability * config.traffic_multipliers[state] for state, probability in traffic_belief.items())


def build_road_belief(road: Road, scenario: Scenario, config: Config) -> RoadBelief:
    road_reports = scenario.reports.get(road.key)
    has_reports = road_reports is not None
    weather = road_reports.weather if road_reports else None
    reports = road_reports.reports if road_reports else ()
    posterior = status_posterior(weather, reports, scenario.road_cpt)
    has_traffic = road.key in scenario.traffic
    traffic_belief = filter_traffic(scenario.traffic.get(road.key, ()), scenario.hmm)
    return RoadBelief(
        free_flow_time=road.free_flow_time,
        p_blocked=posterior["Blocked"],
        status_multiplier=status_multiplier_for(has_reports, posterior, config),
        traffic_multiplier=traffic_multiplier_for(has_traffic, traffic_belief, config),
        has_reports=has_reports,
        has_traffic=has_traffic,
        posterior=posterior,
        traffic_belief=traffic_belief,
    )


class BeliefModel:
    def __init__(self, scenario: Scenario, config: Config) -> None:
        missing = sorted(set(scenario.hmm.initial) - set(config.traffic_multipliers))
        if missing:
            raise ValueError(f"traffic_multipliers has no value for the traffic states {missing}")
        self._beliefs: dict[RoadKey, RoadBelief] = {
            key: build_road_belief(road, scenario, config) for key, road in scenario.roads.items()
        }

    def road_keys(self) -> list[RoadKey]:
        return list(self._beliefs)

    def belief(self, key: RoadKey) -> RoadBelief:
        return self._beliefs[key]

    def p_blocked(self, key: RoadKey) -> float:
        return self._beliefs[key].p_blocked

    def edge_time(self, key: RoadKey) -> float:
        """Seconds to drive the road under the belief: free flow time * status multiplier * traffic multiplier."""
        return self._beliefs[key].edge_time

    def allowed(self, key: RoadKey, level: float) -> bool:
        """A road may be used at a level if P(Blocked) is strictly below the level."""
        return self._beliefs[key].p_blocked < level

    def has_reports(self, key: RoadKey) -> bool:
        return self._beliefs[key].has_reports

    def passable_probability(self, path: Sequence[str]) -> float:
        """Probability that no road on the path is blocked, assuming roads are independent.

        Raises KeyError if two consecutive nodes are not joined by a road.
        """
        probability = 1.0
        for source, target in zip(path, path[1:]):
            probability *= 1.0 - self._beliefs[(source, target)].p_blocked
        return probability

