"""Bayesian reasoning about one road: inference by enumeration.

The model for one directed road is a small Bayes net:

    Weather --> Status --> Report 1, Report 2, ... (one node per report, any number)

The query is Status. The evidence is the list of reports, and the weather if it is known.
Inference by enumeration: write the joint probability of every combination of the hidden
variables, add up the combinations that agree on the query value, then normalise.
"""
from __future__ import annotations

from typing import Optional, Sequence

from ers.models import STATUSES, RoadCPT


def joint_probability(weather: str, status: str, reports: Sequence[tuple[str, str]], cpt: RoadCPT) -> float:
    """P(weather) * P(status | weather) * product over reports of P(report | status)."""
    probability = cpt.weather_prior[weather] * cpt.status_given_weather[weather][status]
    for source, reported_status in reports:
        probability *= cpt.report_given_status[source.lower()][status][reported_status]
    return probability


def status_posterior(weather: Optional[str], reports: Sequence[tuple[str, str]], cpt: RoadCPT) -> dict[str, float]:
    """P(Status | evidence).

    weather is the observed weather, or None when the weather is unknown.
    When it is unknown, Weather is a hidden variable and is summed out as well.
    With no reports and unknown weather this is the plain marginal P(Status).
    """
    if weather is not None and weather not in cpt.weather_prior:
        raise ValueError(f"unknown weather {weather!r}")
    weathers = [weather] if weather is not None else list(cpt.weather_prior)
    unnormalised = {status: 0.0 for status in STATUSES}
    for candidate in weathers:
        for status in STATUSES:
            unnormalised[status] += joint_probability(candidate, status, reports, cpt)
    total = sum(unnormalised.values())
    if total <= 0:
        raise ValueError("the evidence has probability zero under the model")
    return {status: value / total for status, value in unnormalised.items()}

