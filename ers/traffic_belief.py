"""Hidden Markov model for the traffic level of one road: the forward algorithm (filtering).

Hidden state   the true traffic level of the road (Low, Medium, High), one per time step
Observation    the reported level at each step (a noisy view of the hidden state)
Model          initial distribution, transition matrix, emission matrix (from traffic_probabilities.json)

The belief is P(hidden state now | all observations so far). Each new observation updates it in two steps:
  1. passage of time (elapse):  push the belief one step through the transition matrix
  2. observation update:        multiply by the probability of the observation under each state, then normalise
The first observation has no elapse step, because the initial distribution already describes its time step.
With no observations the belief stays the initial distribution.
"""
from __future__ import annotations

from typing import Sequence

from ers.models import HMMParams


def elapse(belief: dict[str, float], transition: dict[str, dict[str, float]]) -> dict[str, float]:
    """Passage of time: P(new) = sum over old of P(old) * P(new | old)."""
    return {new: sum(belief[old] * transition[old][new] for old in belief) for new in belief}


def observe(belief: dict[str, float], observation: str, emission: dict[str, dict[str, float]]) -> dict[str, float]:
    """Observation update: weight each state by P(observation | state), then normalise."""
    weighted = {state: belief[state] * emission[state][observation] for state in belief}
    total = sum(weighted.values())
    if total <= 0:
        raise ValueError(f"the observation {observation!r} has probability zero under the traffic model")
    return {state: value / total for state, value in weighted.items()}


def filter_traffic(observations: Sequence[str], hmm: HMMParams) -> dict[str, float]:
    """P(hidden state at the last observation | all observations), by the forward algorithm."""
    belief = dict(hmm.initial)
    for index, observation in enumerate(observations):
        if index > 0:
            belief = elapse(belief, hmm.transition)
        belief = observe(belief, observation, hmm.emission)
    return belief

