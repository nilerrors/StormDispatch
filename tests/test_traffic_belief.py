import itertools
import random

import pytest

from ers.models import HMMParams
from ers.traffic_belief import elapse, filter_traffic, observe

STATES = ("Low", "Medium", "High")


@pytest.fixture
def hmm(scenario1):
    return scenario1.hmm        # initial (0.6, 0.3, 0.1); emission Low column (0.85, 0.10, 0.02)


def close(belief, expected, tolerance=1e-6):
    assert belief == pytest.approx(expected, abs=tolerance)


def test_one_observation(hmm):
    # What: the belief after a single observation Low (no elapse step for the first observation).
    # By hand: initial (0.6, 0.3, 0.1) times P(Low | state) = (0.85, 0.10, 0.02) gives 0.51, 0.03, 0.002; the sum is 0.542.
    #   Normalised: 0.51/0.542 = 0.940959, 0.03/0.542 = 0.055351, 0.002/0.542 = 0.003690.
    close(filter_traffic(["Low"], hmm), {"Low": 0.51 / 0.542, "Medium": 0.03 / 0.542, "High": 0.002 / 0.542})


def test_two_observations(hmm):
    # What: Low then Medium, so one elapse step and two observation updates.
    # By hand: start from the belief (0.940959, 0.055351, 0.003690) above. Elapse with the transition matrix
    #   (Low row 0.8/0.18/0.02, Medium row 0.15/0.7/0.15, High row 0.05/0.2/0.75):
    #   Low    0.940959*0.8  + 0.055351*0.15 + 0.003690*0.05 = 0.761255
    #   Medium 0.940959*0.18 + 0.055351*0.7  + 0.003690*0.2  = 0.208856
    #   High   0.940959*0.02 + 0.055351*0.15 + 0.003690*0.75 = 0.029889
    #   Observation Medium, column P(Medium | state) = (0.14, 0.8, 0.18): 0.106576, 0.167085, 0.005380; sum 0.279041.
    #   Normalised: 0.38193, 0.59879, 0.01928.
    close(filter_traffic(["Low", "Medium"], hmm), {"Low": 0.38193, "Medium": 0.59879, "High": 0.01928}, 1e-4)


def test_no_observations_gives_the_initial_distribution(hmm):
    # What: a road without a sequence keeps the initial distribution. Why: this is the fallback belief of such roads.
    assert filter_traffic([], hmm) == hmm.initial


def test_elapse_and_observe_building_blocks(hmm):
    # What: the two steps separately. By hand: a belief that is certain about Low moves to the Low row of the
    #   transition matrix (0.8, 0.18, 0.02); observing High then weights by P(High | state) = (0.01, 0.10, 0.80).
    certain_low = {"Low": 1.0, "Medium": 0.0, "High": 0.0}
    assert elapse(certain_low, hmm.transition) == pytest.approx({"Low": 0.8, "Medium": 0.18, "High": 0.02})
    weighted = {"Low": 0.8 * 0.01, "Medium": 0.18 * 0.10, "High": 0.02 * 0.80}   # 0.008, 0.018, 0.016
    total = sum(weighted.values())
    close(observe(elapse(certain_low, hmm.transition), "High", hmm.emission), {s: v / total for s, v in weighted.items()})


def test_belief_is_a_distribution_for_random_sequences(hmm):
    # What: for 200 random sequences the belief is non-negative and sums to 1 (normalisation after each update).
    rng = random.Random(3)
    for _ in range(200):
        belief = filter_traffic([rng.choice(STATES) for _ in range(rng.randint(0, 12))], hmm)
        assert sum(belief.values()) == pytest.approx(1.0, abs=1e-12) and all(v >= 0 for v in belief.values())


def enumerate_hidden_sequences(observations, hmm):
    """P(last hidden state | observations) by listing every possible hidden sequence (3 to the power n of them)."""
    totals = {state: 0.0 for state in hmm.initial}
    for hidden in itertools.product(hmm.initial, repeat=len(observations)):
        probability = hmm.initial[hidden[0]] * hmm.emission[hidden[0]][observations[0]]
        for step in range(1, len(observations)):
            probability *= hmm.transition[hidden[step - 1]][hidden[step]] * hmm.emission[hidden[step]][observations[step]]
        totals[hidden[-1]] += probability
    norm = sum(totals.values())
    return {state: value / norm for state, value in totals.items()}


@pytest.mark.parametrize("number", [1, 2])
def test_forward_algorithm_equals_enumeration_over_hidden_sequences(number, scenario1, scenario2):
    # What: on 150 random observation sequences (length 1 to 6) the forward algorithm gives the same belief as writing out
    #   all 3^n hidden sequences. Scenario 2 has different matrices than Scenario 1, so both are used.
    # Why: the forward algorithm is exactly that sum, arranged so that it costs n steps instead of 3^n.
    # By hand: for length 2 there are 9 hidden sequences; summing them reproduces the two-observation example above.
    model = {1: scenario1, 2: scenario2}[number].hmm
    rng = random.Random(number)
    for _ in range(150):
        observations = [rng.choice(STATES) for _ in range(rng.randint(1, 6))]
        close(filter_traffic(observations, model), enumerate_hidden_sequences(observations, model), 1e-12)


def test_repeated_evidence_concentrates_the_belief(hmm):
    # What: ten Low observations in a row make the belief almost certain about Low. Why: repeated agreeing evidence.
    assert filter_traffic(["Low"] * 10, hmm)["Low"] > 0.9
    assert filter_traffic(["High"] * 10, hmm)["High"] > 0.9


def test_a_non_default_model_by_hand():
    # What: a two-state model where the answer is easy to compute. States S and T, the state never changes (identity
    #   transition), initial (0.5, 0.5), emission P(X | S) = 0.9, P(X | T) = 0.2.
    # By hand: after two observations X, X: S has 0.5 * 0.9 * 0.9 = 0.405 and T has 0.5 * 0.2 * 0.2 = 0.02,
    #   so P(S) = 0.405 / 0.425 = 0.952941 and P(T) = 0.047059.
    model = HMMParams(initial={"S": 0.5, "T": 0.5},
                      transition={"S": {"S": 1.0, "T": 0.0}, "T": {"S": 0.0, "T": 1.0}},
                      emission={"S": {"X": 0.9, "Y": 0.1}, "T": {"X": 0.2, "Y": 0.8}})
    close(filter_traffic(["X", "X"], model), {"S": 0.405 / 0.425, "T": 0.02 / 0.425})


def test_impossible_observation_is_an_error():
    # What: an observation that no state can produce raises ValueError. By hand: both states emit Y with probability 1.
    model = HMMParams(initial={"S": 0.5, "T": 0.5},
                      transition={"S": {"S": 0.5, "T": 0.5}, "T": {"S": 0.5, "T": 0.5}},
                      emission={"S": {"X": 0.0, "Y": 1.0}, "T": {"X": 0.0, "Y": 1.0}})
    with pytest.raises(ValueError):
        filter_traffic(["X"], model)

