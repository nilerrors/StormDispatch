import pytest

from ers.belief_model import BeliefModel, expected_multiplier_given_not_blocked
from ers.config import Config

MODES = ("free_flow", "expected_evidence_only", "expected_all")


def model_for(scenario, mode: str) -> BeliefModel:
    return BeliefModel(scenario, Config(pricing_mode=mode))


def test_expected_multiplier_given_not_blocked():
    # What: the status multiplier is the average over Open and Congested only, weighted by their probabilities.
    # Why: Blocked roads are excluded, never priced, so their probability mass is left out and the rest rescaled.
    # By hand: posterior Open 0.2, Congested 0.2, Blocked 0.6 gives (0.2*1.0 + 0.2*1.5) / (0.2 + 0.2) = 0.5 / 0.4 = 1.25.
    value = expected_multiplier_given_not_blocked({"Open": 0.2, "Congested": 0.2, "Blocked": 0.6},
                                                  {"Open": 1.0, "Congested": 1.5})
    assert value == pytest.approx(1.25)


def test_certainly_blocked_road_does_not_divide_by_zero():
    # What: if Blocked has probability 1 the multiplier falls back to 1.0 instead of dividing by zero.
    # Why: such a road is excluded at every level, so the number is never used, but it must not crash.
    assert expected_multiplier_given_not_blocked({"Open": 0.0, "Congested": 0.0, "Blocked": 1.0},
                                                 {"Open": 1.0, "Congested": 1.5}) == 1.0


NO_TRAFFIC_EFFECT = {"Low": 1.0, "Medium": 1.0, "High": 1.0}


@pytest.mark.parametrize("multipliers, cost_n1_n2, cost_h1_n2_by_mode", [
    # N1 to N2 has reports and a sequence; H1 to N2 has a sequence but no reports. Values for (free_flow, evidence_only, expected_all).
    (NO_TRAFFIC_EFFECT, 76.717, (48.0667, 48.0667, 53.068)),
    (None, 77.767, (48.0667, 48.265, 53.287)),    # None means the default traffic multipliers 1.0 / 1.1 / 1.25
])
@pytest.mark.parametrize("mode_index, mode", list(enumerate(MODES)))
def test_pricing_modes_on_scenario1(scenario1, mode_index, mode, multipliers, cost_n1_n2, cost_h1_n2_by_mode):
    # What: road costs in the three pricing modes, without and with the traffic effect.
    # Why: pricing_mode decides whether missing data makes a road look slower; this pins the behaviours.
    # By hand, N1 to N2: 775 m / 15 m/s = 51.6667 s. Its status posterior is (0.014337, 0.458781, 0.526882), so the
    #   status multiplier is 0.702509 / 0.473118 = 1.48485 and the cost is 76.717 (free_flow: 51.6667).
    #   With the default traffic multipliers its traffic belief (0.8715, 0.123, 0.0055) gives 0.8715 + 0.123*1.1 + 0.0055*1.25
    #   = 1.01368, so the cost is 76.717 * 1.01368 = 77.767.
    # By hand, H1 to N2: 721 / 15 = 48.0667 s. No reports: the marginal (0.685, 0.18, 0.135) gives status multiplier
    #   0.955 / 0.865 = 1.10405 in expected_all (53.068), and 1.0 in the other modes. With traffic its sequence belief gives a
    #   multiplier of 1.00412 (48.265 and 53.287).
    config = Config(pricing_mode=mode) if multipliers is None else Config(pricing_mode=mode, traffic_multipliers=multipliers)
    beliefs = BeliefModel(scenario1, config)
    expected_n1_n2 = 51.6667 if mode == "free_flow" else cost_n1_n2
    assert beliefs.edge_time(("N1", "N2")) == pytest.approx(expected_n1_n2, rel=1e-4)
    assert beliefs.edge_time(("H1", "N2")) == pytest.approx(cost_h1_n2_by_mode[mode_index], rel=1e-4)


def test_blocking_belief_does_not_depend_on_pricing_mode(scenario1, scenario3):
    # What: p_blocked is identical in all three pricing modes, for every road.
    # Why: exclusion and the risk summary must use P(Blocked) in every mode; pricing only changes costs.
    # By hand: p_blocked comes only from status_posterior, which never sees the pricing mode.
    for scenario in (scenario1, scenario3):
        reference = model_for(scenario, "expected_all")
        for mode in MODES:
            other = model_for(scenario, mode)
            for key in reference.road_keys():
                assert other.p_blocked(key) == reference.p_blocked(key)


def test_roads_without_reports_use_the_prior_for_blocking(scenario3):
    # What: in Scenario 3, 14 roads have reports and the other 46 have P(Blocked) = 0.135 (the weather prior).
    # Why: missing data is not priced as slow, but the blocking chance of unreported roads is still used.
    # By hand: Scenario 3 has 60 directed roads and 14 with reports; 0.135 is the marginal computed in the status test.
    beliefs = model_for(scenario3, "expected_evidence_only")
    unreported = [key for key in beliefs.road_keys() if not beliefs.has_reports(key)]
    assert len(beliefs.road_keys()) == 60 and len(unreported) == 46
    assert all(beliefs.p_blocked(key) == pytest.approx(0.135) for key in unreported)


def test_roads_excluded_at_each_level_in_scenario1(scenario1):
    # What: how many roads are excluded at 0.3, 0.6 and 0.9. A road is allowed only if P(Blocked) is below the level.
    # Why: this is the exclusion rule and the relaxation steps.
    # By hand: Scenario 1 has P(Blocked) 0.527 on N1 to N2 and N2 to N4 (Rain, Blocked/Blocked/Congested),
    #   0.998 on H1 to N3 and N3 to H1 (Storm, three Blocked), about 0.001 on N2 to N1 and N4 to N2 (all Congested),
    #   and 0.135 on the 8 roads without reports. So at 0.3: 4 excluded (the 0.527 and 0.998 roads);
    #   at 0.6: 2 (the 0.998 roads); at 0.9: 2 (0.998 is still at least 0.9).
    beliefs = model_for(scenario1, "expected_evidence_only")
    excluded = {level: sum(1 for key in beliefs.road_keys() if not beliefs.allowed(key, level)) for level in (0.3, 0.6, 0.9)}
    assert excluded == {0.3: 4, 0.6: 2, 0.9: 2}


def test_traffic_multiplier_on_a_road_with_a_sequence(scenario1):
    # What: the traffic belief of S1 road N1 to N2 and the multiplier derived from it.
    # By hand: the belief (0.8715, 0.123, 0.0055) comes from filtering the 10 observations of that road (see the forward
    #   algorithm tests). Multiplier = 0.8715 * 1.0 + 0.123 * 1.1 + 0.0055 * 1.25 = 1.01368. Free flow ignores traffic.
    belief = model_for(scenario1, "expected_evidence_only").belief(("N1", "N2"))
    assert belief.traffic_belief == pytest.approx({"Low": 0.8715, "Medium": 0.123, "High": 0.0055}, abs=1e-3)
    assert belief.traffic_multiplier == pytest.approx(1.01368, abs=1e-4)
    assert model_for(scenario1, "free_flow").belief(("N1", "N2")).traffic_multiplier == 1.0


def test_traffic_multiplier_on_a_road_without_a_sequence(scenario2):
    # What: a road without a sequence: 1.0 in evidence-only and free-flow pricing, the expectation under the initial
    #   distribution in expected_all pricing.
    # By hand: Scenario 2 has initial (0.5, 0.35, 0.15), so the expectation is 0.5*1.0 + 0.35*1.1 + 0.15*1.25 = 1.0725.
    unobserved = next(key for key in scenario2.roads if key not in scenario2.traffic)
    assert model_for(scenario2, "expected_evidence_only").belief(unobserved).traffic_multiplier == 1.0
    assert model_for(scenario2, "free_flow").belief(unobserved).traffic_multiplier == 1.0
    assert model_for(scenario2, "expected_all").belief(unobserved).traffic_multiplier == pytest.approx(1.0725)


def test_all_ones_removes_the_traffic_effect(scenario1):
    # What: with every traffic multiplier 1.0 the cost is the status-only cost. Why: this is how the sensitivity test
    #   switches the traffic effect off. By hand: N1 to N2 is then 51.6667 * 1.48485 = 76.717.
    beliefs = BeliefModel(scenario1, Config(traffic_multipliers=NO_TRAFFIC_EFFECT))
    assert beliefs.edge_time(("N1", "N2")) == pytest.approx(76.717, rel=1e-4)


def test_missing_traffic_multiplier_is_an_error(scenario1):
    # What: a multiplier table that does not cover all traffic states stops the run. Why: it would fail later with a KeyError.
    with pytest.raises(ValueError):
        BeliefModel(scenario1, Config(traffic_multipliers={"Low": 1.0, "Medium": 1.1}))


def test_traffic_flag_follows_the_data(scenario2):
    # What: has_traffic is true exactly for the roads with an observation sequence (3 in Scenario 2).
    # Why: pricing in expected_evidence_only will use this flag in step 8.
    beliefs = model_for(scenario2, "expected_evidence_only")
    assert sum(1 for key in beliefs.road_keys() if beliefs.belief(key).has_traffic) == 3


def test_passable_probability_is_a_product(scenario1):
    # What: probability that no road of a path is blocked, assuming independent roads.
    # Why: part of the risk summary later. Also checks the single-node path and an invalid hop.
    # By hand: path N1, H1, N2 uses N1 to H1 and H1 to N2, both without reports (0.135 each),
    #   so (1 - 0.135) * (1 - 0.135) = 0.865 * 0.865 = 0.748225. A one-node path crosses no road, so 1.0.
    beliefs = model_for(scenario1, "expected_evidence_only")
    assert beliefs.passable_probability(["N1", "H1", "N2"]) == pytest.approx(0.748225, rel=1e-9)
    assert beliefs.passable_probability(["N1"]) == 1.0
    with pytest.raises(KeyError):
        beliefs.passable_probability(["N1", "N3"])   # there is no road N1 to N3


def test_level_comparison_is_strict(tmp_path):
    # What: a road whose P(Blocked) equals the level exactly is NOT allowed ("excluded if at least the level").
    # Why: the decision says "exclude if P(Blocked) is at least 0.3"; the boundary is where off-by-one style bugs hide.
    # By hand: the synthetic tables below put 0.5 / 0.25 / 0.25 on Open / Congested / Blocked for every weather,
    #   so every road has P(Blocked) = 0.25 exactly (these fractions are exact in binary floating point).
    from ers.loading import load_scenario
    from tests.builders import DEFAULT_CPT, write_scenario
    cpt = dict(DEFAULT_CPT)
    cpt["weather_prior"] = {"Clear": 1.0, "Rain": 0.0, "Storm": 0.0}
    cpt["road_status_given_weather"] = {w: {"Open": 0.5, "Congested": 0.25, "Blocked": 0.25} for w in ("Clear", "Rain", "Storm")}
    scenario = load_scenario(write_scenario(tmp_path, [("A", "B", 100, 10), ("B", "A", 100, 10)], cpt=cpt))
    beliefs = BeliefModel(scenario, Config())
    assert beliefs.p_blocked(("A", "B")) == 0.25
    assert not beliefs.allowed(("A", "B"), 0.25)
    assert beliefs.allowed(("A", "B"), 0.2500001)

