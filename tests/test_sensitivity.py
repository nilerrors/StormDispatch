import pytest

from ers.config import config_from_dict
from ers.pipeline import plan_scenario
from evaluation.sensitivity import GROUPS, format_group, sweep


def plan_of(scenario, overrides):
    outcome = plan_scenario(scenario, config_from_dict(overrides))
    started = sorted((a.start, a.responder_id, a.incident_id, a.path) for a in outcome.result.started)
    unhandled = sorted(k for k, r in outcome.result.records.items() if r.unhandled_reason)
    return started, unhandled


@pytest.mark.parametrize("number", [1, 2, 3])
def test_base_threshold_between_the_gaps_changes_nothing(number, scenario1, scenario2, scenario3):
    # What: base thresholds 0.2, 0.3 and 0.5 give identical plans.
    # Why: no road has P(Blocked) between 0.2 and 0.5 in these scenarios, so the same roads are excluded.
    # By hand: reported roads have P(Blocked) below 0.01 or at least 0.527; every road without reports has exactly 0.135
    #   (the weather marginal). So the excluded set is the same for any base between 0.135 and 0.527.
    scenario = {1: scenario1, 2: scenario2, 3: scenario3}[number]
    reference = plan_of(scenario, {"threshold_levels": [0.3, 0.6, 0.9]})
    for base in (0.2, 0.5):
        assert plan_of(scenario, {"threshold_levels": [base, 0.6, 0.9]}) == reference


@pytest.mark.parametrize("number, changes", [(1, True), (2, False), (3, True)])
def test_a_lower_base_than_the_prior_makes_plans_riskier_not_safer(number, changes, scenario1, scenario2, scenario3):
    # What: with base 0.1 the plans of Scenarios 1 and 3 differ from the default, those of Scenario 2 do not (in paths).
    # Why: 0.135 is above 0.1, so every road without reports is excluded at the base level. With relax_on_deadline true,
    #   every incident that has no option at 0.1 relaxes straight to level 0.6, where the roads with P(Blocked) 0.527 are allowed.
    # By hand: Scenario 1 has such roads (N1 to N2, N2 to N4) and Scenario 3 has N5 to N16 and N16 to N5, so plans change.
    #   Scenario 2's only roads above 0.135 have P(Blocked) 0.83, excluded at 0.6 as well, so the paths stay the same.
    scenario = {1: scenario1, 2: scenario2, 3: scenario3}[number]
    default = plan_of(scenario, {})
    lower = plan_of(scenario, {"threshold_levels": [0.1, 0.6, 0.9]})
    assert (lower != default) is changes


def test_sweep_has_every_group_and_default_rows_agree(scenario1):
    # What: the sweep runs all groups; every row that is the default configuration gives the same numbers.
    # Why: it shows the runs are deterministic and that all variations share the same sampled worlds.
    # By hand: Scenario 1 under the default configuration handles 6 incidents (I7 is lost, see the simulation test).
    result = sweep(scenario1, worlds=100, seed=3)
    assert [title for title, _ in result] == [title for title, _ in GROUPS]
    defaults = [row for _, rows in result for row in rows if "default" in row.label]
    assert len(defaults) == len(GROUPS) and all(row == defaults[0].__class__(**{**defaults[0].__dict__, "label": row.label}) for row in defaults)
    assert defaults[0].handled == 6 and defaults[0].unhandled == 1
    assert all(line for _, rows in result for line in format_group("title", rows))

