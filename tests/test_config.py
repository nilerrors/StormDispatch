import json

import pytest

from ers.config import Config, config_from_dict, load_config, parse_override


def test_defaults_follow_the_decisions():
    # What: the default values equal the decisions taken so far.
    # Why: every expected value in the other tests assumes these defaults.
    # By hand: compare with the decision list: hard deadlines, tolerance 1e-9, levels 0.3 / 0.6 / 0.9,
    # relaxation on, pricing from evidence only, risk threshold 0.2, cap one million.
    config = Config()
    assert config.deadline_mode == "hard"
    assert config.deadline_tolerance == 1e-9
    assert config.threshold_levels == (0.3, 0.6, 0.9)
    assert config.relax_on_deadline is True
    assert config.pricing_mode == "expected_evidence_only"
    assert config.status_multipliers == {"Open": 1.0, "Congested": 1.5}
    assert config.traffic_multipliers == {"Low": 1.0, "Medium": 1.1, "High": 1.25}
    assert config.enumeration_cap == 1_000_000
    assert config.wait_tiebreak_latest_deadline is True
    assert config.risk_flag_threshold == 0.2
    assert config.objective_order == "metric_major"


def test_default_dictionaries_are_not_shared():
    # What: two Config objects do not share their multiplier dictionaries.
    # Why: a shared mutable default would let one change leak into every other Config.
    # By hand: this is exactly what default_factory is for; "is not" compares object identity.
    assert Config().status_multipliers is not Config().status_multipliers


def test_overrides_are_read_as_json_or_text():
    # What: key=value overrides are parsed. The value is JSON when possible, else plain text.
    # Why: lets you write --set relax_on_deadline=false or --set threshold_levels=[0.2,0.5] on the command line.
    # By hand: 'false' is JSON for False, '[0.2, 0.5]' is a list (stored as a tuple), '1e-6' is a float,
    # 'free_flow' is not JSON so it stays text.
    config = load_config(None, ["pricing_mode=free_flow", "threshold_levels=[0.2, 0.5]",
                                "deadline_tolerance=1e-6", "relax_on_deadline=false"])
    assert config.pricing_mode == "free_flow"
    assert config.threshold_levels == (0.2, 0.5)
    assert config.deadline_tolerance == 1e-6
    assert config.relax_on_deadline is False


def test_file_values_are_overridden_by_command_line(tmp_path):
    # What: order of precedence is defaults, then the JSON file, then the overrides.
    # Why: you can keep a base file and still vary one value per run.
    # By hand: the file says cap 500 and expected_all, the override says cap 100.
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"pricing_mode": "expected_all", "enumeration_cap": 500}), encoding="utf-8")
    config = load_config(str(path), ["enumeration_cap=100"])
    assert config.pricing_mode == "expected_all"
    assert config.enumeration_cap == 100


@pytest.mark.parametrize("bad", [
    {"pricing_mode": "cheap"},
    {"objective_order": "alphabetical"},
    {"deadline_mode": "medium"},
    {"threshold_levels": [0.6, 0.3]},          # not increasing
    {"threshold_levels": []},                  # empty
    {"threshold_levels": [0.3, 1.5]},          # above 1
    {"deadline_tolerance": -1},
    {"status_multipliers": {"Open": 1.0}},     # Congested missing
    {"traffic_multipliers": {"Low": 0}},       # not positive
    {"enumeration_cap": 0},
    {"relax_on_deadline": "yes"},              # must be a real boolean
    {"risk_flag_threshold": 2},
    {"no_such_key": 1},
])
def test_invalid_values_are_rejected(bad):
    # What: impossible configurations stop the run with a ValueError.
    # Why: a silently accepted typo would change results without anyone noticing.
    # By hand: each case breaks one rule written in validate_config.
    with pytest.raises(ValueError):
        config_from_dict(bad)


def test_override_without_equals_sign_is_rejected():
    # What: 'pricing_mode' alone is not a valid override.
    # Why: catches a forgotten value on the command line.
    with pytest.raises(ValueError):
        parse_override("pricing_mode")

