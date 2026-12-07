import dataclasses
import json
from pathlib import Path

import pytest

import run
from ers.config import Config, config_from_dict, load_config

ROOT = Path(__file__).resolve().parent.parent
README = (ROOT / "README.md").read_text(encoding="utf-8")


def as_plain(config):
    values = dataclasses.asdict(config)
    values["threshold_levels"] = list(values["threshold_levels"])
    return values


def test_readme_documents_every_parameter():
    # What: every field of Config appears in the README. Why: a parameter added later must not be left undocumented.
    missing = [field.name for field in dataclasses.fields(Config) if f"`{field.name}`" not in README]
    assert missing == []


def test_default_config_file_equals_the_defaults():
    # What: configs/default.json holds exactly the default values. Why: it is documentation by example and must not drift.
    assert load_config(str(ROOT / "configs" / "default.json"), []) == Config()


@pytest.mark.parametrize("path", sorted((ROOT / "configs").glob("*.json")), ids=lambda p: p.name)
def test_example_configs_differ_from_the_defaults_only_in_their_keys(path):
    # What: each example is valid, and differs from the defaults exactly in the keys it lists.
    # By hand: open the file; it lists one or two parameters.
    listed = json.loads(path.read_text(encoding="utf-8"))
    config = load_config(str(path), [])
    defaults = as_plain(Config())
    differing = {key for key, value in as_plain(config).items() if value != defaults[key]}
    assert differing <= set(listed)
    assert all(as_plain(config)[key] == (list(value) if isinstance(value, tuple) else value) for key, value in listed.items())


def test_every_config_file_is_mentioned_in_the_readme():
    # What: each file in configs/ is named in the README. Why: examples nobody can find are useless.
    for path in (ROOT / "configs").glob("*.json"):
        assert path.name in README


def test_readme_commands_point_to_existing_modules():
    # What: every command of the README refers to a file that exists, and the requirements name pytest.
    for command in ("run.py", "ers/validator.py", "evaluation/sampled_truth.py", "evaluation/sensitivity.py", "evaluation/report_numbers.py"):
        assert (ROOT / command).is_file()
    for text in ("python run.py", "python -m ers.validator", "python -m evaluation.sampled_truth",
                 "python -m evaluation.sensitivity", "python -m evaluation.report_numbers"):
        assert text in README
    assert "pytest" in (ROOT / "requirements.txt").read_text(encoding="utf-8")


def test_run_with_an_example_config(scenario1_path, tmp_path, capsys):
    # What: run.py accepts an example config file; the parameters line of statistics.txt shows its effect.
    assert run.main([str(scenario1_path), "--config", str(ROOT / "configs" / "soft_deadlines.json"), "--output-dir", str(tmp_path)]) == 0
    capsys.readouterr()
    assert "deadline_mode=soft" in (tmp_path / "statistics.txt").read_text()

