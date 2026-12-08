"""All tunable parameters in one place.

Every number or switch that the system could reasonably be asked to vary lives here.
No other module contains a hard-coded parameter value.
Some parameters are only used by later steps (allocation, validation, tests);
they are defined now so that the configuration is complete and documented in one file.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, fields
from typing import Any, Optional, Sequence

DEADLINE_MODES = ("hard", "soft")
PRICING_MODES = ("expected_evidence_only", "expected_all", "free_flow")
ALLOCATION_MODES = ("auto", "exact_only", "staged_only")
OBJECTIVE_ORDERS = ("metric_major", "priority_major")
UNREPORTED_WEATHER_MODES = ("prior",)  # "empirical_mix" is reserved for a later step


def default_status_multipliers() -> dict[str, float]:
    return {"Open": 1.0, "Congested": 1.5}


def default_traffic_multipliers() -> dict[str, float]:
    return {"Low": 1.0, "Medium": 1.1, "High": 1.25}


@dataclass(frozen=True)
class Config:
    # Deadlines
    deadline_mode: str = "hard"                 # "hard" or "soft"
    deadline_tolerance: float = 1e-9            # seconds
    # Road exclusion: a road is excluded at a level if P(Blocked) >= level
    threshold_levels: tuple[float, ...] = (0.3, 0.6, 0.9)
    relax_on_deadline: bool = True
    # Road pricing
    pricing_mode: str = "expected_evidence_only"
    status_multipliers: dict[str, float] = field(default_factory=default_status_multipliers)
    traffic_multipliers: dict[str, float] = field(default_factory=default_traffic_multipliers)
    unreported_weather_mode: str = "prior"
    # Allocation (used from step 7)
    enumeration_cap: int = 1_000_000
    allocation_mode: str = "auto"
    objective_order: str = "metric_major"       # or "priority_major" (see ers/allocation.py)
    wait_tiebreak_latest_deadline: bool = True
    compare_decimals: int = 9
    # Teams (Assignment 2): an incident may need several skills; a team of responders can cover them together
    allow_teams: bool = True                    # false: only a responder with every required skill is eligible
    max_team_options: int = 5                   # multi-member teams kept per incident (single responders are always kept)
    # Incident releases (Assignment 2): the simulator asks for new incidents every release_step seconds
    release_step: float = 60.0                  # seconds between release checks; an incident is seen at most this late
    day_end: float = 43200.0                    # last release check (a generated day lasts 12 hours)
    # Repositioning (Assignment 2 learning component): idle responders move towards predicted demand
    reposition: str = "mlp"                     # mlp (the trained predictor) | historical (lookup table) | off
    demand_model: str = "models/demand_mlp.npz" # file written by experiments/train_demand.py
    critical_weight: float = 10.0               # zone pressure = incidents + critical_weight * Critical incidents
                                                # (chosen on validation days: README, "Choosing critical_weight")
    min_move_gain: float = 2.0                  # least gain in predicted incidents per responder to move
    max_move_time: float = 600.0                # seconds: longest trip a move may take
    # Output and validation (used from step 4 and 5)
    risk_flag_threshold: float = 0.2
    validate_after_run: bool = True
    output_dir: str = "."


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def is_integer(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def check_choice(name: str, value: Any, allowed: Sequence[str]) -> None:
    require(value in allowed, f"{name} must be one of {list(allowed)}, got {value!r}")


def check_positive_map(name: str, values: Any, required_keys: Sequence[str]) -> None:
    require(isinstance(values, dict), f"{name} must be a mapping")
    for key in required_keys:
        require(key in values, f"{name} must contain the key {key!r}")
    for key, value in values.items():
        require(is_number(value) and value > 0, f"{name}[{key!r}] must be a positive number")


def check_thresholds(levels: Any) -> None:
    require(isinstance(levels, tuple) and len(levels) > 0, "threshold_levels must be a non-empty list")
    for level in levels:
        require(is_number(level) and 0 < level <= 1, "every threshold level must be in (0, 1]")
    for lower, higher in zip(levels, levels[1:]):
        require(lower < higher, "threshold_levels must be strictly increasing")


def validate_config(config: Config) -> None:
    check_choice("deadline_mode", config.deadline_mode, DEADLINE_MODES)
    check_choice("pricing_mode", config.pricing_mode, PRICING_MODES)
    check_choice("allocation_mode", config.allocation_mode, ALLOCATION_MODES)
    check_choice("objective_order", config.objective_order, OBJECTIVE_ORDERS)
    check_choice("unreported_weather_mode", config.unreported_weather_mode, UNREPORTED_WEATHER_MODES)
    require(is_number(config.deadline_tolerance) and config.deadline_tolerance >= 0, "deadline_tolerance must be >= 0")
    check_thresholds(config.threshold_levels)
    check_positive_map("status_multipliers", config.status_multipliers, ("Open", "Congested"))
    check_positive_map("traffic_multipliers", config.traffic_multipliers, ())
    require(is_integer(config.enumeration_cap) and config.enumeration_cap >= 1, "enumeration_cap must be an integer >= 1")
    require(is_integer(config.compare_decimals) and config.compare_decimals >= 0, "compare_decimals must be an integer >= 0")
    require(is_integer(config.max_team_options) and config.max_team_options >= 0, "max_team_options must be an integer >= 0")
    require(is_number(config.release_step) and config.release_step > 0, "release_step must be a number > 0")
    require(is_number(config.day_end) and config.day_end >= 0, "day_end must be a number >= 0")
    require(config.reposition in ("off", "mlp", "historical"), "reposition must be off, mlp or historical")
    require(isinstance(config.demand_model, str) and config.demand_model != "", "demand_model must be a file name")
    require(is_number(config.critical_weight) and config.critical_weight >= 0, "critical_weight must be a number >= 0")
    require(is_number(config.min_move_gain) and config.min_move_gain >= 0, "min_move_gain must be a number >= 0")
    require(is_number(config.max_move_time) and config.max_move_time >= 0, "max_move_time must be a number >= 0")
    require(is_number(config.risk_flag_threshold) and 0 <= config.risk_flag_threshold <= 1, "risk_flag_threshold must be in [0, 1]")
    require(isinstance(config.output_dir, str), "output_dir must be text")
    for name in ("relax_on_deadline", "wait_tiebreak_latest_deadline", "validate_after_run", "allow_teams"):
        require(isinstance(getattr(config, name), bool), f"{name} must be true or false")


def config_from_dict(values: dict[str, Any]) -> Config:
    """Build a validated Config from defaults plus the given values."""
    known = {item.name for item in fields(Config)}
    unknown = sorted(set(values) - known)
    require(not unknown, f"unknown config keys: {unknown}")
    prepared = dict(values)
    if "threshold_levels" in prepared:
        require(isinstance(prepared["threshold_levels"], (list, tuple)), "threshold_levels must be a list")
        prepared["threshold_levels"] = tuple(prepared["threshold_levels"])
    config = Config(**prepared)
    validate_config(config)
    return config


def parse_override(text: str) -> tuple[str, Any]:
    """Turn 'key=value' into (key, value). The value is read as JSON, or kept as text if it is not JSON."""
    require("=" in text, f"override must look like key=value, got {text!r}")
    key, raw = text.split("=", 1)
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        value = raw
    return key.strip(), value


def load_config(path: Optional[str], overrides: Sequence[str]) -> Config:
    """Defaults, then an optional JSON file, then key=value overrides (later wins)."""
    values: dict[str, Any] = {}
    if path is not None:
        with open(path, encoding="utf-8") as handle:
            values.update(json.load(handle))
    for text in overrides:
        key, value = parse_override(text)
        values[key] = value
    return config_from_dict(values)

