"""Shared fixtures. The three given scenarios are looked up in ./Scenarios or in $ERS_SCENARIOS_DIR."""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from ers.loading import load_scenario
from ers.models import RoadCPT, Scenario

REPO_ROOT = Path(__file__).resolve().parent.parent
SCENARIOS_ROOT = Path(os.environ.get("ERS_SCENARIOS_DIR", REPO_ROOT / "tests/data")).resolve()   # fixed before any test changes directory


@pytest.fixture(autouse=True)
def run_in_a_temporary_directory(tmp_path, monkeypatch):
    """Every test runs in its own temporary folder, so no test can leave files (plan.json, ...) in the repository."""
    monkeypatch.chdir(tmp_path)


def scenario_folder(number: int) -> Path:
    folder = SCENARIOS_ROOT / f"Scenario{number}"
    if not folder.is_dir():
        pytest.skip(f"{folder} not found; put the Scenarios folder in the repository or set ERS_SCENARIOS_DIR")
    return folder


def load_real(number: int) -> Scenario:
    return load_scenario(scenario_folder(number))


@pytest.fixture(scope="session")
def scenario1() -> Scenario:
    return load_real(1)


@pytest.fixture(scope="session")
def scenario2() -> Scenario:
    return load_real(2)


@pytest.fixture(scope="session")
def scenario3() -> Scenario:
    return load_real(3)


@pytest.fixture(scope="session")
def scenario1_path() -> Path:
    return scenario_folder(1)


@pytest.fixture(scope="session")
def cpt(scenario1: Scenario) -> RoadCPT:
    return scenario1.road_cpt

