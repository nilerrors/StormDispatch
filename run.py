"""Entry point: load a scenario, run the planner, write plan.json and statistics.txt, validate.

    python run.py Scenarios/Scenario1                       a scenario folder; incidents.csv is replayed
    python run.py generator/city --day 0 --split training   a generated day; incidents come from IncidentGenerator
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Optional, Sequence

from ers.config import load_config
from ers.loading import load_scenario
from ers.models import Scenario
from ers.pipeline import plan_generated_day, plan_scenario
from ers.plan_io import load_plan_json, write_moves, write_plan
from ers.stats import compute_statistics, format_statistics, write_statistics
from ers.validator import validate


def describe(scenario: Scenario) -> list[str]:
    busy = sum(1 for responder in scenario.responders if responder.availability == "Busy")
    priorities = Counter(incident.priority for incident in scenario.incidents)
    priority_text = ", ".join(f"{name}: {count}" for name, count in sorted(priorities.items()))
    lines = [
        f"Scenario: {scenario.name}",
        f"Nodes: {len(scenario.nodes)}",
        f"Directed roads: {len(scenario.roads)}",
        f"Responders: {len(scenario.responders)} (busy: {busy})",
        f"Incidents: {len(scenario.incidents)} ({priority_text})",
        f"Directed roads with reports: {len(scenario.reports)}",
        f"Directed roads with traffic sequences: {len(scenario.traffic)}",
        f"Warnings: {len(scenario.warnings)}",
    ]
    lines += [f"  warning: {text}" for text in scenario.warnings]
    return lines


def make_generator(args: argparse.Namespace):
    """An IncidentGenerator for one day, imported from the supplied generator folder.

    The generator imports demand_process as a top-level module, so its folder goes on the import path.
    """
    folder = Path(args.generator_dir) if args.generator_dir else Path(args.scenario_dir).resolve().parent
    if not (folder / "incident_generator.py").is_file():
        raise FileNotFoundError(f"no incident_generator.py in {folder}; pass --generator-dir")
    sys.path.insert(0, str(folder.resolve()))
    module = importlib.import_module("incident_generator")
    return module.IncidentGenerator(seed=args.seed, day=args.day, split=args.split,
                                    demand_scale=args.demand_scale, city=Path(args.scenario_dir))


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Emergency response planner")
    parser.add_argument("scenario_dir", help="folder with the seven scenario files")
    parser.add_argument("--config", default=None, help="optional JSON file with parameter values")
    parser.add_argument("--output-dir", default=None, help="where plan.json and statistics.txt are written")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                        help="override one parameter, for example --set pricing_mode=free_flow")
    generated = parser.add_argument_group("generated day (scenario_dir is then the city folder, without incidents.csv)")
    generated.add_argument("--day", type=int, default=None, help="zero-based day index: release incidents from the generator")
    generated.add_argument("--split", default="training", choices=("training", "validation", "evaluation"))
    generated.add_argument("--seed", type=int, default=42, help="generator master seed")
    generated.add_argument("--demand-scale", type=float, default=1.0)
    generated.add_argument("--generator-dir", default=None,
                           help="folder with incident_generator.py (default: the parent of scenario_dir)")
    args = parser.parse_args(argv)
    overrides = list(args.overrides)
    if args.output_dir is not None:
        overrides.append(f"output_dir={json.dumps(args.output_dir)}")
    try:
        config = load_config(args.config, overrides)
        if args.day is None:
            scenario = load_scenario(args.scenario_dir)
            print("\n".join(describe(scenario)))
            outcome = plan_scenario(scenario, config)
        else:
            city = load_scenario(args.scenario_dir, with_incidents=False)
            generator = make_generator(args)
            outcome, scenario = plan_generated_day(city, generator, config)
            print("\n".join(describe(scenario)))
    except (ValueError, FileNotFoundError, ImportError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    beliefs, result = outcome.beliefs, outcome.result

    output = Path(config.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    plan_path, statistics_path = output / "plan.json", output / "statistics.txt"
    moves_path = output / "repositions.json"
    write_plan(plan_path, result.started)
    statistics_text = format_statistics(
        compute_statistics(result.started, result.records, beliefs, config, result.moves), config)
    write_statistics(statistics_path, statistics_text)
    written = [plan_path, statistics_path]
    if config.reposition != "off":
        write_moves(moves_path, result.moves)
        written.append(moves_path)
    print(f"Wrote {', '.join(str(p) for p in written)}")
    print(statistics_text, end="")

    if config.validate_after_run:
        moves_json = load_plan_json(moves_path) if config.reposition != "off" else None
        report = validate(scenario, beliefs, load_plan_json(plan_path), statistics_path.read_text(encoding="utf-8"),
                          config, moves_json)
        print("\n".join(report.format_lines()))
        if not report.ok:
            return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())

