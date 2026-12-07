"""Entry point: load a scenario, run the planner, write plan.json and statistics.txt, validate."""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Optional, Sequence

from ers.config import load_config
from ers.loading import load_scenario
from ers.models import Scenario
from ers.pipeline import plan_scenario
from ers.plan_io import load_plan_json, write_plan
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


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Emergency response planner")
    parser.add_argument("scenario_dir", help="folder with the seven scenario files")
    parser.add_argument("--config", default=None, help="optional JSON file with parameter values")
    parser.add_argument("--output-dir", default=None, help="where plan.json and statistics.txt are written")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                        help="override one parameter, for example --set pricing_mode=free_flow")
    args = parser.parse_args(argv)
    overrides = list(args.overrides)
    if args.output_dir is not None:
        overrides.append(f"output_dir={json.dumps(args.output_dir)}")
    try:
        config = load_config(args.config, overrides)
        scenario = load_scenario(args.scenario_dir)
    except (ValueError, FileNotFoundError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    print("\n".join(describe(scenario)))

    outcome = plan_scenario(scenario, config)
    beliefs, result = outcome.beliefs, outcome.result

    output = Path(config.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    plan_path, statistics_path = output / "plan.json", output / "statistics.txt"
    write_plan(plan_path, result.started)
    statistics_text = format_statistics(compute_statistics(result.started, result.records, beliefs, config), config)
    write_statistics(statistics_path, statistics_text)
    print(f"Wrote {plan_path} and {statistics_path}")
    print(statistics_text, end="")

    if config.validate_after_run:
        report = validate(scenario, beliefs, load_plan_json(plan_path), statistics_path.read_text(encoding="utf-8"), config)
        print("\n".join(report.format_lines()))
        if not report.ok:
            return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())

