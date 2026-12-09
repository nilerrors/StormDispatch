"""Train the demand predictor (ers/demand.py, ers/mlp.py) on generated days, and report how good it is.

    python -m experiments.train_demand train Generated --out models/demand_mlp.npz
    python -m experiments.train_demand report models/demand_mlp.npz Evaluation --split evaluation

train   builds samples from the training days, fits the input normalisation on them, trains the MLP and keeps the
        epoch with the lowest loss on the validation days (early stopping). Writes the model (.npz: weights,
        normalisation, settings, historical table) and a .json next to it with the settings, the command, the git
        commit, the training history and the validation errors of the MLP and of the simple predictors.
report  computes the same errors with the frozen model on other days (for example the evaluation days).
"""
from __future__ import annotations

import argparse
import csv
import json
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from ers.demand import (DemandModel, DemandSpec, HistoricalMean, build_samples, mean_squared_error, normalisation,
                        simple_predictions)
from ers.loading import load_scenario
from ers.mlp import MLP, train
from ers.models import Incident, Node
from ers.zones import city_fingerprint, make_zones


def load_days(days_root: Path, split: str) -> tuple[list[list[Incident]], dict[str, Node]]:
    """The incidents of every day of one split (in splits.csv order) and the city nodes."""
    with (days_root / "splits.csv").open(newline="", encoding="utf-8") as stream:
        names = [row["scenario"] for row in csv.DictReader(stream) if row["split"] == split]
    if not names:
        raise ValueError(f"no {split} days in {days_root / 'splits.csv'}")
    days, nodes = [], {}
    for name in names:
        scenario = load_scenario(days_root / name)
        days.append(list(scenario.incidents))
        nodes = scenario.nodes
    return days, nodes


def comparison(model: DemandModel, x_raw: np.ndarray, y: np.ndarray, times: np.ndarray) -> dict[str, dict[str, float]]:
    """Mean squared error of the MLP and of the three simple predictors on the same samples."""
    zones, spec = model.zones, model.spec
    mlp_prediction = np.maximum(model.mlp.predict(model.normalise(x_raw)), 0.0)
    historical = HistoricalMean(spec)
    historical.table = model.historical
    return {"mlp": mean_squared_error(mlp_prediction, y, zones),
            "historical": mean_squared_error(historical.predict(times), y, zones),
            "last_hour": mean_squared_error(simple_predictions(x_raw, zones, spec, "last_hour"), y, zones),
            "today_rate": mean_squared_error(simple_predictions(x_raw, zones, spec, "today_rate"), y, zones)}


def table(errors: dict[str, dict[str, float]]) -> str:
    lines = [f"{'predictor':<12}{'all outputs':>14}{'incidents':>12}{'critical':>12}"]
    for name, e in errors.items():
        lines.append(f"{name:<12}{e['all_outputs']:>14.4f}{e['incidents']:>12.4f}{e['critical']:>12.4f}")
    return "\n".join(lines)


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def command_train(args: argparse.Namespace, argv: Sequence[str]) -> int:
    spec = DemandSpec(grid=args.grid, horizon=args.horizon, day_end=args.day_end)
    train_days, nodes = load_days(Path(args.days_root), "training")
    valid_days, _ = load_days(Path(args.days_root), "validation")
    zones = make_zones(nodes, spec.grid)
    x_train, y_train, t_train = build_samples(train_days, zones, spec, args.sample_step)
    x_valid, y_valid, t_valid = build_samples(valid_days, zones, spec, args.sample_step)
    mean, std = normalisation(x_train)          # fitted on training days only

    mlp = MLP(x_train.shape[1], args.hidden, y_train.shape[1], seed=args.seed)
    best, history = train(mlp, (x_train - mean) / std, y_train, (x_valid - mean) / std, y_valid,
                          learning_rate=args.learning_rate, epochs=args.epochs, batch_size=args.batch_size,
                          seed=args.seed, patience=args.patience)
    model = DemandModel(best, mean, std, spec, zones, HistoricalMean(spec).fit(t_train, y_train).table,
                        city_fingerprint(nodes))
    errors = comparison(model, x_valid, y_valid, t_valid)

    out = Path(args.out)
    model.save(out)
    best_epoch = min(history, key=lambda h: h["valid_loss"])["epoch"]
    meta = {"command": "python -m experiments.train_demand " + " ".join(shlex.quote(a) for a in argv),
            "git_commit": git_commit(), "days_root": args.days_root,
            "training_days": len(train_days), "validation_days": len(valid_days),
            "training_samples": len(x_train), "validation_samples": len(x_valid),
            "spec": {"grid": spec.grid, "horizon": spec.horizon, "day_end": spec.day_end},
            "city_fingerprint": model.city,
            "sample_step": args.sample_step,
            "hyperparameters": {"hidden": args.hidden, "learning_rate": args.learning_rate, "epochs": args.epochs,
                                "batch_size": args.batch_size, "patience": args.patience, "seed": args.seed},
            "best_epoch": best_epoch, "epochs_run": len(history),
            "validation_mse": errors, "history": history}
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"{len(train_days)} training days ({len(x_train)} samples), {len(valid_days)} validation days "
          f"({len(x_valid)} samples), {x_train.shape[1]} inputs, {y_train.shape[1]} outputs")
    print(f"best epoch {best_epoch} of {len(history)}; validation mean squared error:")
    print(table(errors))
    print(f"Wrote {out} and {out.with_suffix('.json')}")
    return 0


def command_report(args: argparse.Namespace) -> int:
    days, nodes = load_days(Path(args.days_root), args.split)
    model = DemandModel.load(Path(args.model), nodes)
    x, y, t = build_samples(days, model.zones, model.spec, args.sample_step)
    print(f"{len(days)} {args.split} days ({len(x)} samples); mean squared error:")
    print(table(comparison(model, x, y, t)))
    zones = model.zones.count
    # If a count is Poisson given its (unknown) rate, no predictor has a lower mean squared error than the mean count.
    print(f"mean target per zone output (error floor for Poisson counts): incidents {y[:, :zones].mean():.4f}, "
          f"critical {y[:, zones:].mean():.4f}")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description="Train and check the demand predictor")
    commands = parser.add_subparsers(dest="command", required=True)
    t = commands.add_parser("train", help="train on the training days, select on the validation days")
    t.add_argument("days_root", help="incident_generator.py batch output with training and validation days")
    t.add_argument("--out", default="models/demand_mlp.npz")
    t.add_argument("--grid", type=int, default=4, help="zones: grid x grid")
    t.add_argument("--horizon", type=float, default=3600.0, help="seconds ahead to predict")
    t.add_argument("--day-end", type=float, default=43200.0)
    t.add_argument("--sample-step", type=float, default=600.0, help="seconds between training samples in a day")
    t.add_argument("--hidden", type=int, default=32)
    t.add_argument("--learning-rate", type=float, default=0.03)
    t.add_argument("--epochs", type=int, default=1500)
    t.add_argument("--batch-size", type=int, default=64)
    t.add_argument("--patience", type=int, default=30, help="stop after this many epochs without improvement")
    t.add_argument("--seed", type=int, default=0)
    r = commands.add_parser("report", help="errors of a frozen model on other days")
    r.add_argument("model")
    r.add_argument("days_root")
    r.add_argument("--split", default="evaluation", choices=("training", "validation", "evaluation"))
    r.add_argument("--sample-step", type=float, default=600.0)
    args = parser.parse_args(argv)
    try:
        return command_train(args, argv) if args.command == "train" else command_report(args)
    except (ValueError, FileNotFoundError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
