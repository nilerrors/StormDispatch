"""Demand prediction: how many incidents each zone will get in the next hour.

The learning problem (supervised regression)
    At a moment t, predict for every zone z the number of incidents with a timestamp in (t, t + horizon]:
    all incidents, and Critical incidents. With G x G zones that is 2 * G * G outputs.
    Inputs use ONLY incidents released up to t (timestamp <= t, the release rule) and the clock, never later rows:
        hour of the day (one-hot)
        per zone: incidents in the last 30 min, in the last 60 min, and today's rate so far (per hour)
        per zone: Critical incidents in the last 60 min, and today's Critical rate so far (per hour)
        all zones together: incidents per priority in the last 60 min
    Training samples come from historical (training) days: at t = 0, step, 2 step, ... the inputs are computed
    from the incidents up to t, the targets from the incidents after t. Future rows are only ever targets.

Simple predictors, to judge whether the network learns anything (same outputs):
    last_hour     the zone's count in the last 60 min
    today_rate    the zone's rate so far today (per hour) times the horizon (Critical: today's Critical rate)
    historical    the mean target of the zone at that hour of day over the training days (a lookup table)

DemandModel wraps a trained MLP (ers/mlp.py) with its input normalisation; the simulator asks it for predictions.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from ers.mlp import MLP, load_npz, save_npz
from ers.models import Incident, Node
from ers.zones import Zones, city_fingerprint, make_zones

PRIORITIES = ("Critical", "High", "Medium", "Low")
HOUR = 3600.0


@dataclass(frozen=True)
class DemandSpec:
    grid: int = 4                   # zones: grid x grid
    horizon: float = 3600.0         # seconds ahead that are predicted
    day_end: float = 43200.0        # length of a day (the generator makes 12-hour days)

    @property
    def hours(self) -> int:
        return math.ceil(self.day_end / HOUR)

    def as_array(self) -> np.ndarray:
        return np.array([self.grid, self.horizon, self.day_end], dtype=float)

    @classmethod
    def from_array(cls, values: np.ndarray) -> "DemandSpec":
        return cls(int(values[0]), float(values[1]), float(values[2]))


# ---------------------------------------------------------------- counting
def zone_counts(incidents: Sequence[Incident], zones: Zones, low: float, high: float,
                critical_only: bool = False) -> np.ndarray:
    """Per zone: incidents with low < timestamp <= high."""
    counts = np.zeros(zones.count)
    for incident in incidents:
        if low < incident.timestamp <= high and (not critical_only or incident.priority == "Critical"):
            counts[zones.zone_of(incident.location)] += 1
    return counts


def released_until(incidents: Sequence[Incident], t: float) -> list[Incident]:
    """The release rule: what the planner may know at time t."""
    return [incident for incident in incidents if incident.timestamp <= t]


# ---------------------------------------------------------------- inputs and targets
def feature_names(zones: Zones, spec: DemandSpec) -> list[str]:
    names = [f"hour_{h}" for h in range(spec.hours)]
    for kind in ("last30", "last60", "rate_today", "critical_last60", "critical_rate_today"):
        names += [f"{kind}_zone{z}" for z in range(zones.count)]
    return names + [f"{p.lower()}_last60_all" for p in PRIORITIES]


def features(t: float, released: Sequence[Incident], zones: Zones, spec: DemandSpec) -> np.ndarray:
    """The input vector at time t. `released` must only hold incidents with timestamp <= t."""
    hour = np.zeros(spec.hours)
    hour[min(spec.hours - 1, int(t // HOUR))] = 1.0
    elapsed_hours = max(t, HOUR) / HOUR
    # One pass over the released incidents gives the same counts as zone_counts for each window.
    last30, last60, today = np.zeros(zones.count), np.zeros(zones.count), np.zeros(zones.count)
    critical60, critical_today = np.zeros(zones.count), np.zeros(zones.count)
    per_priority = dict.fromkeys(PRIORITIES, 0)
    for incident in released:
        timestamp = incident.timestamp
        if timestamp > t:
            continue
        zone = zones.zone_of(incident.location)
        critical = incident.priority == "Critical"
        today[zone] += 1
        if critical:
            critical_today[zone] += 1
        if t - HOUR < timestamp:
            last60[zone] += 1
            if critical:
                critical60[zone] += 1
            if incident.priority in per_priority:
                per_priority[incident.priority] += 1
            if t - HOUR / 2 < timestamp:
                last30[zone] += 1
    return np.concatenate([
        hour,
        last30,
        last60,
        today / elapsed_hours,
        critical60,
        critical_today / elapsed_hours,
        np.array([per_priority[p] for p in PRIORITIES], dtype=float),
    ])


def targets(t: float, day: Sequence[Incident], zones: Zones, spec: DemandSpec) -> np.ndarray:
    """Per zone, incidents in (t, t + horizon]: all incidents, then Critical incidents."""
    return np.concatenate([zone_counts(day, zones, t, t + spec.horizon),
                           zone_counts(day, zones, t, t + spec.horizon, critical_only=True)])


def sample_times(spec: DemandSpec, step: float) -> list[float]:
    """Moments at which samples are taken: 0, step, ... while a full horizon still fits in the day."""
    count = int((spec.day_end - spec.horizon) // step) + 1
    return [k * step for k in range(count)]


def build_samples(days: Sequence[Sequence[Incident]], zones: Zones, spec: DemandSpec,
                  step: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Inputs X, targets Y and sample times T for all days. Inputs only see incidents released up to t."""
    rows_x, rows_y, times = [], [], []
    for day in days:
        ordered = sorted(day, key=lambda i: i.timestamp)
        for t in sample_times(spec, step):
            rows_x.append(features(t, released_until(ordered, t), zones, spec))
            rows_y.append(targets(t, ordered, zones, spec))
            times.append(t)
    return np.array(rows_x), np.array(rows_y), np.array(times)


# ---------------------------------------------------------------- simple predictors
class HistoricalMean:
    """Mean target per hour of day over the training samples: the zone's usual demand at that hour."""

    def __init__(self, spec: DemandSpec) -> None:
        self.spec = spec
        self.table: np.ndarray = np.zeros(0)

    def fit(self, times: np.ndarray, y: np.ndarray) -> "HistoricalMean":
        hours = np.minimum(self.spec.hours - 1, (times // HOUR).astype(int))
        self.table = np.array([y[hours == h].mean(axis=0) if np.any(hours == h) else y.mean(axis=0)
                               for h in range(self.spec.hours)])
        return self

    def predict(self, times: np.ndarray) -> np.ndarray:
        return self.table[np.minimum(self.spec.hours - 1, (times // HOUR).astype(int))]


def simple_predictions(x: np.ndarray, zones: Zones, spec: DemandSpec, kind: str) -> np.ndarray:
    """last_hour or today_rate, read from the raw (unnormalised) input vectors."""
    z, start = zones.count, spec.hours

    def block(index: int) -> np.ndarray:        # the index-th per-zone block of feature_names
        return x[:, start + index * z:start + (index + 1) * z]

    if kind == "last_hour":
        return np.concatenate([block(1), block(3)], axis=1)
    if kind == "today_rate":
        return np.concatenate([block(2), block(4)], axis=1) * (spec.horizon / HOUR)
    raise ValueError(f"unknown simple predictor {kind!r}")


def mean_squared_error(prediction: np.ndarray, y: np.ndarray, zones: Zones) -> dict[str, float]:
    """MSE over all outputs, and separately over the all-incident and the Critical outputs."""
    z = zones.count
    return {"all_outputs": float(np.mean((prediction - y) ** 2)),
            "incidents": float(np.mean((prediction[:, :z] - y[:, :z]) ** 2)),
            "critical": float(np.mean((prediction[:, z:] - y[:, z:]) ** 2))}


# ---------------------------------------------------------------- the trained model at run time
@dataclass
class DemandModel:
    """A trained MLP with its input normalisation, plus the historical lookup table from the same training days
    (for the ablation that repositions with the simple predictor). Predictions are clipped at zero (counts)."""
    mlp: MLP
    mean: np.ndarray
    std: np.ndarray
    spec: DemandSpec
    zones: Zones
    historical: np.ndarray          # hours x outputs: HistoricalMean.table
    city: str                       # city_fingerprint of the nodes it was trained on

    def normalise(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean) / self.std

    def predict(self, t: float, released: Sequence[Incident]) -> tuple[np.ndarray, np.ndarray]:
        """(all incidents per zone, Critical incidents per zone) expected in (t, t + horizon]."""
        x = features(t, released, self.zones, self.spec)[None, :]
        y = np.maximum(self.mlp.predict(self.normalise(x))[0], 0.0)
        return y[:self.zones.count], y[self.zones.count:]

    def predict_historical(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        """The simple predictor: the zone's usual demand at this hour (needs no released incidents)."""
        y = self.historical[min(self.spec.hours - 1, int(t // HOUR))]
        return y[:self.zones.count], y[self.zones.count:]

    def save(self, path: Path) -> None:
        save_npz(path, self.mlp, mean=self.mean, std=self.std, spec=self.spec.as_array(), historical=self.historical,
                 city=np.array(self.city))

    @classmethod
    def load(cls, path: Path, nodes: dict[str, Node]) -> "DemandModel":
        """Load a trained model for this city. Refuses a model trained on another city (other nodes or coordinates)."""
        mlp, arrays = load_npz(path)
        if "city" not in arrays:
            raise ValueError(f"{path} has no city fingerprint; train it again with experiments/train_demand.py")
        city = str(arrays["city"])
        if city != city_fingerprint(nodes):
            raise ValueError(f"{path} was trained on another city than this scenario; run without repositioning "
                             f"(--config configs/no_reposition.json) or train a model for this city")
        spec = DemandSpec.from_array(arrays["spec"])
        return cls(mlp, arrays["mean"], arrays["std"], spec, make_zones(nodes, spec.grid), arrays["historical"], city)


def normalisation(x_train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean and standard deviation of the training inputs (a constant input gets std 1, so it stays 0)."""
    std = x_train.std(axis=0)
    return x_train.mean(axis=0), np.where(std > 0, std, 1.0)
