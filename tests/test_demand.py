"""Demand prediction: zones, inputs and targets, the numpy MLP, the simple predictors, saving and the training script.

The checks that matter most for the learning component:
  - inputs at time t never depend on incidents after t (the release rule); targets are exactly the later incidents;
  - the backpropagation gradients equal numerical gradients (finite differences);
  - training lowers the loss, and early stopping keeps the epoch with the best validation loss.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from ers.demand import (DemandModel, DemandSpec, HistoricalMean, build_samples, feature_names, features,
                        normalisation, simple_predictions, targets)
from ers.mlp import MLP, train
from ers.models import Incident, Node
from ers.zones import city_fingerprint, make_zones

ROOT = Path(__file__).resolve().parent.parent

# A 2 x 2 grid over four corner nodes: x 0..100, y 0..100. Zone = column * 2 + row.
NODES = {"SW": Node("SW", "SW", 0, 0, "normal"), "NW": Node("NW", "NW", 0, 100, "normal"),
         "SE": Node("SE", "SE", 100, 0, "normal"), "NE": Node("NE", "NE", 100, 100, "normal"),
         "C": Node("C", "C", 40, 40, "normal")}
SPEC = DemandSpec(grid=2, horizon=3600.0, day_end=4 * 3600.0)


def incident(incident_id, location, timestamp, priority="High"):
    return Incident(incident_id, location, priority, 0, frozenset({"X"}), timestamp, 60.0, timestamp + 600)


# ---------------------------------------------------------------- zones
def test_zones_follow_the_coordinate_grid():
    zones = make_zones(NODES, 2)
    # By hand: SW and C (40, 40) are in column 0, row 0 = zone 0; NW column 0 row 1 = 1; SE = 2; NE = 3.
    assert {n: zones.zone_of(n) for n in NODES} == {"SW": 0, "C": 0, "NW": 1, "SE": 2, "NE": 3}
    # Zone 0's centre is (25, 25): C (distance 21.2) is closer than SW (35.4), so C is the anchor.
    assert zones.anchors == ("C", "NW", "SE", "NE")


# ---------------------------------------------------------------- inputs and targets
def test_inputs_never_see_later_incidents_but_targets_do():
    zones = make_zones(NODES, 2)
    day = [incident("I1", "SW", 100.0), incident("I2", "NE", 1000.0)]
    later = day + [incident("I3", "SW", 4000.0)]
    x1, y1, t1 = build_samples([day], zones, SPEC, step=1800.0)
    x2, y2, _ = build_samples([later], zones, SPEC, step=1800.0)
    assert list(t1) == [0.0, 1800.0, 3600.0, 5400.0, 7200.0, 9000.0, 10800.0]
    before = t1 < 4000.0
    np.testing.assert_array_equal(x1[before], x2[before])   # the extra incident at 4000 changes no input before 4000
    assert not np.array_equal(x1[~before], x2[~before])     # from t = 5400 on it has been released and is an input
    assert (y2[1, 0], y2[2, 0], y2[3, 0]) == (1, 1, 0)       # target of t = 1800 and 3600 (within the next hour)


def test_feature_values_by_hand():
    zones = make_zones(NODES, 2)
    released = [incident("I1", "SW", 100.0), incident("I2", "SW", 3000.0, "Critical"), incident("I3", "NE", 3500.0)]
    x = features(3600.0, released, zones, SPEC)
    named = dict(zip(feature_names(zones, SPEC), x))
    # By hand at t = 3600 (hour 1): last 30 min (1800, 3600]: I2 in zone 0 and I3 in zone 3.
    #   Last 60 min (0, 3600]: all three. Rate today: count / max(1 h, elapsed) = per hour.
    assert named["hour_1"] == 1 and named["hour_0"] == 0
    assert (named["last30_zone0"], named["last30_zone3"], named["last60_zone0"]) == (1, 1, 2)
    assert (named["rate_today_zone0"], named["critical_last60_zone0"], named["critical_rate_today_zone0"]) == (2, 1, 1)
    assert (named["critical_last60_all"], named["high_last60_all"]) == (1, 2)


def test_targets_count_the_next_hour_per_zone():
    zones = make_zones(NODES, 2)
    day = [incident("I1", "SW", 100.0), incident("I2", "NE", 3600.0, "Critical"), incident("I3", "NE", 3601.0)]
    # (0, 3600]: I1 in zone 0, I2 in zone 3 (critical); I3 at 3601 is outside.
    np.testing.assert_array_equal(targets(0.0, day, zones, SPEC), [1, 0, 0, 1, 0, 0, 0, 1])


def test_simple_predictors_read_their_inputs():
    zones = make_zones(NODES, 2)
    released = [incident("I1", "SW", 100.0), incident("I2", "SW", 3000.0, "Critical")]
    x = features(7200.0, released, zones, SPEC)[None, :]
    # last hour (3600, 7200]: nothing. Today's rate at 2 h: 2 incidents / 2 h = 1 per hour in zone 0, Critical 0.5.
    np.testing.assert_array_equal(simple_predictions(x, zones, SPEC, "last_hour"), np.zeros((1, 8)))
    np.testing.assert_array_equal(simple_predictions(x, zones, SPEC, "today_rate"), [[1, 0, 0, 0, 0.5, 0, 0, 0]])


def test_historical_mean_by_hour():
    times = np.array([0.0, 600.0, 3600.0])
    y = np.array([[1.0, 0.0], [3.0, 0.0], [5.0, 1.0]])
    table = HistoricalMean(DemandSpec(grid=1, horizon=3600.0, day_end=7200.0)).fit(times, y)
    np.testing.assert_array_equal(table.predict(np.array([100.0, 4000.0])), [[2.0, 0.0], [5.0, 1.0]])


# ---------------------------------------------------------------- the MLP
def test_backpropagation_equals_numerical_gradients():
    rng = np.random.default_rng(1)
    model = MLP(4, 5, 3, seed=2)
    x, y = rng.normal(size=(6, 4)), rng.normal(size=(6, 3))
    _, grads = model.gradients(x, y)
    epsilon = 1e-6
    for name in ("W1", "b1", "W2", "b2"):
        parameter, analytic = getattr(model, name), getattr(grads, name)
        numeric = np.zeros_like(parameter)
        for index in np.ndindex(parameter.shape):
            original = parameter[index]
            parameter[index] = original + epsilon
            plus = MLP.loss(model.predict(x), y)
            parameter[index] = original - epsilon
            minus = MLP.loss(model.predict(x), y)
            parameter[index] = original
            numeric[index] = (plus - minus) / (2 * epsilon)
        np.testing.assert_allclose(analytic, numeric, rtol=1e-4, atol=1e-8, err_msg=name)


def test_training_learns_a_simple_function_and_keeps_the_best_epoch():
    rng = np.random.default_rng(0)
    x = rng.uniform(-1, 1, size=(400, 2))
    y = np.stack([2 * x[:, 0] - x[:, 1], np.abs(x[:, 0])], axis=1)
    model = MLP(2, 16, 2, seed=0)
    before = MLP.loss(model.predict(x[300:]), y[300:])
    best, history = train(model, x[:300], y[:300], x[300:], y[300:], learning_rate=0.1, epochs=200, batch_size=32, seed=0)
    after = MLP.loss(best.predict(x[300:]), y[300:])
    assert after < before / 10
    assert after == pytest.approx(min(h["valid_loss"] for h in history))


def test_model_file_round_trip(tmp_path):
    zones = make_zones(NODES, 2)
    x = np.random.default_rng(0).normal(size=(10, len(feature_names(zones, SPEC))))
    mean, std = normalisation(x)
    model = DemandModel(MLP(x.shape[1], 4, 8, seed=0), mean, std, SPEC, zones, np.ones((SPEC.hours, 8)),
                        city_fingerprint(NODES))
    model.save(tmp_path / "m.npz")
    loaded = DemandModel.load(tmp_path / "m.npz", NODES)
    released = [incident("I1", "SW", 100.0)]
    for got, expected in zip(loaded.predict(3600.0, released), model.predict(3600.0, released)):
        np.testing.assert_allclose(got, expected)
    assert loaded.spec == SPEC and loaded.zones == zones
    assert all(value >= 0 for part in loaded.predict(3600.0, released) for value in part)   # counts: clipped at 0


def test_a_model_is_refused_for_another_city(tmp_path):
    # What: a model trained on one city must not run on another one, where its zones would mean something else.
    zones = make_zones(NODES, 2)
    n_in = len(feature_names(zones, SPEC))
    model = DemandModel(MLP(n_in, 4, 8, seed=0), np.zeros(n_in), np.ones(n_in), SPEC, zones,
                        np.ones((SPEC.hours, 8)), city_fingerprint(NODES))
    model.save(tmp_path / "m.npz")
    moved = dict(NODES, NE=Node("NE", "NE", 100, 101, "normal"))       # one node moved by 1 m
    with pytest.raises(ValueError, match="another city"):
        DemandModel.load(tmp_path / "m.npz", moved)


# ---------------------------------------------------------------- the training script
@pytest.mark.skipif(not (ROOT / "incident_generator.py").is_file(), reason="generator not in the repository")
def test_train_and_report_commands(tmp_path):
    sys.path.insert(0, str(ROOT))
    import incident_generator
    from experiments.train_demand import main
    root = tmp_path / "days"
    root.mkdir()
    rows = []
    for index, (split, day) in enumerate([("training", 0), ("training", 1), ("validation", 0)], start=1):
        incident_generator.write_scenario(root / f"Scenario{index}", seed=5, day=day, split=split, demand_scale=0.3,
                                          city=ROOT / "city")
        rows.append(f"Scenario{index},{split}")
    (root / "splits.csv").write_text("scenario,split\n" + "\n".join(rows) + "\n")
    out = tmp_path / "models" / "m.npz"
    assert main(["train", str(root), "--out", str(out), "--epochs", "3"]) == 0
    meta = json.loads(out.with_suffix(".json").read_text())
    assert meta["training_days"] == 2 and meta["validation_days"] == 1 and set(meta["validation_mse"]) == {
        "mlp", "historical", "last_hour", "today_rate"}
    assert main(["report", str(out), str(root), "--split", "validation"]) == 0
