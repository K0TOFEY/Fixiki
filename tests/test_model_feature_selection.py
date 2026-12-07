import numpy as np
import pandas as pd

import functions


def test_model_features_fuse_mann_whitney_and_forest_ranks_on_training_only(
    monkeypatch,
):
    sensors = [f"sensor_{index:03d}" for index in range(20)]
    bad = np.array([0, 1] * 10)
    mann_order = sensors[:15]
    forest_order = sensors[:5] + sensors[15:] + sensors[5:10]
    calls = []

    def fake_mann_ranking(clean, labels, split):
        calls.append(("mann", split))
        return pd.DataFrame({"Датчик": mann_order})

    def fake_forest_ranking(clean, labels, split, *, evaluate_auc=True):
        calls.append(("forest", split, evaluate_auc))
        return pd.DataFrame({"Датчик": forest_order}), None

    monkeypatch.setattr(functions, "mann_ranking", fake_mann_ranking)
    monkeypatch.setattr(functions, "forest_ranking", fake_forest_ranking)

    selected = functions.model_sensors(
        pd.DataFrame(columns=sensors),
        bad,
        train_end=12,
    )

    assert selected == [
        "sensor_000",
        "sensor_001",
        "sensor_002",
        "sensor_003",
        "sensor_004",
        "sensor_005",
        "sensor_006",
        "sensor_007",
        "sensor_015",
        "sensor_008",
    ]
    assert calls == [("mann", 12), ("forest", 12, False)]


def test_model_features_fall_back_when_ranked_features_underperform(
    monkeypatch,
):
    bad = np.array([0, 1] * 50)
    ranked_sensors = [f"sensor_{index:03d}" for index in range(10)]
    calls = []
    sensors = pd.DataFrame(
        {
            **{name: 1 - bad for name in ranked_sensors},
            **{name: bad for name in functions.MODEL_REFERENCE_SENSORS},
        }
    )

    def fake_mann_ranking(clean, labels, split):
        calls.append(("mann", split))
        return pd.DataFrame({"Датчик": ranked_sensors})

    def fake_forest_ranking(clean, labels, split, *, evaluate_auc=True):
        calls.append(("forest", split, evaluate_auc))
        return pd.DataFrame({"Датчик": ranked_sensors}), None

    monkeypatch.setattr(functions, "mann_ranking", fake_mann_ranking)
    monkeypatch.setattr(functions, "forest_ranking", fake_forest_ranking)
    monkeypatch.setattr(functions, "fit_logistic", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        functions,
        "score_logistic",
        lambda values, names, fitted: (values[names[0]].to_numpy(), None),
    )

    selected = functions.model_sensors(sensors, bad, train_end=100)

    assert selected == functions.MODEL_REFERENCE_SENSORS
    assert calls == [
        ("mann", 80),
        ("forest", 80, False),
    ]


def test_automl_models_use_shared_time_splits_and_metrics(monkeypatch):
    bad = np.tile([0, 1], 60)
    sensors = [f"sensor_{index:03d}" for index in range(10)]
    clean = pd.DataFrame({
        **{sensors[0]: bad.astype(float)},
        **{
            name: np.arange(len(bad), dtype=float) + index
            for index, name in enumerate(sensors[1:], start=1)
        },
    })
    calls = []

    def fake_runner(train, train_bad, validation, test):
        calls.append((len(train), len(train_bad), len(validation), len(test)))
        return validation[sensors[0]].to_numpy(), test[sensors[0]].to_numpy()

    monkeypatch.setattr(
        functions,
        "AUTOML_RUNNERS",
        [(name, name.lower(), name.lower(), fake_runner) for name in [
            "AutoGluon", "PyCaret", "MLJAR", "H2O AutoML", "FLAML", "TPOT"
        ]],
    )

    result = functions.make_automl_comparison(
        clean, bad, split=96, names=sensors
    )

    assert result["available"]
    assert (result["fit_end"], result["split"]) == (72, 96)
    assert calls == [(72, 72, 24, 24)] * 6
    for model in result["models"]:
        assert model["available"]
        assert model["threshold_selection"]["count"] == 24
        assert model["metrics"]["count"] == 24
        assert model["metrics"]["recall"] == 1
        assert model["metrics"]["precision"] == 1


def test_missing_automl_package_does_not_block_other_tools(monkeypatch):
    bad = np.tile([0, 1], 60)
    sensors = [f"sensor_{index:03d}" for index in range(10)]
    clean = pd.DataFrame({
        **{sensors[0]: bad.astype(float)},
        **{name: np.arange(len(bad), dtype=float) for name in sensors[1:]},
    })

    def missing_package(*args):
        raise ModuleNotFoundError("No module named 'autogluon'", name="autogluon")

    def working_runner(train, train_bad, validation, test):
        return validation[sensors[0]].to_numpy(), test[sensors[0]].to_numpy()

    monkeypatch.setattr(
        functions,
        "AUTOML_RUNNERS",
        [
            ("AutoGluon", "autogluon", "autogluon", missing_package),
            *[
                (name, name.lower(), name.lower(), working_runner)
                for name in ["PyCaret", "MLJAR", "H2O", "FLAML", "TPOT"]
            ],
        ],
    )

    result = functions.make_automl_comparison(clean, bad, split=96, names=sensors)

    assert result["available"]
    assert result["models"][0]["available"] is False
    assert "autogluon" in result["models"][0]["reason"]
    assert all(model["available"] for model in result["models"][1:])
