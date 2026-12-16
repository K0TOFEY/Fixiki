from io import BytesIO

import numpy as np
import pandas as pd

import dashboard
import functions


def _trained_data():
    sensors = pd.DataFrame({
        "sensor_000": [-3, -2, -1.5, -1, 1, 1.5, 2, 3],
    })
    bad = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    names = ["sensor_000"]
    fitted = functions.fit_logistic(sensors, bad, names, len(sensors))
    model = {
        "available": True,
        "sensors": names,
        "fitted": fitted,
        "threshold": 0,
        "risk_thresholds": (-100, -50),
    }
    return sensors, bad, model


def _client_with_data(monkeypatch, sensors, bad, model):
    data = {"sensors": sensors, "model": model, "keys": model["sensors"], "bad": bad}
    monkeypatch.setattr(dashboard, "current_data", lambda: data)
    monkeypatch.setitem(dashboard.STATE, "data", data)
    monkeypatch.setattr(dashboard, "selected_dates", lambda _: ("start", "end"))
    monkeypatch.setattr(dashboard, "latest_attention_class", lambda _: "zone-green")
    dashboard.app.config["TESTING"] = True
    return dashboard.app.test_client()


def test_read_features_text_maps_590_sensor_columns():
    contents = " ".join(str(index) for index in range(590))

    sensors = functions.read_features_text(contents)

    assert sensors.shape == (1, 590)
    assert sensors.loc[0, "sensor_000"] == 0
    assert sensors.loc[0, "sensor_589"] == 589


def test_upload_page_predicts_each_row_in_features_file(monkeypatch):
    sensors, bad, model = _trained_data()
    client = _client_with_data(monkeypatch, sensors, bad, model)

    response = client.post("/upload", data={
        "mode": "model_file_prediction",
        "model_features_file": (BytesIO(b"-2\n2\n"), "features.data"),
    })
    page = response.get_data(as_text=True)

    assert response.status_code == 200
    assert "Обработано изделий: 2" in page
    assert "Предсказано годных: 1, брака: 1" in page
    assert "Годное" in page
    assert "Брак" in page


def test_upload_page_rejects_features_file_with_wrong_column_count(monkeypatch):
    sensors, bad, model = _trained_data()
    client = _client_with_data(monkeypatch, sensors, bad, model)

    response = client.post("/upload", data={
        "mode": "model_file_prediction",
        "model_features_file": (BytesIO(b"1 2\n"), "features.data"),
    })

    assert response.status_code == 200
    assert "Число столбцов в файле (2) не совпадает с историческим набором (1)." in response.get_data(as_text=True)


def test_upload_page_rejects_missing_model_sensor_value(monkeypatch):
    sensors, bad, model = _trained_data()
    client = _client_with_data(monkeypatch, sensors, bad, model)

    response = client.post("/upload", data={
        "mode": "model_file_prediction",
        "model_features_file": (BytesIO(b"nan\n"), "features.data"),
    })

    assert response.status_code == 200
    assert "В строке 1 нет конечного числового значения датчика sensor_000." in response.get_data(as_text=True)
