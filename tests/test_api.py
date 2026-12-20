import pandas as pd
import pytest
from fastapi.testclient import TestClient

from listings.api import app
from listings.artifact import save_model
from listings.model import fit_pipeline


def test_predict_uses_saved_pipeline_and_validates_input(tmp_path, monkeypatch, listings):
    model = fit_pipeline(listings)

    path = tmp_path / "model.pkl"
    save_model(model, path)
    monkeypatch.setenv("MODEL_PATH", str(path))

    listing = {"accommodates": 3, "room_type": "New category"}
    expected = model.predict(pd.DataFrame([listing]))[0]

    with TestClient(app) as client:
        response = client.post("/predict", json=listing)

        if response.status_code != 200:
            pytest.fail(f"API вернул {response.status_code} для {listing}")

        prediction = response.json()["prediction"]
        if prediction != pytest.approx(expected):
            pytest.fail(f"Прогноз API {prediction} отличается от прогноза модели {expected}")

        cases = [
            ({"accommodates": 3}, 200),
            ({}, 422),
            ({"accommodates": -1}, 422),
            ({"price": 100}, 422),
        ]

        for payload, status in cases:
            response = client.post("/predict", json=payload)
            if response.status_code != status:
                pytest.fail(f"Для {payload} ожидали HTTP {status}, получили {response.status_code}")
