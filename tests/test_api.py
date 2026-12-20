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
        assert response.status_code == 200
        assert response.json()["prediction"] == pytest.approx(expected)

        assert client.post("/predict", json={"accommodates": 3}).status_code == 200
        assert client.post("/predict", json={}).status_code == 422
        assert client.post("/predict", json={"accommodates": -1}).status_code == 422
        assert client.post("/predict", json={"price": 100}).status_code == 422
