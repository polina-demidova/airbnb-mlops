import pickle

import numpy as np
import pandas as pd
import pytest

from fastapi.testclient import TestClient

import api


@pytest.fixture
def client(fitted_pipeline, tmp_path, monkeypatch):
    model_path = tmp_path / "model.pkl"

    with open(model_path, "wb") as file:
        pickle.dump(fitted_pipeline, file)

    monkeypatch.setattr(
        api, "MODEL_PATH", str(model_path)
    )

    with TestClient(api.app) as test_client:
        yield test_client


def test_root(client):
    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["status"] == "running"


def test_health(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["model_loaded"] is True


def test_predict_valid_input(
    client, valid_listing, fitted_pipeline
):
    response = client.post(
        "/predict",
        json=valid_listing
    )

    assert response.status_code == 200

    result = response.json()

    assert "predicted_price" in result
    assert isinstance(result["predicted_price"], (int, float))
    assert np.isfinite(result["predicted_price"])
    assert result["predicted_price"] > 0

    expected = fitted_pipeline.predict(
        pd.DataFrame([valid_listing])
    )[0]

    assert result["predicted_price"] == pytest.approx(
        round(float(expected), 2)
    )


def test_predict_invalid_type(client, valid_listing):
    payload = valid_listing.copy()
    payload["accommodates"] = "invalid"

    response = client.post("/predict", json=payload)

    assert response.status_code == 422


def test_predict_invalid_value(client, valid_listing):
    payload = valid_listing.copy()
    payload["accommodates"] = 0

    response = client.post("/predict", json=payload)

    assert response.status_code == 422


def test_predict_missing_field(client, valid_listing):
    payload = valid_listing.copy()
    del payload["latitude"]

    response = client.post("/predict", json=payload)

    assert response.status_code == 422