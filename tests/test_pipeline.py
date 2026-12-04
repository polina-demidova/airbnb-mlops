import pickle

import numpy as np

from sklearn.pipeline import Pipeline

from train import FEATURES, build_pipeline, save_model


def test_pipeline_structure():
    pipeline = build_pipeline()

    assert isinstance(pipeline, Pipeline)
    assert "preprocessor" in pipeline.named_steps
    assert "model" in pipeline.named_steps


def test_pipeline_predictions(sample_data, fitted_pipeline):
    X = sample_data[FEATURES]

    predictions = fitted_pipeline.predict(X)

    assert len(predictions) == len(X)
    assert np.isfinite(predictions).all()
    assert (predictions > 0).all()


def test_pipeline_unknown_category(
    sample_data, fitted_pipeline
):
    X = sample_data[FEATURES].iloc[[0]].copy()

    X["neighbourhood_cleansed"] = "Unknown neighbourhood"
    X["property_type"] = "Unknown property"

    predictions = fitted_pipeline.predict(X)

    assert len(predictions) == 1
    assert np.isfinite(predictions).all()


def test_pipeline_missing_values(
    sample_data, fitted_pipeline
):
    X = sample_data[FEATURES].iloc[[0]].copy()

    X["bedrooms"] = np.nan
    X["property_type"] = np.nan

    predictions = fitted_pipeline.predict(X)

    assert len(predictions) == 1
    assert np.isfinite(predictions).all()


def test_model_serialization(
    sample_data, fitted_pipeline, tmp_path, monkeypatch
):
    model_path = tmp_path / "model.pkl"

    monkeypatch.setenv("MODEL_PATH", str(model_path))

    X = sample_data[FEATURES]

    predictions_before = fitted_pipeline.predict(X)

    saved_path = save_model(fitted_pipeline)

    assert saved_path == model_path
    assert model_path.exists()
    assert model_path.stat().st_size > 0

    with open(model_path, "rb") as file:
        loaded_pipeline = pickle.load(file)

    predictions_after = loaded_pipeline.predict(X)

    np.testing.assert_allclose(
        predictions_before,
        predictions_after,
        rtol=1e-10,
        atol=1e-10
    )