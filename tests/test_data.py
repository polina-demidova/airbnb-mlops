import io
from unittest.mock import Mock

import numpy as np
import pandas as pd

from train import load_data, prepare_data, FEATURES


def test_load_data_from_s3(sample_data, monkeypatch):
    # Тестовые переменные окружения
    env = {
        "S3_ENDPOINT_URL": "https://example.com",
        "S3_REGION": "ru-central1",
        "AWS_ACCESS_KEY_ID": "test-key",
        "AWS_SECRET_ACCESS_KEY": "test-secret",
        "S3_BUCKET": "test-bucket",
        "S3_KEY": "listings.csv"
    }

    for key, value in env.items():
        monkeypatch.setenv(key, value)

    monkeypatch.setattr(
        "train.load_dotenv", lambda: None
    )

    # Имитируем ответ S3
    csv_data = sample_data.to_csv(index=False)

    mock_s3 = Mock()
    mock_s3.get_object.return_value = {
        "Body": io.BytesIO(csv_data.encode("utf-8"))
    }

    monkeypatch.setattr(
        "train.boto3.client",
        Mock(return_value=mock_s3)
    )

    result = load_data()

    pd.testing.assert_frame_equal(
        result,
        sample_data,
        check_dtype=False
    )

    mock_s3.get_object.assert_called_once_with(
        Bucket="test-bucket",
        Key="listings.csv"
    )


def test_prepare_data(sample_data):
    X_train, X_test, y_train, y_test = prepare_data(
        sample_data
    )

    assert len(X_train) == len(y_train)
    assert len(X_test) == len(y_test)

    assert len(X_train) > 0
    assert len(X_test) > 0

    assert len(X_train) + len(X_test) == len(sample_data)

    assert list(X_train.columns) == FEATURES
    assert list(X_test.columns) == FEATURES

    assert (y_train > 0).all()
    assert (y_test > 0).all()


def test_prepare_data_removes_invalid_prices(sample_data):
    invalid_rows = pd.concat(
        [sample_data.iloc[[0]].copy() for _ in range(4)],
        ignore_index=True
    )

    invalid_rows["price"] = [0, -100, np.nan, np.inf]

    df = pd.concat(
        [
            sample_data,
            invalid_rows,
            sample_data.iloc[[0]]
        ],
        ignore_index=True
    )

    X_train, X_test, y_train, y_test = prepare_data(df)

    # Некорректные цены и дубликат должны быть удалены
    assert len(X_train) + len(X_test) == len(sample_data)

    assert np.isfinite(y_train).all()
    assert np.isfinite(y_test).all()

    assert (y_train > 0).all()
    assert (y_test > 0).all()


def test_no_listing_id_overlap(sample_data):
    df = pd.concat(
        [
            sample_data,
            sample_data.assign(
                price=sample_data["price"] + 5
            )
        ],
        ignore_index=True
    )

    X_train, X_test, _, _ = prepare_data(df)

    train_ids = set(df.loc[X_train.index, "listing_id"])
    test_ids = set(df.loc[X_test.index, "listing_id"])

    assert train_ids.isdisjoint(test_ids)