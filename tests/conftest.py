import numpy as np
import pandas as pd
import pytest

from train import build_pipeline, FEATURES


@pytest.fixture
def sample_data():
    rows = []

    for i in range(20):
        rows.append({
            "listing_id": i + 1,
            "latitude": 51.50 + i * 0.001,
            "longitude": -0.12 + i * 0.001,
            "accommodates": 2 + i % 4,
            "bathrooms": 1.0,
            "bedrooms": 1 + i % 3,
            "beds": 1 + i % 3,
            "minimum_nights": 2,
            "neighbourhood_cleansed": (
                "Westminster" if i % 2 == 0 else "Camden"
            ),
            "property_type": "Entire rental unit",
            "room_type": (
                "Entire home/apt" if i % 2 == 0
                else "Private room"
            ),
            "price": 80.0 + i * 10
        })

    df = pd.DataFrame(rows)

    # Добавляем пропущенные значения для проверки imputer
    df.loc[0, "bedrooms"] = np.nan
    df.loc[1, "property_type"] = np.nan

    return df


@pytest.fixture
def fitted_pipeline(sample_data):
    pipeline = build_pipeline()

    # Уменьшаем модель только для тестирования
    pipeline.set_params(
        model__regressor__n_estimators=5,
        model__regressor__n_jobs=1
    )

    pipeline.fit(
        sample_data[FEATURES],
        sample_data["price"]
    )

    return pipeline


@pytest.fixture
def valid_listing():
    return {
        "latitude": 51.5074,
        "longitude": -0.1278,
        "accommodates": 2,
        "bathrooms": 1.0,
        "bedrooms": 1.0,
        "beds": 1.0,
        "minimum_nights": 2,
        "neighbourhood_cleansed": "Westminster",
        "property_type": "Entire rental unit",
        "room_type": "Entire home/apt"
    }