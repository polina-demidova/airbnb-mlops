from pathlib import Path

import pandas as pd

from train import (
    load_data,
    prepare_data,
    build_pipeline,
    RANDOM_STATE
)


def main():
    df = load_data()

    X_train, X_test, y_train, y_test = prepare_data(df)

    pipeline = build_pipeline()

    print("Training model...")
    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    results = pd.DataFrame({
        "predicted_price": predictions
    })

    # Перемешиваем тестовую выборку
    results = results.sample(
        frac=1,
        random_state=RANDOM_STATE
    ).reset_index(drop=True)

    # Формируем две непересекающиеся выборки
    split_idx = len(results) // 2

    baseline = results.iloc[:split_idx].copy()
    new = results.iloc[split_idx:].copy()

    output_dir = Path("examples")
    output_dir.mkdir(exist_ok=True)

    baseline.to_csv(
        output_dir / "baseline_predictions.csv",
        index=False
    )

    new.to_csv(
        output_dir / "new_predictions.csv",
        index=False
    )

    print(f"Baseline objects: {len(baseline)}")
    print(f"New objects: {len(new)}")
    print("Prediction files saved successfully")


if __name__ == "__main__":
    main()