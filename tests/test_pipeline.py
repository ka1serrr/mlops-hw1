import numpy as np
import pandas as pd
import pytest

from listings.artifact import load_model, save_model
from listings.model import fit_pipeline


def test_pipeline_handles_missing_values_and_unknown_categories(listings):
    model = fit_pipeline(listings)

    incoming = pd.DataFrame({
        "accommodates": [np.nan, 250],
        "room_type": ["Unknown", "Private room"],
    })

    transformed = model.named_steps["preprocessor"].transform(incoming)

    if transformed.loc[0, "accommodates"] != listings.accommodates.median():
        pytest.fail("Пропуск в accommodates должен заменяться медианой")

    if not pd.isna(transformed.loc[0, "room_type"]):
        pytest.fail("Для неизвестного типа комнаты ожидали NaN")

    predictions = model.predict(incoming)

    if len(predictions) != len(incoming):
        pytest.fail(f"На {len(incoming)} строк получили {len(predictions)} прогнозов")

    if not np.isfinite(predictions).all():
        pytest.fail(f"В прогнозах есть NaN или бесконечность {predictions}")


def test_pickle_roundtrip_preserves_predictions(tmp_path, listings):
    model = fit_pipeline(listings)
    features = listings[model.feature_names_in_]

    path = tmp_path / "output" / "model.pkl"

    save_model(model, path)
    restored = load_model(path)

    if not np.array_equal(restored.predict(features), model.predict(features), equal_nan=True):
        pytest.fail("После загрузки модели из файла изменились прогнозы")
