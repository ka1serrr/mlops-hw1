import numpy as np
import pandas as pd

from listings.artifact import load_model, save_model
from listings.model import fit_pipeline


def test_pipeline_handles_missing_values_and_unknown_categories(listings):
    model = fit_pipeline(listings)
    incoming = pd.DataFrame({
        "accommodates": [np.nan, 250],
        "room_type": ["Unknown", "Private room"],
    })

    transformed = model.named_steps["preprocessor"].transform(incoming)
    assert transformed.loc[0, "accommodates"] == listings.accommodates.median()
    assert pd.isna(transformed.loc[0, "room_type"])

    predictions = model.predict(incoming)
    assert len(predictions) == len(incoming)
    assert np.isfinite(predictions).all()


def test_pickle_roundtrip_preserves_predictions(tmp_path, listings):
    model = fit_pipeline(listings)
    features = listings[model.feature_names_in_]
    path = tmp_path / "output" / "model.pkl"

    save_model(model, path)
    restored = load_model(path)

    np.testing.assert_array_equal(restored.predict(features), model.predict(features))
