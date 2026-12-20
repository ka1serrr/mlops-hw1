import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

from .schema import CATEGORICAL, FEATURES, NUMERIC, SEED

_DEFAULT_MAX_LEAF_NODES = 15


def feature_columns(frame):
    return [name for name in FEATURES if name in frame and frame[name].notna().any()]


def make_preprocessor(features):
    return ColumnTransformer([
        ("numeric", SimpleImputer(strategy="median", keep_empty_features=True),
         [name for name in NUMERIC if name in features]),

        ("category", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan,
                                    max_categories=64, dtype=float),
         [name for name in CATEGORICAL if name in features]),
    ], verbose_feature_names_out=False).set_output(transform="pandas")


def make_regressor(features, max_leaf_nodes=_DEFAULT_MAX_LEAF_NODES):
    return HistGradientBoostingRegressor(
        max_leaf_nodes=max_leaf_nodes, max_iter=100, learning_rate=0.08,
        min_samples_leaf=10, early_stopping=False, random_state=SEED,
        categorical_features=[name for name in CATEGORICAL if name in features],
    )


def metrics(actual, predicted):
    return {"mae": mean_absolute_error(actual, predicted),
            "rmse": root_mean_squared_error(actual, predicted)}


def fit_pipeline(train, max_leaf_nodes=_DEFAULT_MAX_LEAF_NODES):
    features = feature_columns(train)

    pipeline = Pipeline([
        ("preprocessor", make_preprocessor(features)),
        ("regressor", make_regressor(features, max_leaf_nodes=max_leaf_nodes)),
    ])

    return pipeline.fit(train[features], train.price)
