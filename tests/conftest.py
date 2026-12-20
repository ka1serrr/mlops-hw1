import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def listings():
    i = np.arange(60)

    return pd.DataFrame({
        "accommodates": np.where(i == 0, np.nan, 1 + i % 5),
        "room_type": np.where(i % 2, "Private room", "Entire home/apt"),
        "price": 55.0 + 25 * (i % 5) + 35 * (i % 2),
    })
