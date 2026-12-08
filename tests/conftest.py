import numpy as np
import pandas as pd
import pytest

from housing_price import config


@pytest.fixture
def synthetic_data() -> tuple[pd.DataFrame, pd.Series]:
    """Small deterministic dataset with the real feature schema (no network)."""
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(120, len(config.FEATURES))), columns=list(config.FEATURES))
    y = pd.Series(22 + 5 * X["RM"] - 3 * X["LSTAT"] + rng.normal(scale=0.5, size=120), name="MEDV")
    return X, y


@pytest.fixture
def valid_payload() -> dict[str, float]:
    return {
        "CRIM": 0.00632, "ZN": 18.0, "INDUS": 2.31, "CHAS": 0, "NOX": 0.538, "RM": 6.575,
        "AGE": 65.2, "DIS": 4.09, "RAD": 1, "TAX": 296, "PTRATIO": 15.3, "LSTAT": 4.98,
    }
