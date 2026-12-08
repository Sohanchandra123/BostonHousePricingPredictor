"""Central configuration, overridable through environment variables."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = Path(os.getenv("MODEL_PATH", ROOT / "models" / "model.joblib"))
METRICS_PATH = Path(os.getenv("METRICS_PATH", ROOT / "models" / "metrics.json"))
RANDOM_STATE = int(os.getenv("RANDOM_STATE", "42"))
TEST_SIZE = float(os.getenv("TEST_SIZE", "0.2"))

TARGET = "MEDV"

# Feature "B" (a transformation of the proportion of Black residents) is excluded
# on purpose: it encodes a racially biased assumption and is not appropriate as a
# predictor. See the "Responsible ML" section of the README.
FEATURES: tuple[str, ...] = (
    "CRIM",  # per-capita crime rate by town
    "ZN",  # proportion of residential land zoned for lots > 25,000 sq.ft.
    "INDUS",  # proportion of non-retail business acres per town
    "CHAS",  # Charles River dummy (1 if tract bounds river)
    "NOX",  # nitric-oxide concentration (parts per 10 million)
    "RM",  # average number of rooms per dwelling
    "AGE",  # proportion of owner-occupied units built before 1940
    "DIS",  # weighted distance to five Boston employment centres
    "RAD",  # index of accessibility to radial highways
    "TAX",  # property-tax rate per $10,000
    "PTRATIO",  # pupil-teacher ratio by town
    "LSTAT",  # % lower status of the population
)
