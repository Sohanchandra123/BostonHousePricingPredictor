"""Model definitions, evaluation and persistence."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def candidate_models(random_state: int = 42) -> dict[str, Pipeline]:
    """Pipelines compared during training.

    Scaling lives *inside* each pipeline, so it is fitted on training folds only.
    This fixes the data leakage in the original notebook, which re-fitted the
    scaler on the test set.
    """

    def scaled(estimator) -> Pipeline:
        return Pipeline([("scaler", StandardScaler()), ("model", estimator)])

    return {
        "linear_regression": scaled(LinearRegression()),
        "ridge": scaled(Ridge(alpha=1.0)),
        "random_forest": scaled(
            RandomForestRegressor(n_estimators=300, random_state=random_state, n_jobs=-1)
        ),
        "gradient_boosting": scaled(GradientBoostingRegressor(random_state=random_state)),
    }


@dataclass(frozen=True)
class Metrics:
    r2: float
    rmse: float
    mae: float

    @classmethod
    def compute(cls, y_true, y_pred) -> Metrics:
        return cls(
            r2=float(r2_score(y_true, y_pred)),
            rmse=float(np.sqrt(mean_squared_error(y_true, y_pred))),
            mae=float(mean_absolute_error(y_true, y_pred)),
        )


def cross_validate(
    models: dict[str, Pipeline], X: pd.DataFrame, y: pd.Series, folds: int = 5, seed: int = 42
) -> dict[str, float]:
    """Mean cross-validated R² for every candidate model."""
    cv = KFold(n_splits=folds, shuffle=True, random_state=seed)
    return {
        name: float(cross_val_score(model, X, y, cv=cv, scoring="r2").mean())
        for name, model in models.items()
    }


def save(model: Pipeline, path: Path, metadata: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    path.with_name("metrics.json").write_text(json.dumps(metadata, indent=2))


def load(path: Path) -> Pipeline:
    return joblib.load(path)


def metrics_to_dict(metrics: Metrics) -> dict[str, float]:
    return {k: round(v, 4) for k, v in asdict(metrics).items()}
