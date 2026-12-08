"""Dataset loading."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from housing_price.config import FEATURES, TARGET

logger = logging.getLogger(__name__)


def load_dataset(cache: str | Path | None = None) -> tuple[pd.DataFrame, pd.Series]:
    """Return ``(X, y)`` for the Boston housing data.

    ``sklearn.datasets.load_boston`` was removed in scikit-learn 1.2, so the data
    is fetched from OpenML (dataset "boston", version 1) and optionally cached
    as CSV to avoid repeated downloads.
    """
    cache_path = Path(cache) if cache else None
    if cache_path and cache_path.exists():
        frame = pd.read_csv(cache_path)
    else:
        from sklearn.datasets import fetch_openml

        logger.info("Fetching Boston housing data from OpenML")
        # The liac-arff parser avoids a pandas-parser incompatibility with pandas 3.
        frame = fetch_openml(name="boston", version=1, as_frame=True, parser="liac-arff").frame
        if cache_path:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            frame.to_csv(cache_path, index=False)

    frame = frame.apply(pd.to_numeric)
    return frame[list(FEATURES)], frame[TARGET]
