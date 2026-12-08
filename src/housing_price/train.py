"""Train, compare and persist the best model.

Usage::

    python -m housing_price.train            # or: hp-train
"""

from __future__ import annotations

import argparse
import logging

from sklearn.model_selection import train_test_split

from housing_price import config
from housing_price.data import load_dataset
from housing_price.model import (
    Metrics,
    candidate_models,
    cross_validate,
    metrics_to_dict,
    save,
)

logger = logging.getLogger(__name__)


def train(cache: str | None = None) -> dict:
    X, y = load_dataset(cache)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE
    )

    models = candidate_models(config.RANDOM_STATE)
    cv_scores = cross_validate(models, X_train, y_train, seed=config.RANDOM_STATE)
    for name, score in sorted(cv_scores.items(), key=lambda kv: -kv[1]):
        logger.info("CV R²  %-18s %.4f", name, score)

    best_name = max(cv_scores, key=cv_scores.get)
    best = models[best_name].fit(X_train, y_train)
    test_metrics = Metrics.compute(y_test, best.predict(X_test))
    logger.info("Selected %s | hold-out %s", best_name, test_metrics)

    # Refit on all data for the served model; the hold-out metrics above are the
    # honest estimate of generalisation performance.
    best.fit(X, y)
    metadata = {
        "model": best_name,
        "features": list(config.FEATURES),
        "cv_r2": {k: round(v, 4) for k, v in cv_scores.items()},
        "holdout": metrics_to_dict(test_metrics),
        "n_samples": int(len(X)),
    }
    save(best, config.MODEL_PATH, metadata)
    logger.info("Saved model to %s", config.MODEL_PATH)
    return metadata


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", default="data/boston.csv", help="CSV cache for the dataset")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    train(args.cache)


if __name__ == "__main__":
    main()
