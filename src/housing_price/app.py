"""Flask application: HTML form plus a JSON prediction API."""

from __future__ import annotations

import logging
import math
from typing import Any, Protocol

import pandas as pd
from flask import Flask, jsonify, render_template, request

from housing_price import __version__, config

logger = logging.getLogger(__name__)


class Regressor(Protocol):
    def predict(self, X: pd.DataFrame) -> Any: ...


class ValidationError(ValueError):
    """Raised when request payload is invalid."""


def parse_features(payload: dict[str, Any]) -> pd.DataFrame:
    """Validate a ``{feature: value}`` mapping and return a one-row DataFrame."""
    if not isinstance(payload, dict):
        raise ValidationError("'data' must be an object of feature: value pairs")

    missing = [f for f in config.FEATURES if f not in payload]
    if missing:
        raise ValidationError(f"Missing features: {', '.join(missing)}")

    row: dict[str, float] = {}
    for feature in config.FEATURES:
        try:
            value = float(payload[feature])
        except (TypeError, ValueError):
            raise ValidationError(f"Feature '{feature}' must be numeric") from None
        if not math.isfinite(value):
            raise ValidationError(f"Feature '{feature}' must be finite")
        row[feature] = value
    return pd.DataFrame([row], columns=list(config.FEATURES))


def create_app(model: Regressor | None = None) -> Flask:
    """Application factory. Pass ``model`` to inject a fake in tests."""
    app = Flask(__name__)

    if model is None:
        from housing_price.model import load

        model = load(config.MODEL_PATH)
        logger.info("Loaded model from %s", config.MODEL_PATH)

    def predict_one(features: pd.DataFrame) -> float:
        # MEDV is in $1,000s
        return round(float(model.predict(features)[0]), 2)

    @app.get("/health")
    def health():
        return jsonify(status="ok", version=__version__)

    @app.get("/")
    def home():
        return render_template("home.html", features=config.FEATURES)

    @app.post("/predict_api")
    def predict_api():
        body = request.get_json(silent=True) or {}
        try:
            features = parse_features(body.get("data"))
        except ValidationError as exc:
            return jsonify(error=str(exc)), 422
        price = predict_one(features)
        return jsonify(prediction=price, unit="USD thousands")

    @app.post("/predict")
    def predict_form():
        try:
            features = parse_features(request.form.to_dict())
        except ValidationError as exc:
            return render_template("home.html", features=config.FEATURES, error=str(exc)), 422
        price = predict_one(features)
        return render_template(
            "home.html",
            features=config.FEATURES,
            values=request.form,
            prediction_text=f"Estimated median value: ${price * 1000:,.0f}",
        )

    return app
