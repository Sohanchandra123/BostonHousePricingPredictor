# Boston House Price Predictor

![CI](https://github.com/Sohanchandra123/BostonHousePricingPredictor/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.12-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-000000?logo=flask&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white)
![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)

An end-to-end machine-learning service that estimates median home values in Boston neighbourhoods. It covers the full path from **exploratory notebook → reproducible training pipeline with model selection → validated REST API → container → CI**.

---

## Architecture

```
                ┌─────────────── training (hp-train) ───────────────┐
OpenML dataset ─► data.py ─► 5-fold CV over 4 pipelines ─► best model ─► models/model.joblib
                │            (Scaler + LinearReg / Ridge /            models/metrics.json
                │             RandomForest / GradientBoosting)        │
                └─────────────────────────────────────────────────────┘
                                                                       │
                ┌──────────────── serving (gunicorn) ────────────────┐ ▼
 HTML form / JSON ─► app.py: validate input ─► model.predict ─► price (USD)
                     /  /predict  /predict_api  /health
                └─────────────────────────────────────────────────────┘
```

## Results

Model comparison with 5-fold cross-validation on the training split, then evaluation on a 20% hold-out set (12 features, 506 samples):

| Model | CV R² |
|-------|------:|
| **Gradient Boosting** ✅ selected | **0.847** |
| Random Forest | 0.833 |
| Ridge | 0.707 |
| Linear Regression | 0.707 |

| Hold-out metric | v1 notebook (linear, leaky scaling) | **v2 (gradient boosting)** |
|-----------------|:-----------------------------------:|:--------------------------:|
| R² | 0.723 | **0.915** |
| RMSE ($1,000s) | 4.20 | **2.50** |
| MAE ($1,000s) | 3.21 | **1.90** |

Average prediction error dropped by **~40%**. (v1 used a 75/25 split with seed 30; v2 uses 80/20 with seed 42, so treat the comparison as indicative.) Metrics are regenerated on every CI run (see the *train-and-smoke-test* job).

## Engineering highlights

| Area | What changed (v1 notebook → v2 service) |
|------|------------------------------------------|
| **Correctness** | Fixed **data leakage**. v1 re-fitted the `StandardScaler` on the test set. Scaling now lives inside an sklearn `Pipeline`, so it is fitted only on training folds. |
| **Model selection** | v1 used a single linear regression. v2 compares 4 models with 5-fold cross-validation and reports hold-out R²/RMSE/MAE. |
| **Reproducibility** | `load_boston` was removed in scikit-learn 1.2. v2 loads the data from OpenML with a local CSV cache and pins random seeds. The model is trained inside the Docker build, so pickles always match the library version. |
| **API** | Flask **application factory**, strict input validation (missing, non-numeric and non-finite values return `422` with a clear message), JSON errors and a `/health` endpoint. |
| **Testing** | pytest suite for the model and the API with a dependency-injected fake model (fast, no network), plus coverage reporting. |
| **CI/CD** | GitHub Actions: ruff lint → tests on Python 3.10/3.12 → train on the real data and smoke-test the live API → Docker build. |
| **Ops** | Slim, non-root Docker image with a `HEALTHCHECK`, a gunicorn WSGI server, a Procfile for PaaS and a Makefile for common tasks. |

## Quick start

```bash
git clone https://github.com/Sohanchandra123/BostonHousePricingPredictor.git
cd BostonHousePricingPredictor
python -m venv .venv && source .venv/bin/activate
make install      # pip install -e ".[dev]"
make train        # compare models, save the best to models/
make test         # pytest + coverage
make serve        # http://localhost:8000
```

Or with Docker:

```bash
docker build -t housing-price .
docker run --rm -p 8000:8000 housing-price
```

### API

```bash
curl -X POST localhost:8000/predict_api \
  -H "Content-Type: application/json" \
  -d '{"data": {"CRIM": 0.00632, "ZN": 18, "INDUS": 2.31, "CHAS": 0, "NOX": 0.538,
                "RM": 6.575, "AGE": 65.2, "DIS": 4.09, "RAD": 1, "TAX": 296,
                "PTRATIO": 15.3, "LSTAT": 4.98}}'
# → {"prediction": <median value in $1,000s>, "unit": "USD thousands"}
```

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | HTML form |
| `/predict` | POST | Form submission → rendered result |
| `/predict_api` | POST | JSON in, JSON out; `422` on invalid input |
| `/health` | GET | Liveness probe |

## Features

| Feature | Description |
|---------|-------------|
| CRIM | Per-capita crime rate by town |
| ZN | Proportion of residential land zoned for lots > 25,000 sq ft |
| INDUS | Proportion of non-retail business acres |
| CHAS | 1 if the tract bounds the Charles River |
| NOX | Nitric-oxide concentration (parts per 10 million) |
| RM | Average rooms per dwelling |
| AGE | Proportion of owner-occupied units built before 1940 |
| DIS | Weighted distance to five employment centres |
| RAD | Accessibility index to radial highways |
| TAX | Property-tax rate per $10,000 |
| PTRATIO | Pupil-teacher ratio |
| LSTAT | % lower-status population |

Target: **MEDV**, the median value of owner-occupied homes in $1,000s.

## Responsible ML

The original dataset includes a feature **`B`** derived from the proportion of Black residents per town. It encodes a racially biased assumption, which is why scikit-learn removed the dataset. **This project deliberately excludes `B`**, and the model performs well without it. The data is from 1978 and is used here only to demonstrate ML engineering practice, not for real valuations.

## Project structure

```
.
├── src/housing_price/
│   ├── config.py        # paths, seeds, feature list (env-overridable)
│   ├── data.py          # dataset loading + caching
│   ├── model.py         # candidate pipelines, CV, metrics, persistence
│   ├── train.py         # `hp-train` CLI
│   ├── app.py           # Flask app factory + validation
│   ├── wsgi.py          # gunicorn entry point
│   └── templates/home.html
├── tests/               # pytest: model + API
├── notebooks/           # original EDA notebook
├── Dockerfile  Procfile  Makefile  pyproject.toml
└── .github/workflows/ci.yml
```

## License

[Apache 2.0](LICENSE) © Sohan Chandra
