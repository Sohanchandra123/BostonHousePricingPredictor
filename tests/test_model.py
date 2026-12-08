from sklearn.model_selection import train_test_split

from housing_price.model import Metrics, candidate_models, cross_validate, load, save


def test_every_candidate_learns_the_signal(synthetic_data):
    X, y = synthetic_data
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=0)
    for name, model in candidate_models().items():
        metrics = Metrics.compute(y_te, model.fit(X_tr, y_tr).predict(X_te))
        assert metrics.r2 > 0.6, name


def test_scaler_is_inside_pipeline():
    for model in candidate_models().values():
        assert model.steps[0][0] == "scaler"


def test_cross_validate_returns_score_per_model(synthetic_data):
    X, y = synthetic_data
    scores = cross_validate(candidate_models(), X, y, folds=3)
    assert set(scores) == set(candidate_models())
    assert scores["linear_regression"] > 0.9


def test_save_and_load_round_trip(synthetic_data, tmp_path):
    X, y = synthetic_data
    model = candidate_models()["ridge"].fit(X, y)
    path = tmp_path / "model.joblib"
    save(model, path, {"model": "ridge"})
    assert (tmp_path / "metrics.json").exists()
    assert load(path).predict(X.head(3)).tolist() == model.predict(X.head(3)).tolist()
