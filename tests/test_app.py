import pytest

from housing_price.app import ValidationError, create_app, parse_features


class FakeModel:
    def predict(self, X):
        return [24.0]


@pytest.fixture
def client():
    return create_app(model=FakeModel()).test_client()


def test_health(client):
    assert client.get("/health").get_json()["status"] == "ok"


def test_home_renders_form(client):
    html = client.get("/").get_data(as_text=True)
    assert 'name="LSTAT"' in html and 'name="B"' not in html


def test_predict_api_success(client, valid_payload):
    res = client.post("/predict_api", json={"data": valid_payload})
    assert res.status_code == 200
    assert res.get_json() == {"prediction": 24.0, "unit": "USD thousands"}


def test_predict_api_rejects_missing_feature(client, valid_payload):
    valid_payload.pop("RM")
    res = client.post("/predict_api", json={"data": valid_payload})
    assert res.status_code == 422
    assert "RM" in res.get_json()["error"]


def test_predict_api_rejects_non_numeric(client, valid_payload):
    valid_payload["TAX"] = "lots"
    assert client.post("/predict_api", json={"data": valid_payload}).status_code == 422


def test_predict_form(client, valid_payload):
    res = client.post("/predict", data=valid_payload)
    assert res.status_code == 200
    assert "$24,000" in res.get_data(as_text=True)


@pytest.mark.parametrize("bad", [None, [], "x"])
def test_parse_features_rejects_non_objects(bad):
    with pytest.raises(ValidationError):
        parse_features(bad)


def test_parse_features_ignores_unknown_keys_and_orders_columns(valid_payload):
    frame = parse_features({**valid_payload, "B": 396.9})
    assert "B" not in frame.columns
    assert list(frame.columns)[0] == "CRIM"
