import pytest
from fastapi.testclient import TestClient

from bank_recovery import api
from bank_recovery.schemas import EXAMPLE_CLIENT


@pytest.fixture
def client(model_path, monkeypatch):
    monkeypatch.setattr(api, "MODEL_PATH", model_path)
    monkeypatch.setattr(api, "API_KEY", None)
    api._requests.clear()
    with TestClient(api.app) as c:
        yield c


def payload(**overrides):
    return {**EXAMPLE_CLIENT, **overrides}


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "healthy"
    assert body["model_loaded"] is True
    assert body["model_version"]


def test_health_without_model(monkeypatch, tmp_path):
    monkeypatch.setattr(api, "MODEL_PATH", tmp_path / "missing.joblib")
    with TestClient(api.app) as c:
        assert c.get("/health").status_code == 503
        assert c.post("/predict", json=payload()).status_code == 503


def test_predict(client):
    r = client.post("/predict", json=payload())
    assert r.status_code == 200
    body = r.json()
    assert body["client_id"] == "CLI000123"
    assert 0 <= body["deterioration_probability"] <= 1
    assert body["current_classification"] == "WATCH_LIST"
    assert len(body["top_risk_factors"]) == 5


def test_predict_normalizes_categories(client):
    r = client.post("/predict", json=payload(business_sector="public sector", collateral_type="mortgage"))
    assert r.status_code == 200
    assert r.json()["business_sector"] == "PUBLIC_SECTOR"


@pytest.mark.parametrize(
    "overrides",
    [
        {"business_sector": "BANKING"},
        {"collateral_type": "CAR"},
        {"avg_interest_rate": 12.5},  # percent instead of fraction
        {"age": 15},
        {"monthly_income": 0},
    ],
)
def test_predict_rejects_invalid_input(client, overrides):
    assert client.post("/predict", json=payload(**overrides)).status_code == 422


def test_predict_rejects_missing_field(client):
    body = payload()
    del body["debt_ratio"]
    assert client.post("/predict", json=body).status_code == 422


def test_batch(client):
    clients = [payload(client_id=f"C{i}", days_since_last_payment=10 * i) for i in range(4)]
    r = client.post("/predict/batch", json={"clients": clients})
    assert r.status_code == 200
    body = r.json()
    assert body["client_count"] == 4
    assert [p["client_id"] for p in body["predictions"]] == ["C0", "C1", "C2", "C3"]
    assert body["flagged_count"] == sum(p["flagged_for_action"] for p in body["predictions"])


def test_batch_rejects_empty(client):
    assert client.post("/predict/batch", json={"clients": []}).status_code == 422


def test_model_info_hides_reference_profile(client):
    body = client.get("/model/info").json()
    assert "decision_rule" in body
    assert "reference_profile" not in body


def test_reference_endpoints(client):
    assert len(client.get("/sectors").json()["sectors"]) == 10
    assert client.get("/collaterals").json()["collaterals"] == ["MORTGAGE", "GUARANTEE", "PLEDGE", "NONE"]
    classes = client.get("/classifications").json()["classifications"]
    assert classes["LOSS"]["days_overdue"] == ">360 days"
    assert classes["WATCH_LIST"]["provision_rate"] == "20%"


def test_api_key_required_when_configured(client, monkeypatch):
    monkeypatch.setattr(api, "API_KEY", "secret")
    assert client.post("/predict", json=payload()).status_code == 401
    assert client.post("/predict", json=payload(), headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.post("/predict", json=payload(), headers={"X-API-Key": "secret"}).status_code == 200
    assert client.get("/health").status_code == 200  # health stays public


def test_rate_limit(client, monkeypatch):
    monkeypatch.setattr(api, "RATE_LIMIT_PER_MINUTE", 3)
    codes = [client.post("/predict", json=payload()).status_code for _ in range(4)]
    assert codes == [200, 200, 200, 429]
