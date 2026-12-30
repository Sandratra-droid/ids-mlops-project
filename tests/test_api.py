import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import app

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "models" / "ids_model.joblib"
SCHEMA_PATH = ROOT / "models" / "feature_schema.json"

client = TestClient(app)


def test_root():
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["service"] == "Network Intrusion Detection API"


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert "model_available" in response.json()


def test_metrics():
    response = client.get("/metrics")
    assert response.status_code == 200
    assert "ids_api_requests_total" in response.text


@pytest.mark.skipif(
    not MODEL_PATH.exists() or not SCHEMA_PATH.exists(),
    reason="Modèle absent",
)
def test_prediction():
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))

    payload = {
        "features": {
            feature: 0
            for feature in schema["features"]
        }
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == 200

    result = response.json()
    assert result["prediction"] in ["BENIGN", "ATTACK"]
    assert 0 <= result["attack_score"] <= 1

@pytest.mark.skipif(
    not MODEL_PATH.exists() or not SCHEMA_PATH.exists(),
    reason="Modèle absent",
)
def test_predict_batch():
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    row = {feature: 0 for feature in schema["features"]}
    response = client.post("/predict-batch", json={"rows": [row, row]})
    assert response.status_code == 200
    assert response.json()["count"] == 2    