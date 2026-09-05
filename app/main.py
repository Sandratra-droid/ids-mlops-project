import json
import logging
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Response
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "models" / "ids_model.joblib"
SCHEMA_PATH = ROOT / "models" / "feature_schema.json"
LOG_DIR = ROOT / "logs"

LOG_DIR.mkdir(exist_ok=True)

logging.basicConfig(
    filename=LOG_DIR / "api.log",
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger("ids-api")

REQUEST_COUNTER = Counter(
    "ids_api_requests_total",
    "Nombre total de requêtes API",
    ["endpoint"],
)

PREDICTION_COUNTER = Counter(
    "ids_predictions_total",
    "Nombre de prédictions",
    ["result"],
)

PREDICTION_LATENCY = Histogram(
    "ids_prediction_duration_seconds",
    "Durée de prédiction",
)

MODEL_READY = Gauge(
    "ids_model_ready",
    "1 si le modèle est disponible, 0 sinon",
)

app = FastAPI(
    title="Network Intrusion Detection API",
    version="1.0.0",
)


class FlowRequest(BaseModel):
    features: dict[str, Any]


def artifacts_exist():
    return MODEL_PATH.exists() and SCHEMA_PATH.exists()


def load_artifacts():
    if not artifacts_exist():
        MODEL_READY.set(0)
        raise FileNotFoundError("Modèle introuvable. Lancez train.py.")

    model = joblib.load(MODEL_PATH)
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    MODEL_READY.set(1)

    return model, schema


@app.get("/")
def root():
    REQUEST_COUNTER.labels(endpoint="/").inc()
    return {
        "service": "Network Intrusion Detection API",
        "version": "1.0.0",
    }


@app.get("/health")
def health():
    REQUEST_COUNTER.labels(endpoint="/health").inc()

    available = artifacts_exist()
    MODEL_READY.set(1 if available else 0)

    return {
        "status": "ok" if available else "model_not_ready",
        "model_available": available,
    }


@app.get("/model-info")
def model_info():
    REQUEST_COUNTER.labels(endpoint="/model-info").inc()

    try:
        _, schema = load_artifacts()
        return {
            "model_name": schema["model_name"],
            "features_count": len(schema["features"]),
            "classes": schema["classes"],
        }
    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error))


@app.post("/predict")
def predict(request: FlowRequest):
    REQUEST_COUNTER.labels(endpoint="/predict").inc()
    start_time = time.perf_counter()

    try:
        model, schema = load_artifacts()
        expected_features = schema["features"]

        input_df = pd.DataFrame([request.features])
        input_df.columns = input_df.columns.str.strip()

        aligned_df = input_df.reindex(columns=expected_features)
        aligned_df = aligned_df.apply(pd.to_numeric, errors="coerce")
        aligned_df = aligned_df.replace([np.inf, -np.inf], np.nan)

        prediction = int(model.predict(aligned_df)[0])
        probabilities = model.predict_proba(aligned_df)[0]

        attack_index = list(
            model.named_steps["classifier"].classes_
        ).index(1)

        attack_score = float(probabilities[attack_index])
        result = "ATTACK" if prediction == 1 else "BENIGN"

        PREDICTION_COUNTER.labels(result=result).inc()
        PREDICTION_LATENCY.observe(time.perf_counter() - start_time)

        logger.info(
            "prediction=%s score=%.4f features=%s",
            result,
            attack_score,
            len(request.features),
        )

        return {
            "prediction": result,
            "attack_score": attack_score,
            "threshold": 0.5,
        }

    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error))

    except Exception as error:
        logger.exception("Erreur prediction: %s", error)
        raise HTTPException(status_code=500, detail=str(error))


@app.get("/metrics")
def metrics():
    return Response(
        content=generate_latest(),
        media_type=CONTENT_TYPE_LATEST,
    )