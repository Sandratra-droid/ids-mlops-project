import json
import os
from typing import Dict, List

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Response
from fastapi.middleware.cors import CORSMiddleware
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, generate_latest
from pydantic import BaseModel
from pathlib import Path
from fastapi.responses import FileResponse

MODEL_PATH = os.getenv("MODEL_PATH", "models/ids_model.joblib")
SCHEMA_PATH = os.getenv("SCHEMA_PATH", "models/feature_schema.json")

REQUESTS = Counter("ids_api_requests_total", "Requetes HTTP", ["endpoint"])
PREDICTIONS = Counter("ids_predictions_total", "Predictions", ["label"])
MODEL_READY = Gauge("ids_model_ready", "1 si le modele est charge")

app = FastAPI(title="IDS MLOps API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

model = None
FEATURES = []


def load_features(path):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, list):
        return [str(x).strip() for x in data]
    if isinstance(data, dict):
        for key in ("features", "feature_names", "columns", "feature_columns", "numeric_features"):
            if key in data and isinstance(data[key], list):
                return [str(x).strip() for x in data[key]]
        for value in data.values():
            if isinstance(value, list) and len(value) >= 10 and all(isinstance(x, str) for x in value):
                return [x.strip() for x in value]
    raise ValueError("Format de feature_schema.json non reconnu")


def load_artifacts():
    global model, FEATURES
    try:
        obj = joblib.load(MODEL_PATH)
        if isinstance(obj, dict):
            obj = obj.get("model") or obj.get("pipeline")
        model = obj
        FEATURES = load_features(SCHEMA_PATH)
        MODEL_READY.set(1)
    except Exception:
        model = None
        FEATURES = []
        MODEL_READY.set(0)


load_artifacts()


def to_label(value):
    text = str(value).strip()
    if text in ("0", "0.0"):
        return "BENIGN"
    if text in ("1", "1.0"):
        return "ATTACK"
    return text


class PredictRequest(BaseModel):
    features: Dict[str, float]

class BatchRequest(BaseModel):
    rows: List[Dict[str, float]]

@app.get("/")
def root():
    REQUESTS.labels("root").inc()
    return {"service": "Network Intrusion Detection API", "docs": "/docs"}

@app.get("/ui")
def ui():
    return FileResponse(Path(__file__).parent / "static" / "index.html")

@app.get("/health")
def health():
    REQUESTS.labels("health").inc()
    return {"status": "ok", "model_available": model is not None}


@app.get("/model-info")
def model_info():
    REQUESTS.labels("model-info").inc()
    if model is None:
        raise HTTPException(status_code=503, detail="Modele indisponible")
    classes = [to_label(c) for c in getattr(model, "classes_", [])]
    return {
        "model_type": type(model).__name__,
        "n_features": len(FEATURES),
        "classes": classes,
        "features": FEATURES,
    }


@app.post("/predict")
def predict(req: PredictRequest):
    REQUESTS.labels("predict").inc()
    if model is None:
        raise HTTPException(status_code=503, detail="Modele indisponible")
    row = {name: float(req.features.get(name, 0.0)) for name in FEATURES}
    X = pd.DataFrame([row], columns=FEATURES).replace([np.inf, -np.inf], 0.0).fillna(0.0)
    label = to_label(model.predict(X)[0])
    score = None
    if hasattr(model, "predict_proba"):
        classes = [to_label(c) for c in model.classes_]
        proba = model.predict_proba(X)[0]
        idx = classes.index("ATTACK") if "ATTACK" in classes else len(classes) - 1
        score = float(proba[idx])
    PREDICTIONS.labels(label).inc()
    return {"prediction": label, "attack_score": score}

@app.post("/predict-batch")
def predict_batch(req: BatchRequest):
    REQUESTS.labels("predict-batch").inc()
    if model is None:
        raise HTTPException(status_code=503, detail="Modele indisponible")
    if len(req.rows) == 0 or len(req.rows) > 2000:
        raise HTTPException(status_code=400, detail="Entre 1 et 2000 lignes")
    data = [{n: float(r.get(n, 0.0)) for n in FEATURES} for r in req.rows]
    X = pd.DataFrame(data, columns=FEATURES).replace([np.inf, -np.inf], 0.0).fillna(0.0)
    preds = model.predict(X)
    scores = [None] * len(preds)
    if hasattr(model, "predict_proba"):
        classes = [to_label(c) for c in model.classes_]
        idx = classes.index("ATTACK") if "ATTACK" in classes else len(classes) - 1
        scores = model.predict_proba(X)[:, idx].tolist()
    results = []
    for p, s in zip(preds, scores):
        label = to_label(p)
        PREDICTIONS.labels(label).inc()
        results.append({"prediction": label, "attack_score": s})
    return {"count": len(results), "results": results}

@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

