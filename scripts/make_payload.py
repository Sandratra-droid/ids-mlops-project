import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "raw" / "cicids_sample.csv"
SCHEMA_PATH = ROOT / "models" / "feature_schema.json"

df = pd.read_csv(DATA_PATH, low_memory=False)
df.columns = df.columns.str.strip()

schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
features = schema["features"]

row = df.reindex(columns=features).iloc[0].copy()
row = row.replace([np.inf, -np.inf], np.nan)
row = row.fillna(0)

payload = {
    "features": {
        feature: float(row[feature])
        for feature in features
    }
}

print(json.dumps(payload))