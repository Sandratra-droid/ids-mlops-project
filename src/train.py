import argparse
import json
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "raw" / "cicids_sample.csv"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
MLRUNS_DIR = ROOT / "mlruns"

TARGET_COLUMN = "Label"
RANDOM_STATE = 42


def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--max-rows",
        type=int,
        default=20000,
        help="Nombre maximal de lignes utilisées",
    )
    return parser.parse_args()


def load_dataset(max_rows):
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset introuvable : {DATA_PATH}")

    df = pd.read_csv(DATA_PATH, low_memory=False)
    df.columns = df.columns.str.strip()
    df = df.loc[:, ~df.columns.duplicated()]
    df = df.replace([np.inf, -np.inf], np.nan)

    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Colonne {TARGET_COLUMN} introuvable")

    df = df.dropna(subset=[TARGET_COLUMN])

    labels = df[TARGET_COLUMN].astype(str).str.strip().str.upper()
    df["target"] = np.where(labels == "BENIGN", 0, 1)

    if df["target"].nunique() < 2:
        raise ValueError("Le fichier choisi doit contenir BENIGN et ATTACK.")

    if len(df) > max_rows:
        df = df.sample(n=max_rows, random_state=RANDOM_STATE)

    X = df.drop(columns=[TARGET_COLUMN, "target"])
    X = X.apply(pd.to_numeric, errors="coerce")
    X = X.dropna(axis=1, how="all")

    y = df["target"]

    print(f"Lignes utilisées : {len(X)}")
    print(f"Features numériques : {X.shape[1]}")
    print(f"BENIGN : {(y == 0).sum()}")
    print(f"ATTACK : {(y == 1).sum()}")

    return X, y


def build_model():
    return RandomForestClassifier(
        n_estimators=150,
        max_depth=25,
        class_weight="balanced_subsample",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )


def main():
    args = parse_arguments()

    MODELS_DIR.mkdir(exist_ok=True)
    REPORTS_DIR.mkdir(exist_ok=True)
    MLRUNS_DIR.mkdir(exist_ok=True)

    X, y = load_dataset(args.max_rows)
    feature_names = X.columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("classifier", build_model()),
        ]
    )

    mlflow.set_tracking_uri(MLRUNS_DIR.resolve().as_uri())
    mlflow.set_experiment("network-intrusion-detection")

    with mlflow.start_run():
        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_test)
        probabilities = pipeline.predict_proba(X_test)[:, 1]

        metrics = {
            "accuracy": accuracy_score(y_test, predictions),
            "precision_attack": precision_score(
                y_test,
                predictions,
                pos_label=1,
                zero_division=0,
            ),
            "recall_attack": recall_score(
                y_test,
                predictions,
                pos_label=1,
                zero_division=0,
            ),
            "f1_attack": f1_score(
                y_test,
                predictions,
                pos_label=1,
                zero_division=0,
            ),
            "roc_auc": roc_auc_score(y_test, probabilities),
        }

        report = classification_report(
            y_test,
            predictions,
            labels=[0, 1],
            target_names=["BENIGN", "ATTACK"],
            zero_division=0,
        )

        matrix = confusion_matrix(y_test, predictions, labels=[0, 1])

        model_path = MODELS_DIR / "ids_model.joblib"
        schema_path = MODELS_DIR / "feature_schema.json"
        metrics_path = REPORTS_DIR / "metrics.json"
        report_path = REPORTS_DIR / "classification_report.txt"
        matrix_path = REPORTS_DIR / "confusion_matrix.csv"

        joblib.dump(pipeline, model_path)

        schema = {
            "model_name": "RandomForestClassifier",
            "target_column": TARGET_COLUMN,
            "features": feature_names,
            "features_count": len(feature_names),
            "classes": {
                "0": "BENIGN",
                "1": "ATTACK",
            },
        }

        schema_path.write_text(
            json.dumps(schema, indent=2),
            encoding="utf-8",
        )
        metrics_path.write_text(
            json.dumps(metrics, indent=2),
            encoding="utf-8",
        )
        report_path.write_text(report, encoding="utf-8")

        pd.DataFrame(
            matrix,
            index=["true_benign", "true_attack"],
            columns=["pred_benign", "pred_attack"],
        ).to_csv(matrix_path)

        mlflow.log_param("model_name", "RandomForestClassifier")
        mlflow.log_param("n_estimators", 150)
        mlflow.log_param("max_depth", 25)
        mlflow.log_param("max_rows", args.max_rows)
        mlflow.log_param("features_count", len(feature_names))

        for metric_name, metric_value in metrics.items():
            mlflow.log_metric(metric_name, metric_value)

        mlflow.log_artifact(str(model_path))
        mlflow.log_artifact(str(schema_path))
        mlflow.log_artifact(str(metrics_path))
        mlflow.log_artifact(str(report_path))
        mlflow.log_artifact(str(matrix_path))

        print("\n===== METRICS =====")
        for name, value in metrics.items():
            print(f"{name}: {value:.4f}")

        print("\n===== RAPPORT =====")
        print(report)


if __name__ == "__main__":
    main()
