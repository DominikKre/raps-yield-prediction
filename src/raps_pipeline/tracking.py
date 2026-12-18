"""Store validation metrics and model artifacts in MLflow."""

import json
import os
from pathlib import Path

import mlflow

from src.raps_pipeline.compare import MODEL_NAMES, SEQUENCE_MODEL_NAMES


def track_models(model_dir, output_dir, report):
    model_dir, output_dir = Path(model_dir), Path(output_dir)
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI") or (output_dir / "mlruns").resolve().as_uri()
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("raps_yield_prediction")
    for name in MODEL_NAMES:
        metrics_path = model_dir / f"{name}_metrics.json"
        with metrics_path.open() as stream:
            result = json.load(stream)
        with mlflow.start_run(run_name=name):
            mlflow.log_params({
                "model": name,
                "seed": result["seed"],
                "weather_window": result["weather_window"],
                "split": "site_year_grouped",
            })
            mlflow.set_tag("pipeline_run", output_dir.name)
            mlflow.set_tag("selected", str(name == report["selected_model"]).lower())
            for metric, value in result["validation"].items():
                mlflow.log_metric(f"validation_{metric}", value)
            for index, fold in enumerate(result["cross_validation"], 1):
                for metric, value in fold.items():
                    mlflow.log_metric(f"cv_fold_{index}_{metric}", value)
            if "training" in result:
                for metric, value in result["training"]["final"].items():
                    mlflow.log_metric(f"training_{metric}", value)
                for index, fold in enumerate(result["training"]["folds"], 1):
                    for metric, value in fold.items():
                        mlflow.log_metric(f"cv_fold_{index}_training_{metric}", value)
            if name == report["selected_model"]:
                for metric, value in report["selected_model_test"].items():
                    mlflow.log_metric(f"test_{metric}", value)
            mlflow.log_artifact(str(metrics_path))
            if name in SEQUENCE_MODEL_NAMES:
                mlflow.log_artifact(str(model_dir / f"{name}.keras"), artifact_path="model")
                mlflow.log_artifact(str(model_dir / f"{name}_scalers.pkl"), artifact_path="model")
            else:
                mlflow.log_artifact(str(model_dir / f"{name}.pkl"), artifact_path="model")
            mlflow.log_artifact(str(output_dir / "comparison.json"))
    return tracking_uri
