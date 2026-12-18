import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import mlflow

from src.raps_pipeline.compare import MODEL_NAMES, SEQUENCE_MODEL_NAMES
from src.raps_pipeline.tracking import track_models


class TrackingTests(unittest.TestCase):
    def test_records_models_and_test_metrics_only_for_selected_model(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            models = root / "models"
            models.mkdir()
            report = {"selected_model": "lstm", "selected_model_test": {"rmse": 1.0}}
            (root / "comparison.json").write_text(json.dumps(report))
            for name in MODEL_NAMES:
                result = {"seed": 42, "weather_window": "full calendar year",
                          "validation": {"rmse": 2.0}, "cross_validation": [{"rmse": 3.0}] * 5}
                (models / f"{name}_metrics.json").write_text(json.dumps(result))
                suffixes = (".keras", "_scalers.pkl") if name in SEQUENCE_MODEL_NAMES else (".pkl",)
                for suffix in suffixes:
                    (models / f"{name}{suffix}").write_text("test artifact")
            with patch.dict("os.environ", {}, clear=True):
                uri = track_models(models, root, report)
            client = mlflow.MlflowClient(tracking_uri=uri)
            experiment = client.get_experiment_by_name("raps_yield_prediction")
            runs = client.search_runs([experiment.experiment_id])
            self.assertEqual(len(runs), 5)
            selected = [run for run in runs if run.data.tags["selected"] == "true"]
            self.assertEqual(len(selected), 1)
            self.assertEqual(selected[0].data.params["model"], "lstm")
            self.assertEqual(selected[0].data.metrics["test_rmse"], 1.0)
            self.assertEqual(
                {artifact.path for artifact in client.list_artifacts(selected[0].info.run_id, "model")},
                {"model/lstm.keras", "model/lstm_scalers.pkl"},
            )
            self.assertTrue(all("test_rmse" not in run.data.metrics for run in runs if run not in selected))


if __name__ == "__main__":
    unittest.main()
