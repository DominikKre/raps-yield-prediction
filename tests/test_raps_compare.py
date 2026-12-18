import json
import pickle
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.raps_pipeline.compare import MODEL_NAMES, compare
from src.raps_pipeline.train_tabular import metrics, split_groups, train_model


class ComparisonTests(unittest.TestCase):
    def test_selects_validation_winner_and_rejects_mismatched_split(self):
        rng = np.random.default_rng(2)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            weather = rng.normal(size=(20, 365, 23)).astype(np.float32)
            indices = np.repeat(np.arange(20), 4)
            y = weather.mean(axis=1)[indices, 0] * 100 + rng.normal(size=len(indices))
            np.savez(root / "dataset.npz", weather=weather, group_index=indices,
                     yield_values=y, groups=np.array([f"site-{i}" for i in range(20)]),
                     features=np.array([f"f{i}" for i in range(23)]))
            models = root / "models"
            result = train_model(root / "dataset.npz", models, "linear")
            for name in MODEL_NAMES:
                result["model"] = name
                result["validation"]["rmse"] = 1.0 if name == "linear" else 10.0
                (models / f"{name}_metrics.json").write_text(json.dumps(result))
            report = compare(root / "dataset.npz", models, root / "results")
            self.assertEqual(report["selected_model"], "linear")
            self.assertIn("rmse", report["selected_model_test"])
            result["seed"] = 1
            (models / "lstm_metrics.json").write_text(json.dumps(result))
            with self.assertRaisesRegex(ValueError, "incompatible split or seed"):
                compare(root / "dataset.npz", models, root / "results")

    def test_selects_lstm_and_inverse_transforms_test_predictions(self):
        from sklearn.preprocessing import StandardScaler
        from src.raps_pipeline.train_cnn import build_model

        rng = np.random.default_rng(3)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            weather = rng.normal(size=(20, 365, 23)).astype(np.float32)
            indices = np.repeat(np.arange(20), 4)
            y = rng.normal(loc=100, scale=10, size=len(indices))
            dataset = root / "dataset.npz"
            np.savez(dataset, weather=weather, group_index=indices, yield_values=y,
                     groups=np.array([f"site-{i}" for i in range(20)]),
                     features=np.array([f"f{i}" for i in range(23)]))
            models = root / "models"
            result = train_model(dataset, models, "linear")
            for name in MODEL_NAMES:
                result["model"] = name
                result["validation"]["rmse"] = 1.0 if name == "lstm" else 10.0
                (models / f"{name}_metrics.json").write_text(json.dumps(result))
            weather_scaler = StandardScaler().fit(weather.reshape(-1, 23))
            target_scaler = StandardScaler().fit(y.reshape(-1, 1))
            with (models / "lstm_scalers.pkl").open("wb") as stream:
                pickle.dump({"weather": weather_scaler, "target": target_scaler}, stream)
            model = build_model("lstm")
            model.save(models / "lstm.keras")
            _, _, test_groups = split_groups(indices)
            mask = np.isin(indices, test_groups)
            normalized = weather_scaler.transform(weather[indices[mask]].reshape(-1, 23)).reshape(-1, 365, 23)
            predictions = target_scaler.inverse_transform(model.predict(normalized, verbose=0)).reshape(-1)
            report = compare(dataset, models, root / "results")
            self.assertEqual(report["selected_model"], "lstm")
            self.assertAlmostEqual(report["selected_model_test"]["rmse"], metrics(y[mask], predictions)["rmse"], places=5)


if __name__ == "__main__":
    unittest.main()
