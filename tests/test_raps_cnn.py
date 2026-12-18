import tempfile
import unittest
from pathlib import Path

import numpy as np
import tensorflow as tf

from src.raps_pipeline.train_cnn import fit_one, train_model


class CnnTests(unittest.TestCase):
    def test_fit_and_scalers_exclude_validation_groups(self):
        rng = np.random.default_rng(42)
        weather = rng.normal(size=(4, 365, 23)).astype(np.float32)
        weather[3] += 100
        indices = np.repeat(np.arange(4), 2)
        target = np.arange(8, dtype=float)
        model, weather_scaler, target_scaler, result, training = fit_one(
            weather, indices, target, np.arange(6), np.arange(6, 8),
            "cnn_simple", 42, epochs=1, batch_size=4,
        )
        self.assertEqual(model.input_shape, (None, 365, 23))
        self.assertAlmostEqual(weather_scaler.mean_[0], weather[:3, :, 0].mean(), places=5)
        self.assertAlmostEqual(target_scaler.mean_[0], target[:6].mean())
        self.assertTrue(np.isfinite(result["rmse"]))
        self.assertEqual(training["epochs_completed"], 1)
        self.assertEqual(training["best_epoch"], 1)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.keras"
            model.save(path)
            restored = tf.keras.models.load_model(path)
            self.assertEqual(restored.output_shape, (None, 1))

    def test_lstm_trains_and_restores_with_scalar_output(self):
        rng = np.random.default_rng(7)
        weather = rng.normal(size=(3, 365, 23)).astype(np.float32)
        indices = np.repeat(np.arange(3), 2)
        target = np.arange(6, dtype=float)
        model, _, _, result, training = fit_one(
            weather, indices, target, np.arange(4), np.arange(4, 6),
            "lstm", 42, epochs=1, batch_size=4,
        )
        self.assertEqual(model.input_shape, (None, 365, 23))
        self.assertEqual(model.output_shape, (None, 1))
        self.assertTrue(np.isfinite(result["rmse"]))
        self.assertEqual(training["epochs_completed"], 1)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lstm.keras"
            model.save(path)
            restored = tf.keras.models.load_model(path)
            expected = model.predict(weather[:1], verbose=0)
            np.testing.assert_allclose(restored.predict(weather[:1], verbose=0), expected, rtol=1e-6, atol=1e-6)

    def test_lstm_cross_validation_and_final_artifacts(self):
        rng = np.random.default_rng(42)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            weather = rng.normal(size=(20, 365, 23)).astype(np.float32)
            indices = np.repeat(np.arange(20), 4)
            targets = rng.normal(size=len(indices))
            dataset = root / "dataset.npz"
            np.savez(dataset, weather=weather, group_index=indices, yield_values=targets,
                     groups=np.array([f"site-{i}" for i in range(20)]),
                     features=np.array([f"feature-{i}" for i in range(23)]))
            result = train_model(dataset, root / "models", "lstm", epochs=1, batch_size=16)
            self.assertEqual(len(result["cross_validation"]), 5)
            self.assertEqual(len(result["training"]["folds"]), 5)
            self.assertTrue((root / "models/lstm.keras").is_file())
            self.assertTrue((root / "models/lstm_scalers.pkl").is_file())
            self.assertTrue((root / "models/lstm_metrics.json").is_file())


if __name__ == "__main__":
    unittest.main()
