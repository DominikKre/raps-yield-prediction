import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.model_selection import GroupShuffleSplit

from src.raps_pipeline.train_tabular import aggregate_weather, fit_mlp, grouped_folds, split_groups, train_model


class WorseningRegressor(RegressorMixin, BaseEstimator):
    def __init__(self, **kwargs):
        self.epoch = 0

    def fit(self, X, y):
        return self.partial_fit(X, y)

    def partial_fit(self, X, y):
        self.epoch += 1
        return self

    def predict(self, X):
        return np.full(len(X), self.epoch - 1, dtype=float)


class GroupedTrainingTests(unittest.TestCase):
    def test_splits_are_disjoint_and_deterministic(self):
        groups = np.repeat(np.arange(20), 3)
        train, val, test = split_groups(groups)
        self.assertFalse(set(train) & set(val))
        self.assertFalse(set(train) & set(test))
        self.assertFalse(set(val) & set(test))
        self.assertEqual(len(train), 12)
        self.assertEqual(len(val), 4)
        self.assertEqual(len(test), 4)
        for actual, expected in zip(split_groups(groups), (train, val, test)):
            np.testing.assert_array_equal(actual, expected)

    def test_linear_training_has_five_grouped_folds_and_no_test_metrics(self):
        rng = np.random.default_rng(42)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            weather = rng.normal(size=(20, 365, 23)).astype(np.float32)
            indices = np.repeat(np.arange(20), 3)
            y = weather.mean(axis=1)[indices, 0] * 100 + rng.normal(size=len(indices))
            np.savez(root / "dataset.npz", weather=weather, group_index=indices,
                     yield_values=y, groups=np.array([f"site-{i}" for i in range(20)]),
                     features=np.array([f"f{i}" for i in range(23)]))
            result = train_model(root / "dataset.npz", root / "models", "linear")
            self.assertEqual(len(result["cross_validation"]), 5)
            self.assertFalse(result["test_evaluated"])
            self.assertNotIn("test", result["validation"])
            self.assertTrue((root / "models" / "linear.pkl").exists())
            self.assertEqual(json.loads((root / "models" / "linear_metrics.json").read_text()), result)

    def test_stratified_folds_keep_site_years_disjoint(self):
        groups = np.repeat(np.arange(20), 5)
        targets = np.tile(np.arange(5, dtype=float), 20)
        seen = set()
        for fit, validation in grouped_folds(targets, groups):
            self.assertFalse(set(groups[fit]) & set(groups[validation]))
            seen.update(groups[validation])
        self.assertEqual(seen, set(groups))

    def test_rejects_wrong_weather_shape(self):
        with self.assertRaisesRegex(ValueError, "Expected weather shape"):
            aggregate_weather(np.zeros((2, 1, 23)))

    def test_mlp_stops_on_grouped_validation_and_restores_best_model(self):
        groups = np.repeat(np.arange(10), 3)
        X = np.repeat(np.arange(10, dtype=float), 3).reshape(-1, 1)
        y = np.zeros(len(groups))
        fit, validate = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42).split(X, y, groups))
        with patch("src.raps_pipeline.train_tabular.MLPRegressor", WorseningRegressor):
            model, info = fit_mlp(X, y, groups, max_epochs=30)
        self.assertFalse(set(groups[fit]) & set(groups[validate]))
        self.assertEqual(info["epochs_completed"], 16)
        self.assertEqual(info["best_epoch"], 1)
        self.assertAlmostEqual(model.steps[0][1].mean_[0], X[fit].mean())
        np.testing.assert_array_equal(model.predict(X), np.zeros(len(groups)))


if __name__ == "__main__":
    unittest.main()
