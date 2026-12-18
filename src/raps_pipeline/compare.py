"""Select by validation RMSE and evaluate the selected model once on test data."""

import argparse
import json
import math
import pickle
from pathlib import Path

import numpy as np

from src.raps_pipeline.train_tabular import aggregate_weather, metrics, split_groups


SEQUENCE_MODEL_NAMES = ("cnn_simple", "lstm")
MODEL_NAMES = ("linear", "random_forest", "mlp", *SEQUENCE_MODEL_NAMES)


def compare(dataset_path, model_dir, output_dir, seed=42):
    model_dir = Path(model_dir)
    results = {}
    with np.load(dataset_path, allow_pickle=False) as dataset:
        weather = dataset["weather"]
        group_index = dataset["group_index"]
        target = dataset["yield_values"]
        groups = dataset["groups"]
        features = dataset["features"].tolist()
    train_groups, val_groups, test_groups = split_groups(group_index, seed)
    expected_split = {
        "train": groups[train_groups].tolist(),
        "validation": groups[val_groups].tolist(),
        "test": groups[test_groups].tolist(),
    }
    for name in MODEL_NAMES:
        with (model_dir / f"{name}_metrics.json").open() as stream:
            result = json.load(stream)
        if result["model"] != name or result["seed"] != seed or result["split_groups"] != expected_split:
            raise ValueError(f"{name}: incompatible split or seed")
        if (result["features"] != features or len(result["cross_validation"]) != 5
                or result.get("cross_validation_method") != "stratified_group_kfold_yield_quintiles"):
            raise ValueError(f"{name}: incompatible features or cross-validation results")
        score = result["validation"]["rmse"]
        if not math.isfinite(score):
            raise ValueError(f"{name}: non-finite validation RMSE")
        results[name] = result["validation"]

    best = min(MODEL_NAMES, key=lambda name: results[name]["rmse"])
    test_mask = np.isin(group_index, test_groups)
    test_ids, y_test = group_index[test_mask], target[test_mask]
    if best in SEQUENCE_MODEL_NAMES:
        import tensorflow as tf
        from src.raps_pipeline.train_cnn import make_dataset, normalize_weather

        model = tf.keras.models.load_model(model_dir / f"{best}.keras")
        with (model_dir / f"{best}_scalers.pkl").open("rb") as stream:
            scalers = pickle.load(stream)
        normalized = normalize_weather(weather, scalers["weather"])
        predicted = model.predict(make_dataset(normalized, test_ids), verbose=0).reshape(-1, 1)
        predicted = scalers["target"].inverse_transform(predicted).reshape(-1)
    else:
        with (model_dir / f"{best}.pkl").open("rb") as stream:
            model = pickle.load(stream)
        predicted = model.predict(aggregate_weather(weather)[test_ids])
    report = {
        "selection_metric": "validation_rmse",
        "validation": results,
        "selected_model": best,
        "selected_model_test": metrics(y_test, predicted),
        "split_groups": expected_split,
        "features": features,
        "warning": "Uses full-year weather; retrospective comparison, not an in-season forecast.",
    }
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "comparison.json").open("w") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    report = compare(args.dataset, args.model_dir, args.output_dir, args.seed)
    from src.raps_pipeline.tracking import track_models
    track_models(args.model_dir, args.output_dir, report)
    print("MLflow tracking completed")


if __name__ == "__main__":
    main()
