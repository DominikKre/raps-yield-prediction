"""Train sequence models with site-year-disjoint cross-validation."""

import argparse
import json
import logging
import pickle
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.preprocessing import StandardScaler

from src.raps_pipeline.train_tabular import aggregate_weather, grouped_folds, metrics, split_groups


LOGGER = logging.getLogger(__name__)
MODEL_NAMES = ("cnn_simple", "lstm")


def build_model(name, seed=42):
    tf.keras.utils.set_random_seed(seed)
    if name == "cnn_simple":
        filters = (32, 64)
        dense = (128,)
    elif name == "lstm":
        model = tf.keras.Sequential([
            tf.keras.layers.Input(shape=(365, 23)),
            tf.keras.layers.LSTM(64),
            tf.keras.layers.Dense(1),
        ])
        model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001), loss="mse")
        return model
    else:
        raise ValueError(f"Unknown sequence model: {name}")
    model = tf.keras.Sequential([tf.keras.layers.Input(shape=(365, 23))])
    for count in filters:
        model.add(tf.keras.layers.Conv1D(count, 3, padding="same", activation="relu"))
        model.add(tf.keras.layers.MaxPooling1D(2))
    model.add(tf.keras.layers.GlobalAveragePooling1D())
    for size in dense:
        model.add(tf.keras.layers.Dense(size, activation="relu"))
        model.add(tf.keras.layers.Dropout(0.3))
    model.add(tf.keras.layers.Dense(1))
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001), loss="mse")
    return model


def fit_scalers(weather, group_index, targets):
    """Fit preprocessing exclusively on training site-years and training yields."""
    groups = np.unique(group_index)
    weather_scaler = StandardScaler().fit(weather[groups].reshape(-1, 23))
    target_scaler = StandardScaler().fit(targets.reshape(-1, 1))
    return weather_scaler, target_scaler


def normalize_weather(weather, scaler):
    return scaler.transform(weather.reshape(-1, 23)).reshape(weather.shape).astype(np.float32)


def make_dataset(weather, group_index, targets=None, *, batch_size=64, shuffle=False, seed=42):
    """Keep the 365x23 tensor once per site-year, not once per sample."""
    weather_tensor = tf.convert_to_tensor(weather, dtype=tf.float32)
    ids = np.asarray(group_index, dtype=np.int32)
    if targets is None:
        dataset = tf.data.Dataset.from_tensor_slices(ids)
        dataset = dataset.map(lambda index: tf.gather(weather_tensor, index))
    else:
        dataset = tf.data.Dataset.from_tensor_slices((ids, np.asarray(targets, dtype=np.float32)))
        if shuffle:
            dataset = dataset.shuffle(min(len(ids), 8192), seed=seed, reshuffle_each_iteration=True)
        dataset = dataset.map(lambda index, y: (tf.gather(weather_tensor, index), y))
    return dataset.batch(batch_size)


def fit_one(weather, group_index, targets, fit_indices, val_indices, name, seed, epochs, batch_size):
    tf.keras.backend.clear_session()
    fit_groups = group_index[fit_indices]
    weather_scaler, target_scaler = fit_scalers(weather, fit_groups, targets[fit_indices])
    transformed = normalize_weather(weather, weather_scaler)
    fit_y = target_scaler.transform(targets[fit_indices].reshape(-1, 1)).reshape(-1)
    val_y = target_scaler.transform(targets[val_indices].reshape(-1, 1)).reshape(-1)
    fit_ds = make_dataset(transformed, fit_groups, fit_y,
                          batch_size=batch_size, shuffle=True, seed=seed)
    val_ds = make_dataset(transformed, group_index[val_indices], val_y,
                          batch_size=batch_size)
    model = build_model(name, seed)
    history = model.fit(
        fit_ds, validation_data=val_ds, epochs=epochs, verbose=2, shuffle=False,
        callbacks=[tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True)],
    )
    predicted = model.predict(val_ds, verbose=0).reshape(-1, 1)
    actual_scale = target_scaler.inverse_transform(predicted).reshape(-1)
    losses = np.asarray(history.history["val_loss"], dtype=float)
    if not np.isfinite(losses).all():
        raise ValueError(f"{name}: non-finite early-stopping validation loss")
    training = {
        "epochs_completed": len(losses),
        "best_epoch": int(np.argmin(losses)) + 1,
        "best_validation_loss": float(losses.min()),
    }
    LOGGER.info("%s epochs=%s best_epoch=%s best_val_loss=%s",
                name, training["epochs_completed"], training["best_epoch"], training["best_validation_loss"])
    return model, weather_scaler, target_scaler, metrics(targets[val_indices], actual_scale), training


def train_model(dataset_path, output_dir, name, seed=42, epochs=100, batch_size=64):
    if name not in MODEL_NAMES or epochs < 1 or batch_size < 1:
        raise ValueError("Invalid model, epoch count, or batch size")
    with np.load(dataset_path, allow_pickle=False) as dataset:
        weather = dataset["weather"]
        group_index = dataset["group_index"]
        target = dataset["yield_values"]
        group_names = dataset["groups"]
        features = dataset["features"]
    aggregate_weather(weather)
    if len(group_index) != len(target) or len(target) == 0:
        raise ValueError("Group indices and targets must have equal, nonzero lengths")
    if not np.isfinite(target).all() or group_index.min() < 0 or group_index.max() >= len(weather):
        raise ValueError("Invalid group indices or target values")

    train_groups, val_groups, test_groups = split_groups(group_index, seed)
    train_indices = np.flatnonzero(np.isin(group_index, train_groups))
    val_indices = np.flatnonzero(np.isin(group_index, val_groups))
    folds = []
    fold_training = []
    for number, (fit, validate) in enumerate(
        grouped_folds(target[train_indices], group_index[train_indices], seed), 1
    ):
        model, _, _, scores, training = fit_one(
            weather, group_index, target, train_indices[fit], train_indices[validate],
            name, seed + number, epochs, batch_size,
        )
        folds.append(scores)
        fold_training.append(training)
        LOGGER.info("%s fold %s: %s", name, number, scores)
        del model
    model, weather_scaler, target_scaler, val_metrics, final_training = fit_one(
        weather, group_index, target, train_indices, val_indices,
        name, seed, epochs, batch_size,
    )
    result = {
        "model": name,
        "seed": seed,
        "validation": val_metrics,
        "cross_validation": folds,
        "cross_validation_method": "stratified_group_kfold_yield_quintiles",
        "split_groups": {
            "train": group_names[train_groups].tolist(),
            "validation": group_names[val_groups].tolist(),
            "test": group_names[test_groups].tolist(),
        },
        "features": features.tolist(),
        "weather_window": "full calendar year",
        "test_evaluated": False,
        "training": {"final": final_training, "folds": fold_training},
    }
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save(output_dir / f"{name}.keras")
    with (output_dir / f"{name}_scalers.pkl").open("wb") as stream:
        pickle.dump({"weather": weather_scaler, "target": target_scaler}, stream)
    with (output_dir / f"{name}_metrics.json").open("w") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--model", required=True, choices=MODEL_NAMES)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    train_model(args.dataset, args.output_dir, args.model, args.seed, args.epochs, args.batch_size)


if __name__ == "__main__":
    main()
