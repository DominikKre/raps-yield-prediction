"""Train one tabular model with site-year-disjoint validation."""

import argparse
import json
import logging
import pickle
from copy import deepcopy
from pathlib import Path

import numpy as np
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


LOGGER = logging.getLogger(__name__)
MODEL_NAMES = ("linear", "random_forest", "mlp")


def split_groups(group_index, seed=42):
    """Split entire site-years into 60/20/20 group partitions."""
    groups = np.unique(group_index)
    if len(groups) < 9:
        raise ValueError("At least nine distinct site-years are required")
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    train_val, test = next(splitter.split(groups, groups=groups))
    inner = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=seed)
    train, val = next(inner.split(groups[train_val], groups=groups[train_val]))
    return groups[train_val[train]], groups[train_val[val]], groups[test]


def aggregate_weather(weather):
    """Aggregate each site's daily weather to 23 mean features."""
    if weather.ndim != 3 or weather.shape[1:] != (365, 23):
        raise ValueError(f"Expected weather shape (site-years, 365, 23), got {weather.shape}")
    if not np.isfinite(weather).all():
        raise ValueError("Weather contains non-finite values")
    return weather.mean(axis=1)


def make_model(name, seed=42):
    if name == "linear":
        estimator = LinearRegression()
    elif name == "random_forest":
        estimator = RandomForestRegressor(
            n_estimators=200, max_depth=20, min_samples_leaf=2,
            n_jobs=1, random_state=seed,
        )
    elif name == "mlp":
        estimator = MLPRegressor(
            hidden_layer_sizes=(256, 128, 64), max_iter=500,
            early_stopping=False, random_state=seed,
        )
    else:
        raise ValueError(f"Unknown model: {name}")
    return make_pipeline(StandardScaler(), estimator)


def metrics(y, predicted):
    return {
        "rmse": float(np.sqrt(mean_squared_error(y, predicted))),
        "mae": float(mean_absolute_error(y, predicted)),
        "r2": float(r2_score(y, predicted)),
    }


def grouped_folds(targets, group_index, seed=42):
    """Stratify continuous training yields into quintiles while keeping groups intact."""
    if len(np.unique(group_index)) < 5:
        raise ValueError("Five-fold cross-validation requires at least five training site-years")
    thresholds = np.unique(np.quantile(targets, [0.2, 0.4, 0.6, 0.8]))
    bins = np.searchsorted(thresholds, targets, side="right")
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    return splitter.split(np.zeros(len(targets)), bins, group_index)


def fit_mlp(X, y, groups, seed=42, max_epochs=500, patience=15):
    if max_epochs < 1 or patience < 1:
        raise ValueError("MLP epochs and patience must be positive")
    if len(np.unique(groups)) < 2:
        raise ValueError("MLP early stopping requires at least two training site-years")
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    fit, validate = next(splitter.split(X, y, groups))
    scaler = StandardScaler().fit(X[fit])
    X_fit, X_validate = scaler.transform(X[fit]), scaler.transform(X[validate])
    estimator = MLPRegressor(
        hidden_layer_sizes=(256, 128, 64), max_iter=500,
        early_stopping=False, random_state=seed,
    )
    best_model, best_loss, best_epoch, stale = None, float("inf"), 0, 0
    for epoch in range(1, max_epochs + 1):
        estimator.partial_fit(X_fit, y[fit])
        loss = float(np.sqrt(mean_squared_error(y[validate], estimator.predict(X_validate))))
        if not np.isfinite(loss):
            raise ValueError("MLP early-stopping validation RMSE is not finite")
        if loss < best_loss:
            best_loss, best_epoch, best_model, stale = loss, epoch, deepcopy(estimator), 0
        else:
            stale += 1
            if stale >= patience:
                break
    LOGGER.info("MLP epochs=%s best_epoch=%s early_stopping_rmse=%s", epoch, best_epoch, best_loss)
    return make_pipeline(scaler, best_model), {
        "epochs_completed": epoch,
        "best_epoch": best_epoch,
        "best_validation_rmse": best_loss,
    }


def train_model(dataset_path, output_dir, name, seed=42, mlp_epochs=500):
    with np.load(dataset_path, allow_pickle=False) as dataset:
        weather = dataset["weather"]
        group_index = dataset["group_index"]
        target = dataset["yield_values"]
        group_names = dataset["groups"]
        features = dataset["features"]
    if len(group_index) != len(target) or len(target) == 0:
        raise ValueError("Group indices and targets must have equal, nonzero lengths")
    if not np.isfinite(target).all() or group_index.min() < 0 or group_index.max() >= len(weather):
        raise ValueError("Invalid group indices or target values")

    group_features = aggregate_weather(weather)
    train_groups, val_groups, test_groups = split_groups(group_index, seed)
    train_mask = np.isin(group_index, train_groups)
    val_mask = np.isin(group_index, val_groups)
    X_train, y_train, train_ids = group_features[group_index[train_mask]], target[train_mask], group_index[train_mask]
    X_val, y_val = group_features[group_index[val_mask]], target[val_mask]
    model = make_model(name, seed)
    folds = []
    fold_training = []
    for number, (fit, validate) in enumerate(grouped_folds(y_train, train_ids, seed), 1):
        if name == "mlp":
            fitted, info = fit_mlp(X_train[fit], y_train[fit], train_ids[fit], seed + number, mlp_epochs)
            fold_training.append(info)
        else:
            fitted = clone(model).fit(X_train[fit], y_train[fit])
        score = metrics(y_train[validate], fitted.predict(X_train[validate]))
        folds.append(score)
        LOGGER.info("%s fold %s: %s", name, number, score)

    if name == "mlp":
        model, final_training = fit_mlp(X_train, y_train, train_ids, seed, mlp_epochs)
    else:
        model.fit(X_train, y_train)
    result = {
        "model": name,
        "seed": seed,
        "validation": metrics(y_val, model.predict(X_val)),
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
    }
    if name == "mlp":
        result["training"] = {"final": final_training, "folds": fold_training}
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / f"{name}.pkl").open("wb") as stream:
        pickle.dump(model, stream)
    with (output_dir / f"{name}_metrics.json").open("w") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--model", required=True, choices=MODEL_NAMES)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mlp-epochs", type=int, default=500)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    train_model(args.dataset, args.output_dir, args.model, args.seed, args.mlp_epochs)


if __name__ == "__main__":
    main()
