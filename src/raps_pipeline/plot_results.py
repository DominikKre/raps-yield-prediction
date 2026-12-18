"""Generate English model-comparison plots for a completed pipeline run."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


MODEL_NAMES = ("linear", "random_forest", "mlp", "cnn_simple", "lstm")
MODEL_LABELS = ("Linear", "Random\nforest", "MLP", "Simple\nCNN", "LSTM")
MODEL_COLORS = ("#4C78A8", "#59A14F", "#F28E2B", "#4D79C6", "#8E4BC6")
MODEL_ARCHITECTURES = {
    "mlp": {
        "layers": "3 hidden layers",
        "architecture": "256 -> 128 -> 64 ReLU neurons",
        "description": "Dense neural network using 23 aggregated weather features.",
    },
    "cnn_simple": {
        "layers": "2 convolutional + 1 dense hidden layer",
        "architecture": "2 Conv1D layers (32, 64 filters), pooling, 128-unit dense layer",
        "description": "Uses the full daily 365 x 23 weather sequence.",
    },
    "lstm": {
        "layers": "1 LSTM + 1 dense output layer",
        "architecture": "LSTM with 64 units, followed by a 1-unit dense output",
        "description": "Recurrent network using the temporal 365 x 23 weather sequence.",
    },
}


def load_results(run_dir):
    run_dir = Path(run_dir)
    with (run_dir / "comparison.json").open() as stream:
        comparison = json.load(stream)
    models = {}
    for name in MODEL_NAMES:
        with (run_dir / "models" / f"{name}_metrics.json").open() as stream:
            models[name] = json.load(stream)
    return comparison, models


def save_metric_plots(comparison, models, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    selected = comparison["selected_model"]
    test = comparison["selected_model_test"]

    specifications = (
        ("rmse", "RMSE", "RMSE (original yield units)", "lower is better"),
        ("mae", "MAE", "MAE (original yield units)", "lower is better"),
        ("r2", "R-squared", "R-squared", "higher is better"),
    )

    for key, title, ylabel, direction in specifications:
        fig, axes = plt.subplots(1, 2, figsize=(16, 7), sharey=False)
        fig.suptitle(f"{title} by model - {direction}", fontsize=22, fontweight="bold")
        validation = [models[name]["validation"][key] for name in MODEL_NAMES]
        cv = [[fold[key] for fold in models[name]["cross_validation"]] for name in MODEL_NAMES]
        x = range(len(MODEL_NAMES))

        axes[0].bar(x, validation, color=MODEL_COLORS, alpha=0.88, edgecolor="none")
        if key in test:
            selected_index = MODEL_NAMES.index(selected)
            axes[0].scatter(
                [selected_index], [test[key]], marker="*", s=280, color="#C51B1B",
                edgecolor="white", linewidth=1.5, zorder=4,
            )
            axes[0].annotate(
                f"Test {test[key]:.1f}", (selected_index, test[key]),
                xytext=(0, 18), textcoords="offset points", ha="center",
                color="#C51B1B", fontsize=11,
            )
        for index, value in enumerate(validation):
            axes[0].text(index, value, f"{value:.1f}", ha="center", va="bottom", fontsize=11)
        axes[0].set_title("Validation and test of the selected model", fontsize=16)
        axes[0].set_ylabel(ylabel, fontsize=12)
        axes[0].set_xticks(list(x), MODEL_LABELS)

        for index, values in enumerate(cv):
            axes[1].scatter(
                [index] * len(values), values, s=72, color=MODEL_COLORS[index],
                alpha=0.9, edgecolor="none",
            )
        axes[1].set_title("Cross-validation: individual folds", fontsize=16)
        axes[1].set_ylabel(ylabel, fontsize=12)
        axes[1].set_xticks(list(x), MODEL_LABELS)

        for axis in axes:
            axis.grid(axis="y", linewidth=0.9, alpha=0.55)
            axis.set_axisbelow(True)
            for spine in ("top", "right"):
                axis.spines[spine].set_visible(False)
        fig.tight_layout()
        fig.savefig(output_dir / f"{key}_english.png", dpi=180, bbox_inches="tight")
        plt.close(fig)


def save_training_plots(models, output_dir):
    sequence_names = ("cnn_simple", "lstm")
    final_epochs = [models[name]["training"]["final"]["epochs_completed"] for name in sequence_names]
    final_best = [models[name]["training"]["final"]["best_epoch"] for name in sequence_names]
    fold_epochs = [len(models[name]["training"]["folds"]) for name in sequence_names]

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("Sequence-model early stopping", fontsize=22, fontweight="bold")
    axes[0].bar(sequence_names, final_epochs, color=("#4D79C6", "#8E4BC6"), alpha=0.88)
    axes[0].set_title("Completed epochs: final model", fontsize=16)
    axes[0].set_ylabel("Epochs")
    axes[0].set_xticks(range(2), ("Simple CNN", "LSTM"))
    for index, value in enumerate(final_epochs):
        axes[0].text(index, value, str(value), ha="center", va="bottom", fontsize=12)

    axes[1].bar(sequence_names, final_best, color=("#4D79C6", "#8E4BC6"), alpha=0.88)
    axes[1].set_title("Best epoch: final model", fontsize=16)
    axes[1].set_ylabel("Epoch")
    axes[1].set_xticks(range(2), ("Simple CNN", "LSTM"))
    for index, value in enumerate(final_best):
        axes[1].text(index, value, str(value), ha="center", va="bottom", fontsize=12)

    for axis in axes:
        axis.grid(axis="y", linewidth=0.9, alpha=0.55)
        axis.set_axisbelow(True)
        for spine in ("top", "right"):
            axis.spines[spine].set_visible(False)
    fig.tight_layout()
    fig.savefig(output_dir / "sequence_training_english.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def write_summary(comparison, models, output_dir):
    rows = []
    for name in MODEL_NAMES:
        result = models[name]
        row = {
            "model": name,
            "validation_rmse": result["validation"]["rmse"],
            "validation_mae": result["validation"]["mae"],
            "validation_r2": result["validation"]["r2"],
        }
        architecture = MODEL_ARCHITECTURES.get(name)
        if architecture:
            row["layers"] = architecture["layers"]
            row["architecture"] = architecture["architecture"]
            row["short_description"] = architecture["description"]
        rows.append(row)
    rows.append({
        "model": f"{comparison['selected_model']} test",
        "validation_rmse": comparison["selected_model_test"]["rmse"],
        "validation_mae": comparison["selected_model_test"]["mae"],
        "validation_r2": comparison["selected_model_test"]["r2"],
    })
    pd.DataFrame(rows).to_csv(output_dir / "model_comparison_english.csv", index=False)

    architecture_rows = [
        {
            "model": name,
            "layers": details["layers"],
            "architecture": details["architecture"],
            "short_description": details["description"],
        }
        for name, details in MODEL_ARCHITECTURES.items()
    ]
    pd.DataFrame(architecture_rows).to_csv(
        output_dir / "model_architectures_english.csv", index=False
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    args = parser.parse_args()
    comparison, models = load_results(args.run_dir)
    output_dir = args.run_dir / "plots_en"
    save_metric_plots(comparison, models, output_dir)
    save_training_plots(models, output_dir)
    write_summary(comparison, models, output_dir)
    print(output_dir)


if __name__ == "__main__":
    main()
