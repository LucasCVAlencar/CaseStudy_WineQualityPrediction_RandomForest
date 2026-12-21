import argparse
import json
import math
import pickle
from pathlib import Path
from typing import Literal

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import confusion_matrix, mean_absolute_error
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import StandardScaler

from NN_Model import LEARNING_RATE_INIT, create_neural_network


WineType = Literal["red", "white"]
SCORE_COLUMN = "quality"
MIN_QUALITY_SCORE = 3
MAX_QUALITY_SCORE = 9
RUNS = 20
FOLDS = 5
EPOCHS = 100
WINE_TYPE: WineType = "white"  # Change to "white" for the white wine data.


def load_split(
    split_name: str,
    wine_type: WineType,
    round_number: int,
) -> pd.DataFrame:
    """Load one prepared split for a round."""
    split_path = (
        Path(__file__).parent.parent
        / "Random Forest"
        / f"{split_name}_set_{wine_type}_{round_number}.pkl"
    )
    return pd.read_pickle(split_path)


def clip_and_round_quality_predictions(predictions: pd.Series) -> pd.Series:
    """Clip scores to the dataset range and round .5 ties upward."""
    clipped = np.clip(
        predictions.to_numpy(),
        MIN_QUALITY_SCORE,
        MAX_QUALITY_SCORE,
    )
    rounded = np.floor(clipped + 0.5).astype(int)
    return pd.Series(rounded, index=predictions.index)


def calculate_mae(actual: pd.Series, predictions: pd.Series) -> float:
    """Calculate MAE between actual and clipped, rounded predictions."""
    return float(mean_absolute_error(actual, predictions))


def plot_mae_history(
    history: dict[str, list[float]],
    wine_type: WineType,
    round_number: int,
) -> None:
    """Plot train and validation MAE for every epoch."""
    figure, axis = plt.subplots(figsize=(8, 5))
    epochs = range(1, len(history["train"]) + 1)
    axis.plot(epochs, history["train"], label="Train", color="tab:blue")
    axis.plot(
        epochs,
        history["validation"],
        label="Validation",
        color="tab:orange",
    )
    axis.set_title(
        f"Neural Network MAE by epoch - {wine_type} wine - round {round_number}"
    )
    axis.set_xlabel("Epoch")
    axis.set_ylabel("MAE")
    axis.grid(True, alpha=0.3)
    axis.legend()
    figure.tight_layout()

    image_dir = Path(__file__).parent / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    figure.savefig(image_dir / f"nn_mae_{wine_type}_{round_number}.png")
    plt.close(figure)


def plot_mae_envelope(
    histories_by_split: dict[str, list[list[float]]],
    wine_type: WineType,
    runs: int,
    folds: int,
) -> dict[str, dict[str, list[float]]]:
    """Plot the per-epoch min-max MAE envelope across all CV folds."""
    colors = {"train": "tab:blue", "test": "tab:orange"}
    figure, axis = plt.subplots(figsize=(8, 5))
    epochs = range(1, EPOCHS + 1)
    summary = {}

    for split_name, curves in histories_by_split.items():
        if not curves:
            raise ValueError(f"No {split_name} MAE histories were collected.")
        if any(len(curve) != EPOCHS for curve in curves):
            raise ValueError(
                f"Every {split_name} MAE history must contain {EPOCHS} epochs."
            )

        curve_frame = pd.DataFrame(curves)
        minimum = curve_frame.min(axis=0).tolist()
        maximum = curve_frame.max(axis=0).tolist()
        mean = curve_frame.mean(axis=0).tolist()
        color = colors[split_name]
        axis.fill_between(
            epochs,
            minimum,
            maximum,
            color=color,
            alpha=0.2,
            label=f"{split_name.title()} fold range (min-max)",
        )
        axis.plot(
            epochs,
            mean,
            color=color,
            label=f"{split_name.title()} mean",
        )
        summary[split_name] = {
            "minimum": minimum,
            "maximum": maximum,
            "mean": mean,
        }

    axis.set_title(
        f"Neural Network MAE by epoch - {wine_type} wine "
        f"({runs} runs, {folds} folds)"
    )
    axis.set_xlabel("Epoch")
    axis.set_ylabel("MAE")
    axis.grid(True, alpha=0.3)
    axis.legend()
    figure.tight_layout()

    image_dir = Path(__file__).parent / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    figure.savefig(
        image_dir / f"nn_mae_envelope_{wine_type}_{runs}runs_{folds}folds.png",
        dpi=300,
    )
    plt.close(figure)
    return summary


def plot_predictions(
    predictions_by_split: dict[str, tuple[pd.Series, pd.Series]],
    wine_type: WineType,
    round_number: int,
) -> None:
    """Plot actual versus predicted scores for all splits."""
    colors = {
        "Train": "tab:blue",
        "Validation": "tab:orange",
        "Test": "tab:green",
    }
    figure, axis = plt.subplots(figsize=(8, 6))
    all_scores = pd.concat(
        [
            values
            for actual, predicted in predictions_by_split.values()
            for values in (actual, predicted)
        ]
    )
    score_min = math.floor(all_scores.min())
    score_max = math.ceil(all_scores.max())

    for split_name, (actual, predicted) in predictions_by_split.items():
        axis.scatter(
            actual,
            predicted,
            label=split_name,
            color=colors[split_name],
            alpha=0.45,
            edgecolors="none",
        )

    axis.plot(
        [score_min, score_max],
        [score_min, score_max],
        color="black",
        linestyle="--",
        label="Perfect prediction",
    )
    axis.set_title(
        f"Neural Network predictions - {wine_type} wine - round {round_number}"
    )
    axis.set_xlabel("Actual quality score")
    axis.set_ylabel("Predicted quality score")
    axis.set_xticks(range(score_min, score_max + 1))
    axis.set_yticks(range(score_min, score_max + 1))
    axis.grid(True, alpha=0.3)
    axis.legend()
    figure.tight_layout()

    image_dir = Path(__file__).parent / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    figure.savefig(image_dir / f"nn_predictions_{wine_type}_{round_number}.png")
    plt.close(figure)


def train_round(
    wine_type: WineType,
    round_number: int,
) -> dict[str, dict[str, float]]:
    """Train and evaluate one neural network round."""
    train_set = load_split("train", wine_type, round_number)
    validation_set = load_split("val", wine_type, round_number)
    test_set = load_split("test", wine_type, round_number)
    train_features = train_set.drop(columns=[SCORE_COLUMN])
    train_target = train_set[SCORE_COLUMN]

    model = create_neural_network(random_state=round_number)
    history = {"train": [], "validation": []}

    for _ in range(EPOCHS):
        model.partial_fit(train_features, train_target)
        train_predictions = clip_and_round_quality_predictions(
            pd.Series(model.predict(train_features), index=train_target.index)
        )
        validation_features = validation_set.drop(columns=[SCORE_COLUMN])
        validation_target = validation_set[SCORE_COLUMN]
        validation_predictions = clip_and_round_quality_predictions(
            pd.Series(
                model.predict(validation_features),
                index=validation_target.index,
            )
        )
        history["train"].append(calculate_mae(train_target, train_predictions))
        history["validation"].append(
            calculate_mae(validation_target, validation_predictions)
        )

    predictions_by_split = {}
    metrics = {}
    for split_name, data_frame in {
        "Train": train_set,
        "Validation": validation_set,
        "Test": test_set,
    }.items():
        features = data_frame.drop(columns=[SCORE_COLUMN])
        predictions = pd.Series(model.predict(features), index=data_frame.index)
        rounded_predictions = clip_and_round_quality_predictions(predictions)
        actual = data_frame[SCORE_COLUMN]
        predictions_by_split[split_name] = (actual, rounded_predictions)
        metrics[split_name.lower()] = {
            "mae": calculate_mae(actual, rounded_predictions),
            "accuracy": float(rounded_predictions.eq(actual).mean()),
        }
        print(
            f"Round {round_number} - {split_name}: "
            f"MAE={metrics[split_name.lower()]['mae']:.4f}, "
            f"accuracy={metrics[split_name.lower()]['accuracy']:.4f}"
        )

    output_dir = Path(__file__).parent
    with (output_dir / f"nn_model_{wine_type}_{round_number}.pkl").open("wb") as file:
        pickle.dump(model, file)
    with (output_dir / f"nn_metrics_{wine_type}_{round_number}.json").open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(metrics, file, indent=2)

    plot_mae_history(history, wine_type, round_number)
    plot_predictions(predictions_by_split, wine_type, round_number)
    return metrics


def train_repeated_cross_validation(
    wine_type: WineType,
    runs: int,
    folds: int,
) -> dict[str, object]:
    """Train and evaluate the neural network over repeated stratified folds."""
    data_frame = pd.read_pickle(
        Path(__file__).parent.parent / f"clean_{wine_type}_dataset.pkl"
    )
    features = data_frame.drop(columns=[SCORE_COLUMN])
    target = data_frame[SCORE_COLUMN]
    splitter = RepeatedStratifiedKFold(
        n_splits=folds,
        n_repeats=runs,
        random_state=42,
    )

    metric_names = ("mae", "accuracy")
    metrics_by_split = {
        split_name: {metric_name: [] for metric_name in metric_names}
        for split_name in ("train", "test")
    }
    mae_histories_by_split = {"train": [], "test": []}
    score_actual_values = []
    score_predictions = []

    for split_number, (train_indices, test_indices) in enumerate(
        splitter.split(features, target),
        start=1,
    ):
        run_number = (split_number - 1) // folds + 1
        fold_number = (split_number - 1) % folds + 1
        train_features = features.iloc[train_indices]
        test_features = features.iloc[test_indices]
        train_target = target.iloc[train_indices]
        test_target = target.iloc[test_indices]

        scaler = StandardScaler()
        scaled_train_features = scaler.fit_transform(train_features)
        scaled_test_features = scaler.transform(test_features)
        model = create_neural_network(
            random_state=run_number * folds + fold_number
        )
        fold_mae_history = {"train": [], "test": []}
        for _ in range(EPOCHS):
            model.partial_fit(scaled_train_features, train_target)
            for split_name, split_features, split_target in (
                ("train", scaled_train_features, train_target),
                ("test", scaled_test_features, test_target),
            ):
                epoch_predictions = clip_and_round_quality_predictions(
                    pd.Series(
                        model.predict(split_features),
                        index=split_target.index,
                    )
                )
                fold_mae_history[split_name].append(
                    calculate_mae(split_target, epoch_predictions)
                )
        for split_name in ("train", "test"):
            mae_histories_by_split[split_name].append(
                fold_mae_history[split_name]
            )

        train_predictions = clip_and_round_quality_predictions(
            pd.Series(model.predict(scaled_train_features), index=train_target.index)
        )
        test_predictions = clip_and_round_quality_predictions(
            pd.Series(model.predict(scaled_test_features), index=test_target.index)
        )
        for split_name, actual, predictions in (
            ("train", train_target, train_predictions),
            ("test", test_target, test_predictions),
        ):
            metrics_by_split[split_name]["mae"].append(
                calculate_mae(actual, predictions)
            )
            metrics_by_split[split_name]["accuracy"].append(
                float(predictions.eq(actual).mean())
            )
        score_actual_values.extend(test_target.tolist())
        score_predictions.extend(test_predictions.tolist())
        print(
            f"Run {run_number:02d}/{runs}, fold {fold_number}/{folds}: "
            f"train_mae={metrics_by_split['train']['mae'][-1]:.4f}, "
            f"test_mae={metrics_by_split['test']['mae'][-1]:.4f}"
        )

    actual = pd.Series(score_actual_values)
    predictions = pd.Series(score_predictions)
    labels = [
        int(label)
        for label in sorted(set(actual.unique()) | set(predictions.unique()))
    ]
    matrix = confusion_matrix(actual, predictions, labels=labels)
    score_accuracy = {}
    for score in sorted(actual.unique()):
        score_mask = actual == score
        exact_correct = int(predictions[score_mask].eq(score).sum())
        score_accuracy[str(score)] = {
            "total": int(score_mask.sum()),
            "exact_correct": exact_correct,
            "exact_accuracy_percentage": (
                float(exact_correct / score_mask.sum() * 100)
            ),
        }

    summary = {}
    for split_name, split_metrics in metrics_by_split.items():
        mae_run_means = [
            float(pd.Series(split_metrics["mae"][start:start + folds]).mean())
            for start in range(0, len(split_metrics["mae"]), folds)
        ]
        summary[split_name] = {
            "mae_mean": float(pd.Series(mae_run_means).mean()),
            "mae_std": float(pd.Series(mae_run_means).std(ddof=1)),
            "mae_run_means": mae_run_means,
            "accuracy_mean": float(
                pd.Series(split_metrics["accuracy"]).mean()
            ),
        }
    mae_envelope = plot_mae_envelope(
        mae_histories_by_split,
        wine_type,
        runs,
        folds,
    )
    results = {
        "wine_type": wine_type,
        "runs": runs,
        "folds": folds,
        "total_folds": runs * folds,
        "epochs": EPOCHS,
        "learning_rate_init": LEARNING_RATE_INIT,
        "splitter": "RepeatedStratifiedKFold",
        "splitter_random_state": 42,
        "metrics": summary,
        "mae_envelope_by_epoch": mae_envelope,
        "test_accuracy_by_score": score_accuracy,
        "confusion_matrix_labels": labels,
        "confusion_matrix": matrix.tolist(),
    }
    output_path = Path(__file__).parent / (
        f"nn_metrics_{wine_type}_{runs}runs_{folds}folds.json"
    )
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=2)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "wine_type",
        nargs="?",
        choices=("red", "white"),
        default=WINE_TYPE,
    )
    selected_wine_type: WineType = parser.parse_args().wine_type
    results = train_repeated_cross_validation(selected_wine_type, RUNS, FOLDS)
    print("\nAverage metrics across repeated folds:")
    for split_name in ("train", "test"):
        print(
            f"{split_name.title()}: "
            f"MAE={results['metrics'][split_name]['mae_mean']:.4f} +/- "
            f"{results['metrics'][split_name]['mae_std']:.4f}, "
            f"accuracy={results['metrics'][split_name]['accuracy_mean']:.4f}"
        )
