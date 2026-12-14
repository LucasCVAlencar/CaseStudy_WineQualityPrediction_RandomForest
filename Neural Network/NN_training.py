import json
import math
import pickle
from pathlib import Path
from typing import Literal

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import accuracy_score, mean_absolute_error, mean_squared_error

from NN_Model import create_neural_network


WineType = Literal["red", "white"]
SCORE_COLUMN = "quality"
ROUNDS = 5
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


def calculate_rmse(model, data_frame: pd.DataFrame) -> float:
    """Calculate RMSE for one data split."""
    features = data_frame.drop(columns=[SCORE_COLUMN])
    target = data_frame[SCORE_COLUMN]
    predictions = model.predict(features)
    return mean_squared_error(target, predictions) ** 0.5


def calculate_mae(model, data_frame: pd.DataFrame) -> float:
    """Calculate MAE for one data split."""
    features = data_frame.drop(columns=[SCORE_COLUMN])
    target = data_frame[SCORE_COLUMN]
    predictions = model.predict(features)
    return mean_absolute_error(target, predictions)


def plot_rmse_history(
    history: dict[str, list[float]],
    wine_type: WineType,
    round_number: int,
) -> None:
    """Plot train and validation RMSE for every epoch."""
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
        f"Neural Network RMSE by epoch - {wine_type} wine - round {round_number}"
    )
    axis.set_xlabel("Epoch")
    axis.set_ylabel("RMSE")
    axis.grid(True, alpha=0.3)
    axis.legend()
    figure.tight_layout()

    image_dir = Path(__file__).parent / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    figure.savefig(image_dir / f"nn_rmse_{wine_type}_{round_number}.png")
    plt.close(figure)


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
        history["train"].append(calculate_rmse(model, train_set))
        history["validation"].append(calculate_rmse(model, validation_set))

    predictions_by_split = {}
    metrics = {}
    for split_name, data_frame in {
        "Train": train_set,
        "Validation": validation_set,
        "Test": test_set,
    }.items():
        features = data_frame.drop(columns=[SCORE_COLUMN])
        predictions = pd.Series(model.predict(features), index=data_frame.index)
        actual = data_frame[SCORE_COLUMN]
        predictions_by_split[split_name] = (actual, predictions)
        rounded_predictions = predictions.map(
            lambda value: math.floor(value + 0.5)
        )
        metrics[split_name.lower()] = {
            "rmse": calculate_rmse(model, data_frame),
            "mae": calculate_mae(model, data_frame),
            "accuracy_after_rounding": accuracy_score(
                actual,
                rounded_predictions,
            ),
        }
        print(
            f"Round {round_number} - {split_name}: "
            f"RMSE={metrics[split_name.lower()]['rmse']:.4f}, "
            f"MAE={metrics[split_name.lower()]['mae']:.4f}, "
            f"accuracy_after_rounding="
            f"{metrics[split_name.lower()]['accuracy_after_rounding']:.4f}"
        )

    output_dir = Path(__file__).parent
    with (output_dir / f"nn_model_{wine_type}_{round_number}.pkl").open("wb") as file:
        pickle.dump(model, file)
    with (output_dir / f"nn_metrics_{wine_type}_{round_number}.json").open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(metrics, file, indent=2)

    plot_rmse_history(history, wine_type, round_number)
    plot_predictions(predictions_by_split, wine_type, round_number)
    return metrics


if __name__ == "__main__":
    metrics_by_round = []
    for round_number in range(1, ROUNDS + 1):
        metrics_by_round.append(train_round(WINE_TYPE, round_number))
    print("\nAverage RMSE across rounds:")
    for split_name in ("train", "validation", "test"):
        average_rmse = sum(
            metrics[split_name]["rmse"] for metrics in metrics_by_round
        ) / len(metrics_by_round)
        average_mae = sum(
            metrics[split_name]["mae"] for metrics in metrics_by_round
        ) / len(metrics_by_round)
        average_accuracy = sum(
            metrics[split_name]["accuracy_after_rounding"]
            for metrics in metrics_by_round
        ) / len(metrics_by_round)
        print(
            f"Average {split_name.title()}: "
            f"RMSE={average_rmse:.4f}, "
            f"MAE={average_mae:.4f}, "
            f"accuracy_after_rounding={average_accuracy:.4f}"
        )
