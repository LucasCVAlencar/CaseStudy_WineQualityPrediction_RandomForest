import json
import pickle
from pathlib import Path
from typing import Literal

import matplotlib
import pandas as pd
from sklearn.metrics import accuracy_score

from RF_Model import create_random_forest

matplotlib.use("Agg")
import matplotlib.pyplot as plt


WineType = Literal["red", "white"]
SCORE_COLUMN = "quality"
ROUNDS = 5
WINE_TYPE: WineType = "white"  # Change to "white" for the white wine data.


def load_split(
    split_name: str,
    wine_type: WineType,
    round_number: int,
) -> pd.DataFrame:
    """Load one prepared split for a round."""
    split_path = (
        Path(__file__).parent / f"{split_name}_set_{wine_type}_{round_number}.pkl"
    )
    return pd.read_pickle(split_path)


def evaluate_split(
    model,
    data_frame: pd.DataFrame,
) -> tuple[dict[str, float], pd.Series]:
    """Return classification metrics and predictions for one data split."""
    features = data_frame.drop(columns=[SCORE_COLUMN])
    target = data_frame[SCORE_COLUMN]
    predictions = pd.Series(model.predict(features), index=data_frame.index)
    return (
        {
            "accuracy": accuracy_score(target, predictions),
        },
        predictions,
    )


def plot_accuracy_by_score(
    predictions_by_split: dict[str, tuple[pd.Series, pd.Series]],
    wine_type: WineType,
    round_number: int,
) -> None:
    """Plot the percentage of correct predictions for every actual score."""
    scores = sorted(
        {
            score
            for actual, _ in predictions_by_split.values()
            for score in actual.unique()
        }
    )
    table_values = []
    for score in scores:
        row = [f"Score {score}"]
        for actual, predicted in predictions_by_split.values():
            score_mask = actual == score
            if score_mask.any():
                score_accuracy = (
                    predicted[score_mask] == score
                ).mean() * 100
                row.append(f"{score_accuracy:.1f}% Correct")
            else:
                row.append("N/A")
        table_values.append(row)

    average_row = ["Average"]
    for actual, predicted in predictions_by_split.values():
        average_row.append(
            f"{accuracy_score(actual, predicted) * 100:.1f}% Correct"
        )
    table_values.append(average_row)

    figure, axis = plt.subplots(figsize=(9, max(3, len(scores) * 0.7)))
    axis.axis("off")
    table = axis.table(
        cellText=table_values,
        colLabels=["Score", "Train", "Validation", "Test"],
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.8)
    axis.set_title(
        f"Random Forest accuracy by score - "
        f"{wine_type} wine - round {round_number}",
        pad=20,
    )
    figure.tight_layout()

    image_dir = Path(__file__).parent / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    figure.savefig(
        image_dir / f"rf_accuracy_by_score_{wine_type}_{round_number}.png"
    )
    plt.close(figure)


def train_round(
    wine_type: WineType,
    round_number: int,
) -> dict[str, dict[str, float]]:
    """Train and evaluate one Random Forest round."""
    train_set = load_split("train", wine_type, round_number)
    validation_set = load_split("val", wine_type, round_number)
    test_set = load_split("test", wine_type, round_number)

    model = create_random_forest(random_state=round_number)
    model.fit(
        train_set.drop(columns=[SCORE_COLUMN]),
        train_set[SCORE_COLUMN],
    )

    split_data = {
        "Train": train_set,
        "Validation": validation_set,
        "Test": test_set,
    }
    metrics: dict[str, dict[str, float]] = {}
    predictions_by_split: dict[str, tuple[pd.Series, pd.Series]] = {}

    for split_name, data_frame in split_data.items():
        split_metrics, predictions = evaluate_split(model, data_frame)
        score_accuracy = {}
        for score in sorted(data_frame[SCORE_COLUMN].unique()):
            score_mask = data_frame[SCORE_COLUMN] == score
            score_accuracy[str(score)] = float(
                (predictions[score_mask] == score).mean() * 100
            )
        metrics[split_name.lower()] = {
            **split_metrics,
            "accuracy_by_score_percentage": score_accuracy,
        }
        predictions_by_split[split_name] = (
            data_frame[SCORE_COLUMN],
            predictions,
        )
        print(
            f"Round {round_number} - {split_name}: "
            f"accuracy={split_metrics['accuracy']:.4f}"
        )

    output_dir = Path(__file__).parent
    with (output_dir / f"rf_model_{wine_type}_{round_number}.pkl").open("wb") as file:
        pickle.dump(model, file)
    with (output_dir / f"rf_metrics_{wine_type}_{round_number}.json").open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(metrics, file, indent=2)

    plot_accuracy_by_score(predictions_by_split, wine_type, round_number)
    return metrics


if __name__ == "__main__":
    metrics_by_round = []
    for round_number in range(1, ROUNDS + 1):
        metrics_by_round.append(train_round(WINE_TYPE, round_number))
    print("\nAverage accuracy across rounds:")
    for split_name in ("train", "validation", "test"):
        average_accuracy = sum(
            metrics[split_name]["accuracy"] for metrics in metrics_by_round
        ) / len(metrics_by_round)
        print(
            f"Average {split_name.title()}: "
            f"accuracy={average_accuracy:.4f}"
        )
