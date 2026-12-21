import argparse
import json
import pickle
from time import perf_counter
from pathlib import Path
from typing import Literal

import matplotlib
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    mean_absolute_error,
)
from sklearn.model_selection import RepeatedStratifiedKFold

from RF_Model import create_random_forest

matplotlib.use("Agg")
import matplotlib.pyplot as plt


WineType = Literal["red", "white"]
SCORE_COLUMN = "quality"
RUNS = 20
FOLDS = 5
WINE_TYPE: WineType = "white"  # Change to "white" for the white wine data.
TOL_1 = False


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
    correct_predictions = (
        (predictions - target).abs() <= 1
        if TOL_1
        else predictions == target
    )
    return (
        {
            "accuracy": float(correct_predictions.mean()),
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
                if TOL_1:
                    score_accuracy = (
                        (predicted[score_mask] - score).abs() <= 1
                    ).mean() * 100
                else:
                    score_accuracy = (
                        predicted[score_mask] == score
                    ).mean() * 100
                row.append(f"{score_accuracy:.1f}% Correct")
            else:
                row.append("N/A")
        table_values.append(row)

    average_row = ["Average"]
    for actual, predicted in predictions_by_split.values():
        if TOL_1:
            average_accuracy = ((predicted - actual).abs() <= 1).mean()
        else:
            average_accuracy = accuracy_score(actual, predicted)
        average_row.append(f"{average_accuracy * 100:.1f}% Correct")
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
            if TOL_1:
                score_accuracy[str(score)] = float(
                    ((predictions[score_mask] - score).abs() <= 1).mean()
                    * 100
                )
            else:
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


def print_test_confusion_matrix(
    wine_type: WineType,
    rounds: int,
) -> None:
    """Print the aggregated test confusion matrix and score accuracies."""
    actual_values = []
    predicted_values = []
    output_dir = Path(__file__).parent

    for round_number in range(1, rounds + 1):
        test_set = load_split("test", wine_type, round_number)
        with (
            output_dir / f"rf_model_{wine_type}_{round_number}.pkl"
        ).open("rb") as file:
            model = pickle.load(file)
        actual_values.extend(test_set[SCORE_COLUMN].tolist())
        predicted_values.extend(
            model.predict(test_set.drop(columns=[SCORE_COLUMN])).tolist()
        )

    actual = pd.Series(actual_values)
    predicted = pd.Series(predicted_values)
    labels = [int(label) for label in sorted(
        set(actual.unique()) | set(predicted.unique())
    )]
    matrix = confusion_matrix(actual, predicted, labels=labels)

    print("\nAggregated test confusion matrix:")
    print("Rows = actual score; columns = predicted score")
    print("      " + " ".join(f"{label:>6}" for label in labels))
    for label, row in zip(labels, matrix):
        print(f"{label:>5} " + " ".join(f"{value:>6}" for value in row))

    print("\nAccuracy by actual score:")
    print("Score  Total  Exact correct  Exact (%)  TOL_1 correct  TOL_1 (%)")
    for index, score in enumerate(labels):
        total = matrix[index].sum()
        exact_correct = matrix[index, index]
        tolerance_correct = int(
            ((predicted[actual == score] - score).abs() <= 1).sum()
        )
        exact_accuracy = exact_correct / total * 100
        tolerance_accuracy = tolerance_correct / total * 100
        print(
            f"{score:>5} {total:>6} {exact_correct:>14} "
            f"{exact_accuracy:>10.2f} {tolerance_correct:>14} "
            f"{tolerance_accuracy:>10.2f}"
        )


def train_repeated_cross_validation(
    wine_type: WineType,
    runs: int,
    folds: int,
) -> dict[str, object]:
    """Train and evaluate the Random Forest over repeated stratified folds."""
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

    train_accuracies = []
    test_accuracies = []
    train_tolerance_05_accuracies = []
    test_tolerance_05_accuracies = []
    train_tolerance_1_accuracies = []
    test_tolerance_1_accuracies = []
    train_maes = []
    test_maes = []
    actual_values = []
    predicted_values = []

    for split_number, (train_indices, test_indices) in enumerate(
        splitter.split(features, target),
        start=1,
    ):
        run_number = (split_number - 1) // folds + 1
        fold_number = (split_number - 1) % folds + 1
        model = create_random_forest(
            random_state=run_number * folds + fold_number
        )
        train_features = features.iloc[train_indices]
        train_target = target.iloc[train_indices]
        test_features = features.iloc[test_indices]
        test_target = target.iloc[test_indices]
        model.fit(train_features, train_target)

        train_predictions = pd.Series(
            model.predict(train_features),
            index=train_target.index,
        )
        test_predictions = pd.Series(
            model.predict(test_features),
            index=test_target.index,
        )
        train_accuracies.append(
            float((train_predictions == train_target).mean())
        )
        test_accuracies.append(
            float((test_predictions == test_target).mean())
        )
        train_tolerance_05_accuracies.append(
            float((train_predictions - train_target).abs().le(0.5).mean())
        )
        test_tolerance_05_accuracies.append(
            float((test_predictions - test_target).abs().le(0.5).mean())
        )
        train_tolerance_1_accuracies.append(
            float((train_predictions - train_target).abs().le(1).mean())
        )
        test_tolerance_1_accuracies.append(
            float((test_predictions - test_target).abs().le(1).mean())
        )
        train_maes.append(float(mean_absolute_error(train_target, train_predictions)))
        test_maes.append(float(mean_absolute_error(test_target, test_predictions)))
        actual_values.extend(test_target.tolist())
        predicted_values.extend(test_predictions.tolist())
        print(
            f"Run {run_number:02d}/{runs}, fold {fold_number}/{folds}: "
            f"train_T0.5={train_tolerance_05_accuracies[-1]:.4f}, "
            f"train_T1={train_tolerance_1_accuracies[-1]:.4f}, "
            f"test_T0.5={test_tolerance_05_accuracies[-1]:.4f}, "
            f"test_T1={test_tolerance_1_accuracies[-1]:.4f}"
        )

    actual = pd.Series(actual_values)
    predicted = pd.Series(predicted_values)
    labels = [int(label) for label in sorted(
        set(actual.unique()) | set(predicted.unique())
    )]
    matrix = confusion_matrix(actual, predicted, labels=labels)
    score_accuracy = {}
    for index, score in enumerate(labels):
        score_mask = actual == score
        score_accuracy[str(score)] = {
            "total": int(score_mask.sum()),
            "tolerance_0_5_percentage": float(
                ((predicted[score_mask] - score).abs().le(0.5)).mean() * 100
            ),
            "tolerance_1_percentage": float(
                ((predicted[score_mask] - score).abs().le(1)).mean() * 100
            ),
        }

    predicted_classes = predicted.round().astype(int)
    precision_by_predicted_score = {}
    for score in range(3, 10):
        predicted_mask = predicted_classes == score
        predicted_total = int(predicted_mask.sum())
        tolerance_1_correct = int(
            predicted.sub(actual).abs().le(1)[predicted_mask].sum()
        )
        precision_by_predicted_score[str(score)] = {
            "predicted_total": predicted_total,
            "tolerance_1_correct": tolerance_1_correct,
            "tolerance_1_precision_percentage": (
                float(tolerance_1_correct / predicted_total * 100)
                if predicted_total
                else None
            ),
        }

    train_mae_run_means = [
        float(pd.Series(train_maes[start:start + folds]).mean())
        for start in range(0, len(train_maes), folds)
    ]
    test_mae_run_means = [
        float(pd.Series(test_maes[start:start + folds]).mean())
        for start in range(0, len(test_maes), folds)
    ]

    results = {
        "wine_type": wine_type,
        "runs": runs,
        "folds": folds,
        "total_folds": runs * folds,
        "splitter": "RepeatedStratifiedKFold",
        "splitter_random_state": 42,
        "train": {
            "mae_mean": float(pd.Series(train_mae_run_means).mean()),
            "mae_std": float(pd.Series(train_mae_run_means).std(ddof=1)),
            "mae_run_means": train_mae_run_means,
            "tolerance_0_5_mean": float(
                pd.Series(train_tolerance_05_accuracies).mean()
            ),
            "tolerance_1_mean": float(
                pd.Series(train_tolerance_1_accuracies).mean()
            ),
        },
        "test": {
            "mae_mean": float(pd.Series(test_mae_run_means).mean()),
            "mae_std": float(pd.Series(test_mae_run_means).std(ddof=1)),
            "mae_run_means": test_mae_run_means,
            "tolerance_0_5_mean": float(
                pd.Series(test_tolerance_05_accuracies).mean()
            ),
            "tolerance_1_mean": float(
                pd.Series(test_tolerance_1_accuracies).mean()
            ),
        },
        "confusion_matrix_labels": labels,
        "confusion_matrix": matrix.tolist(),
        "test_accuracy_by_score": score_accuracy,
        "test_precision_by_predicted_score_tolerance_1": (
            precision_by_predicted_score
        ),
    }
    output_path = Path(__file__).parent / (
        f"rf_metrics_{wine_type}_{runs}runs_{folds}folds.json"
    )
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=2)
    return results


if __name__ == "__main__":
    training_start = perf_counter()
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "wine_type",
        nargs="?",
        choices=("red", "white"),
        default=WINE_TYPE,
    )
    selected_wine_type: WineType = parser.parse_args().wine_type
    results = train_repeated_cross_validation(selected_wine_type, RUNS, FOLDS)
    print("\nAverage accuracy across repeated folds:")
    print(
        f"Train: T0.5={results['train']['tolerance_0_5_mean']:.4f}, "
        f"T1={results['train']['tolerance_1_mean']:.4f}"
    )
    print(
        f"Test: T0.5={results['test']['tolerance_0_5_mean']:.4f}, "
        f"T1={results['test']['tolerance_1_mean']:.4f}"
    )
    print(
        f"\nTotal training and evaluation time: "
        f"{perf_counter() - training_start:.2f} seconds"
    )
