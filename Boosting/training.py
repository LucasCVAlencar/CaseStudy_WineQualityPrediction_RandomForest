import argparse
import json
import pickle
from pathlib import Path
from time import perf_counter
from typing import Literal

import matplotlib
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, mean_absolute_error
from sklearn.model_selection import RepeatedStratifiedKFold

from Boosting_Model import create_boosting_model

matplotlib.use("Agg")
import matplotlib.pyplot as plt


WineType = Literal["red", "white"]
SCORE_COLUMN = "quality"
ROUNDS = 5
RUNS = 20
FOLDS = 5
SPLITTER_RANDOM_STATE = 42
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


def plot_learning_curve(
    train_errors: list[float],
    validation_errors: list[float],
    wine_type: WineType,
    round_number: int,
) -> None:
    """Plot train and validation accuracy as stages are added."""
    stages = range(1, len(train_errors) + 1)
    figure, axis = plt.subplots(figsize=(8, 5))
    axis.plot(stages, train_errors, label="Train", color="tab:blue")
    axis.plot(
        stages,
        validation_errors,
        label="Validation",
        color="tab:orange",
    )
    axis.set_title(
        f"Boosting accuracy by stage - {wine_type} wine - round {round_number}"
    )
    axis.set_xlabel("Number of boosting stages")
    axis.set_ylabel("Accuracy")
    axis.grid(True, alpha=0.3)
    axis.legend()
    figure.tight_layout()

    image_dir = Path(__file__).parent / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    figure.savefig(image_dir / f"boosting_learning_{wine_type}_{round_number}.png")
    plt.close(figure)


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
        f"Boosting accuracy by score - {wine_type} wine - round {round_number}",
        pad=20,
    )
    figure.tight_layout()

    image_dir = Path(__file__).parent / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    figure.savefig(
        image_dir / f"boosting_accuracy_by_score_{wine_type}_{round_number}.png"
    )
    plt.close(figure)


def train_round(
    wine_type: WineType,
    round_number: int,
) -> dict[str, dict[str, float]]:
    """Train and evaluate one Gradient Boosting round."""
    train_set = load_split("train", wine_type, round_number)
    validation_set = load_split("val", wine_type, round_number)
    test_set = load_split("test", wine_type, round_number)
    train_features = train_set.drop(columns=[SCORE_COLUMN])
    train_target = train_set[SCORE_COLUMN]

    model = create_boosting_model(random_state=round_number)
    model.fit(train_features, train_target)

    train_accuracies = []
    validation_accuracies = []
    for train_predictions, validation_predictions in zip(
        model.staged_predict(train_features),
        model.staged_predict(validation_set.drop(columns=[SCORE_COLUMN])),
    ):
        train_accuracies.append(
            accuracy_score(train_target, train_predictions)
        )
        validation_accuracies.append(
            accuracy_score(
                validation_set[SCORE_COLUMN],
                validation_predictions,
            )
        )

    split_data = {
        "Train": train_set,
        "Validation": validation_set,
        "Test": test_set,
    }
    metrics = {}
    predictions_by_split = {}
    for split_name, data_frame in split_data.items():
        features = data_frame.drop(columns=[SCORE_COLUMN])
        target = data_frame[SCORE_COLUMN]
        predictions = pd.Series(model.predict(features), index=data_frame.index)
        score_accuracy = {}
        for score in sorted(target.unique()):
            score_mask = target == score
            score_accuracy[str(score)] = float(
                (predictions[score_mask] == score).mean() * 100
            )
        metrics[split_name.lower()] = {
            "accuracy": float(accuracy_score(target, predictions)),
            "accuracy_by_score_percentage": score_accuracy,
        }
        predictions_by_split[split_name] = (target, predictions)
        print(
            f"Round {round_number} - {split_name}: "
            f"accuracy={metrics[split_name.lower()]['accuracy']:.4f}"
        )

    output_dir = Path(__file__).parent
    with (output_dir / f"boosting_model_{wine_type}_{round_number}.pkl").open(
        "wb"
    ) as file:
        pickle.dump(model, file)
    with (output_dir / f"boosting_metrics_{wine_type}_{round_number}.json").open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(metrics, file, indent=2)

    plot_learning_curve(
        train_accuracies,
        validation_accuracies,
        wine_type,
        round_number,
    )
    plot_accuracy_by_score(predictions_by_split, wine_type, round_number)
    return metrics


def train_repeated_cross_validation(
    wine_type: WineType,
    runs: int = RUNS,
    folds: int = FOLDS,
) -> dict[str, object]:
    """Train and evaluate Gradient Boosting over repeated stratified folds."""
    data_frame = pd.read_pickle(
        Path(__file__).parent.parent / f"clean_{wine_type}_dataset.pkl"
    )
    features = data_frame.drop(columns=[SCORE_COLUMN])
    target = data_frame[SCORE_COLUMN]
    splitter = RepeatedStratifiedKFold(
        n_splits=folds,
        n_repeats=runs,
        random_state=SPLITTER_RANDOM_STATE,
    )
    metrics_by_split = {
        split_name: {"mae": [], "accuracy": [], "tolerance_1": []}
        for split_name in ("train", "test")
    }
    test_actual_values = []
    test_predictions = []

    for split_number, (train_indices, test_indices) in enumerate(
        splitter.split(features, target),
        start=1,
    ):
        run_number = (split_number - 1) // folds + 1
        fold_number = (split_number - 1) % folds + 1
        train_features = features.iloc[train_indices]
        train_target = target.iloc[train_indices]
        test_features = features.iloc[test_indices]
        test_target = target.iloc[test_indices]

        model = create_boosting_model(
            random_state=run_number * folds + fold_number
        )
        model.fit(train_features, train_target)

        for split_name, split_features, split_target in (
            ("train", train_features, train_target),
            ("test", test_features, test_target),
        ):
            predictions = pd.Series(
                model.predict(split_features),
                index=split_target.index,
            )
            metrics_by_split[split_name]["mae"].append(
                float(mean_absolute_error(split_target, predictions))
            )
            metrics_by_split[split_name]["accuracy"].append(
                float(accuracy_score(split_target, predictions))
            )
            metrics_by_split[split_name]["tolerance_1"].append(
                float(predictions.sub(split_target).abs().le(1).mean())
            )
            if split_name == "test":
                test_actual_values.extend(split_target.tolist())
                test_predictions.extend(predictions.tolist())

        print(
            f"{wine_type.title()} run {run_number:02d}/{runs}, "
            f"fold {fold_number}/{folds}: "
            f"test_accuracy="
            f"{metrics_by_split['test']['accuracy'][-1]:.4f}"
        )

    results: dict[str, object] = {
        "wine_type": wine_type,
        "runs": runs,
        "folds": folds,
        "total_folds": runs * folds,
        "splitter": "RepeatedStratifiedKFold",
        "splitter_random_state": SPLITTER_RANDOM_STATE,
    }
    for split_name, split_metrics in metrics_by_split.items():
        fold_maes = split_metrics["mae"]
        run_mae_means = [
            float(pd.Series(fold_maes[start:start + folds]).mean())
            for start in range(0, len(fold_maes), folds)
        ]
        results[split_name] = {
            "mae_mean": float(pd.Series(run_mae_means).mean()),
            "mae_std": float(pd.Series(run_mae_means).std(ddof=1)),
            "mae_run_means": run_mae_means,
            "accuracy_mean": float(
                pd.Series(split_metrics["accuracy"]).mean()
            ),
            "tolerance_1_mean": float(
                pd.Series(split_metrics["tolerance_1"]).mean()
            ),
        }

    actual = pd.Series(test_actual_values)
    predicted = pd.Series(test_predictions)
    labels = [int(label) for label in sorted(
        set(actual.unique()) | set(predicted.unique())
    )]
    matrix = confusion_matrix(actual, predicted, labels=labels)
    score_accuracy = {}
    for score in sorted(actual.unique()):
        score_mask = actual == score
        exact_correct = int(predicted[score_mask].eq(score).sum())
        tolerance_correct = int(
            predicted[score_mask].sub(score).abs().le(1).sum()
        )
        score_accuracy[str(score)] = {
            "total": int(score_mask.sum()),
            "exact_correct": exact_correct,
            "exact_accuracy_percentage": float(
                exact_correct / score_mask.sum() * 100
            ),
            "tolerance_1_correct": tolerance_correct,
            "tolerance_1_accuracy_percentage": float(
                tolerance_correct / score_mask.sum() * 100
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
    results["test_accuracy_by_score"] = score_accuracy
    results["confusion_matrix_labels"] = labels
    results["confusion_matrix"] = matrix.tolist()
    results["test_precision_by_predicted_score_tolerance_1"] = (
        precision_by_predicted_score
    )

    output_path = Path(__file__).parent / (
        f"boosting_metrics_{wine_type}_{runs}runs_{folds}folds.json"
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
        help="Wine dataset to evaluate; defaults to both.",
    )
    selected_wine_type = parser.parse_args().wine_type
    wine_types: tuple[WineType, ...] = (
        (selected_wine_type,)
        if selected_wine_type is not None
        else ("red", "white")
    )

    for wine_type in wine_types:
        training_start = perf_counter()
        results = train_repeated_cross_validation(wine_type)
        print(f"\n{wine_type.title()} wine mean metrics across folds:")
        for split_name in ("train", "test"):
            metrics = results[split_name]
            print(
                f"{split_name.title()}: "
                f"MAE={metrics['mae_mean']:.4f} +/- "
                f"{metrics['mae_std']:.4f}, "
                f"accuracy={metrics['accuracy_mean']:.4f}, "
                f"T1={metrics['tolerance_1_mean']:.4f}"
            )
        print(
            f"Total training and evaluation time: "
            f"{perf_counter() - training_start:.2f} seconds"
        )
