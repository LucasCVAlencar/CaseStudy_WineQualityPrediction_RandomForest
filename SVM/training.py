import json
import math
import pickle
from pathlib import Path
from typing import Literal

import matplotlib
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.neighbors import KNeighborsRegressor
from sklearn.model_selection import RepeatedStratifiedKFold

from SVM_Model import create_svm

matplotlib.use("Agg")
import matplotlib.pyplot as plt


WineType = Literal["red", "white"]
SCORE_COLUMN = "quality"
ROUNDS = 5
RUNS = 20
FOLDS = 5
WINE_TYPE: WineType = "white"  # Change to "red" for the red wine data.
GAMMA_VALUES = (0.001, 0.01, 0.1, 1.0, 10.0)
REPEATED_GAMMA = {"red": 0.1, "white": 0.01}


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


def calculate_epsilon(train_set: pd.DataFrame) -> float:
    """Calculate epsilon from the training error of a 3-nearest-neighbor model."""
    features = train_set.drop(columns=[SCORE_COLUMN])
    target = train_set[SCORE_COLUMN]
    knn = KNeighborsRegressor(n_neighbors=3)
    knn.fit(features, target)
    knn_predictions = knn.predict(features)
    sigma_hat = 1.5 * mean_squared_error(target, knn_predictions) ** 0.5
    return float(sigma_hat / math.sqrt(len(train_set)))


def select_gamma(
    train_set: pd.DataFrame,
    validation_set: pd.DataFrame,
    epsilon: float,
) -> float:
    """Select the gamma with the lowest validation RMSE."""
    train_features = train_set.drop(columns=[SCORE_COLUMN])
    train_target = train_set[SCORE_COLUMN]
    validation_features = validation_set.drop(columns=[SCORE_COLUMN])
    validation_target = validation_set[SCORE_COLUMN]

    candidates = []
    for gamma in GAMMA_VALUES:
        model = create_svm(epsilon=epsilon, gamma=gamma)
        model.fit(train_features, train_target)
        predictions = model.predict(validation_features)
        candidates.append(
            (mean_squared_error(validation_target, predictions), gamma)
        )
    return min(candidates)[1]


def tolerance_accuracy(
    target: pd.Series,
    predictions: pd.Series,
    tolerance: float,
) -> float:
    """Calculate the percentage of predictions within a quality tolerance."""
    return float((predictions.sub(target).abs() <= tolerance).mean())


def plot_accuracy_by_score(
    predictions_by_split: dict[str, tuple[pd.Series, pd.Series]],
    wine_type: WineType,
    round_number: int,
) -> None:
    """Plot rounded-prediction accuracy for every actual score."""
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
                row.append(
                    f"{(predicted[score_mask] == score).mean() * 100:.1f}% Correct"
                )
            else:
                row.append("N/A")
        table_values.append(row)

    table_values.append(
        [
            "Average",
            *[
                f"{tolerance_accuracy(actual, predicted, 0.5) * 100:.1f}% Correct"
                for actual, predicted in predictions_by_split.values()
            ],
        ]
    )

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
        f"SVM accuracy by score - {wine_type} wine - round {round_number}",
        pad=20,
    )
    figure.tight_layout()

    image_dir = Path(__file__).parent / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    figure.savefig(
        image_dir / f"svm_accuracy_by_score_{wine_type}_{round_number}.png"
    )
    plt.close(figure)


def train_round(
    wine_type: WineType,
    round_number: int,
) -> dict[str, dict[str, float]]:
    """Train and evaluate one SVR round."""
    split_data = {
        "Train": load_split("train", wine_type, round_number),
        "Validation": load_split("val", wine_type, round_number),
        "Test": load_split("test", wine_type, round_number),
    }
    train_set = split_data["Train"]
    epsilon = calculate_epsilon(train_set)
    gamma = select_gamma(train_set, split_data["Validation"], epsilon)
    model = create_svm(epsilon=epsilon, gamma=gamma)
    model.fit(
        train_set.drop(columns=[SCORE_COLUMN]),
        train_set[SCORE_COLUMN],
    )

    metrics: dict[str, dict[str, float]] = {}
    predictions_by_split: dict[str, tuple[pd.Series, pd.Series]] = {}
    for split_name, data_frame in split_data.items():
        target = data_frame[SCORE_COLUMN]
        predictions = pd.Series(
            model.predict(data_frame.drop(columns=[SCORE_COLUMN])),
            index=data_frame.index,
        )
        score_accuracy = {}
        for score in sorted(target.unique()):
            score_mask = target == score
            score_accuracy[str(score)] = float(
                tolerance_accuracy(
                    target[score_mask],
                    predictions[score_mask],
                    0.50,
                )
                * 100
            )
        metrics[split_name.lower()] = {
            "rmse": float(mean_squared_error(target, predictions) ** 0.5),
            "mae": float(mean_absolute_error(target, predictions)),
            "accuracy_tolerance_0.5": tolerance_accuracy(
                target,
                predictions,
                0.5,
            ),
            "accuracy_tolerance_1": tolerance_accuracy(
                target,
                predictions,
                1.0,
            ),
            "accuracy_by_score_percentage": score_accuracy,
        }
        predictions_by_split[split_name] = (target, predictions)
        print(
            f"Round {round_number} - {split_name}: "
            f"RMSE={metrics[split_name.lower()]['rmse']:.4f}, "
            f"MAE={metrics[split_name.lower()]['mae']:.4f}, "
            f"accuracy_T=0.5="
            f"{metrics[split_name.lower()]['accuracy_tolerance_0.5']:.4f}, "
            f"accuracy_T=1.0="
            f"{metrics[split_name.lower()]['accuracy_tolerance_1']:.4f}"
        )

    output_dir = Path(__file__).parent
    with (output_dir / f"svm_model_{wine_type}_{round_number}.pkl").open(
        "wb"
    ) as file:
        pickle.dump(model, file)
    with (output_dir / f"svm_metrics_{wine_type}_{round_number}.json").open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(metrics, file, indent=2)

    plot_accuracy_by_score(predictions_by_split, wine_type, round_number)
    return metrics


def train_repeated_cross_validation(
    wine_type: WineType,
    runs: int,
    folds: int,
) -> dict[str, object]:
    """Train and evaluate SVR over repeated stratified folds."""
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
    metrics_by_split = {
        "train": {"rmse": [], "mae": [], "tolerance_0_5": [], "tolerance_1": []},
        "test": {"rmse": [], "mae": [], "tolerance_0_5": [], "tolerance_1": []},
    }
    actual_values = []
    predicted_values = []
    gamma = REPEATED_GAMMA[wine_type]
    epsilon = calculate_epsilon(data_frame)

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
        model = create_svm(epsilon=epsilon, gamma=gamma)
        model.fit(train_features, train_target)

        train_predictions = pd.Series(
            model.predict(train_features),
            index=train_target.index,
        )
        test_predictions = pd.Series(
            model.predict(test_features),
            index=test_target.index,
        )
        for split_name, actual, predictions in (
            ("train", train_target, train_predictions),
            ("test", test_target, test_predictions),
        ):
            metrics_by_split[split_name]["rmse"].append(
                float(mean_squared_error(actual, predictions) ** 0.5)
            )
            metrics_by_split[split_name]["mae"].append(
                float(mean_absolute_error(actual, predictions))
            )
            metrics_by_split[split_name]["tolerance_0_5"].append(
                float((predictions - actual).abs().le(0.5).mean())
            )
            metrics_by_split[split_name]["tolerance_1"].append(
                float((predictions - actual).abs().le(1).mean())
            )
        actual_values.extend(test_target.tolist())
        predicted_values.extend(test_predictions.tolist())
        print(
            f"Run {run_number:02d}/{runs}, fold {fold_number}/{folds}: "
            f"test_T0.5={metrics_by_split['test']['tolerance_0_5'][-1]:.4f}, "
            f"test_T1={metrics_by_split['test']['tolerance_1'][-1]:.4f}"
        )

    actual = pd.Series(actual_values)
    predicted = pd.Series(predicted_values)
    score_accuracy = {}
    for score in sorted(actual.unique()):
        score_mask = actual == score
        score_accuracy[str(score)] = {
            "total": int(score_mask.sum()),
            "tolerance_0_5_percentage": float(
                (predicted[score_mask].sub(score).abs() <= 0.5).mean() * 100
            ),
            "tolerance_1_percentage": float(
                (predicted[score_mask].sub(score).abs() <= 1).mean() * 100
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

    results = {
        "wine_type": wine_type,
        "runs": runs,
        "folds": folds,
        "total_folds": runs * folds,
        "splitter": "RepeatedStratifiedKFold",
        "splitter_random_state": 42,
        "epsilon": epsilon,
        "gamma": gamma,
        "train": {
            "rmse_mean": float(pd.Series(metrics_by_split["train"]["rmse"]).mean()),
            "mae_mean": float(pd.Series(metrics_by_split["train"]["mae"]).mean()),
            "tolerance_0_5_mean": float(
                pd.Series(metrics_by_split["train"]["tolerance_0_5"]).mean()
            ),
            "tolerance_1_mean": float(
                pd.Series(metrics_by_split["train"]["tolerance_1"]).mean()
            ),
        },
        "test": {
            "rmse_mean": float(pd.Series(metrics_by_split["test"]["rmse"]).mean()),
            "mae_mean": float(pd.Series(metrics_by_split["test"]["mae"]).mean()),
            "tolerance_0_5_mean": float(
                pd.Series(metrics_by_split["test"]["tolerance_0_5"]).mean()
            ),
            "tolerance_1_mean": float(
                pd.Series(metrics_by_split["test"]["tolerance_1"]).mean()
            ),
        },
        "test_accuracy_by_score": score_accuracy,
        "test_precision_by_predicted_score_tolerance_1": (
            precision_by_predicted_score
        ),
    }
    output_path = Path(__file__).parent / (
        f"svm_metrics_{wine_type}_{runs}runs_{folds}folds.json"
    )
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=2)
    return results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "wine_type",
        nargs="?",
        choices=("red", "white"),
        default=WINE_TYPE,
    )
    selected_wine_type: WineType = parser.parse_args().wine_type
    results = train_repeated_cross_validation(
        selected_wine_type,
        RUNS,
        FOLDS,
    )
    print("\nAverage SVR metrics across repeated folds:")
    for split_name in ("train", "test"):
        split_results = results[split_name]
        print(
            f"{split_name.title()}: "
            f"RMSE={split_results['rmse_mean']:.4f}, "
            f"MAE={split_results['mae_mean']:.4f}, "
            f"T0.5={split_results['tolerance_0_5_mean']:.4f}, "
            f"T1={split_results['tolerance_1_mean']:.4f}"
        )
