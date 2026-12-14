import json
from pathlib import Path
from typing import Literal

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt


WineType = Literal["red", "white"]
SCORE_COLUMN = "quality"
TRAIN_PERCENTAGE = 70
VALIDATION_PERCENTAGE = 15
TEST_PERCENTAGE = 15
ROUNDS = 5
WINE_TYPE: WineType = "red"  # Change to "white" for the white wine data.
NORMALIZATION = True
EXCLUDE_TAILS_3_AND_8 = False
INCLUDED_SCORES = [4, 5, 6, 7,8]


def split_data(
    data_frame: pd.DataFrame,
    train_percentage: float,
    validation_percentage: float,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Shuffle and split a dataset into train, validation, and test sets."""
    shuffled_data = data_frame.sample(frac=1, random_state=seed).reset_index(drop=True)
    train_end = round(len(shuffled_data) * train_percentage / 100)
    validation_end = train_end + round(
        len(shuffled_data) * validation_percentage / 100
    )

    return (
        shuffled_data.iloc[:train_end].copy(),
        shuffled_data.iloc[train_end:validation_end].copy(),
        shuffled_data.iloc[validation_end:].copy(),
    )


def normalize_with_training_data(
    train_set: pd.DataFrame,
    validation_set: pd.DataFrame,
    test_set: pd.DataFrame,
) -> dict[str, dict[str, float]]:
    """Apply training-set z-score values to all three data splits."""
    feature_columns = [
        column for column in train_set.columns if column != SCORE_COLUMN
    ]
    means = train_set[feature_columns].mean()
    standard_deviations = train_set[feature_columns].std(ddof=0)

    constant_features = standard_deviations[standard_deviations == 0].index.tolist()
    if constant_features:
        raise ValueError(
            "Cannot apply z-score normalization to constant features: "
            + ", ".join(constant_features)
        )

    for data_set in (train_set, validation_set, test_set):
        data_set[feature_columns] = (
            data_set[feature_columns] - means
        ) / standard_deviations

    return {
        "mean": {column: float(means[column]) for column in feature_columns},
        "standard_deviation": {
            column: float(standard_deviations[column]) for column in feature_columns
        },
    }


def plot_score_distribution(
    data_frame: pd.DataFrame,
    wine_type: WineType,
) -> None:
    """Plot the number of samples for each quality score."""
    score_counts = data_frame[SCORE_COLUMN].value_counts().sort_index()
    figure, axis = plt.subplots(figsize=(7, 5))
    bars = axis.bar(
        score_counts.index.astype(str),
        score_counts.values,
        color="tab:blue",
    )
    axis.set_title(f"Number of samples by quality score - {wine_type} wine")
    axis.set_xlabel("Quality score")
    axis.set_ylabel("Number of samples")
    axis.grid(True, axis="y", alpha=0.3)
    axis.bar_label(bars, padding=3)
    figure.tight_layout()

    image_dir = Path(__file__).parent / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    figure.savefig(image_dir / f"score_distribution_{wine_type}.png")
    plt.close(figure)


def prepare_data(wine_type: WineType) -> None:
    """Create shuffled, normalized train/validation/test data for each round."""
    project_dir = Path(__file__).parent.parent
    pickle_path = project_dir / f"clean_{wine_type}_dataset.pkl"
    output_dir = Path(__file__).parent
    data_frame = pd.read_pickle(pickle_path)
    if EXCLUDE_TAILS_3_AND_8:
        data_frame = data_frame[
            data_frame[SCORE_COLUMN].isin(INCLUDED_SCORES)
        ].copy()
    plot_score_distribution(data_frame, wine_type)

    for round_number in range(1, ROUNDS + 1):
        train_set, validation_set, test_set = split_data(
            data_frame,
            TRAIN_PERCENTAGE,
            VALIDATION_PERCENTAGE,
            seed=round_number,
        )
        if NORMALIZATION:
            normalization = {
                "method": "z-score",
                "fit_on": "train_set",
                "values": normalize_with_training_data(
                    train_set,
                    validation_set,
                    test_set,
                ),
            }
        else:
            normalization = {
                "method": "none",
                "fit_on": None,
                "values": {},
            }

        train_set.to_pickle(output_dir / f"train_set_{wine_type}_{round_number}.pkl")
        validation_set.to_pickle(
            output_dir / f"val_set_{wine_type}_{round_number}.pkl"
        )
        test_set.to_pickle(output_dir / f"test_set_{wine_type}_{round_number}.pkl")

        metadata = {
            "wine_type": wine_type,
            "round": round_number,
            "exclude_tails_3_and_8": EXCLUDE_TAILS_3_AND_8,
            "included_scores": (
                INCLUDED_SCORES if EXCLUDE_TAILS_3_AND_8 else None
            ),
            "split_percentages": {
                "train": TRAIN_PERCENTAGE,
                "validation": VALIDATION_PERCENTAGE,
                "test": TEST_PERCENTAGE,
            },
            "row_counts": {
                "train": len(train_set),
                "validation": len(validation_set),
                "test": len(test_set),
            },
            "normalization": normalization,
        }
        with (
            output_dir / f"normalization_values_{wine_type}_{round_number}.json"
        ).open(
            "w",
            encoding="utf-8",
        ) as json_file:
            json.dump(metadata, json_file, indent=2)

        print(
            f"Round {round_number}: "
            f"train={len(train_set)}, "
            f"validation={len(validation_set)}, "
            f"test={len(test_set)}"
        )


if __name__ == "__main__":
    prepare_data(WINE_TYPE)
