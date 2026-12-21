from pathlib import Path
from typing import Literal

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from read_wine_csv import clean_wine_data, read_raw_wine_data


WineType = Literal["red", "white"]
SCORE_COLUMN = "quality"
WINE_TYPES: tuple[WineType, ...] = ("red", "white")


def plot_score_distribution(
    data_frame: pd.DataFrame,
    wine_type: WineType,
    image_dir: Path,
    stage: Literal["raw", "cleaned"],
) -> None:
    """Save a quality-score histogram for a raw or cleaned wine dataset."""
    score_counts = data_frame[SCORE_COLUMN].value_counts().sort_index()
    color = "tab:red" if wine_type == "red" else "tab:blue"
    stage_label = "before cleaning" if stage == "raw" else "after cleaning"
    image_suffix = "_raw" if stage == "raw" else ""
    figure, axis = plt.subplots(figsize=(7, 5))
    bars = axis.bar(
        score_counts.index.astype(str),
        score_counts.values,
        color=color,
    )
    axis.set_title(f"Quality score distribution {stage_label} - {wine_type} wine")
    axis.set_xlabel("Quality score")
    axis.set_ylabel("Number of samples")
    axis.grid(True, axis="y", alpha=0.3)
    axis.bar_label(bars, padding=3)
    figure.tight_layout()
    figure.savefig(
        image_dir / f"score_distribution_{wine_type}{image_suffix}.png"
    )
    plt.close(figure)


def prepare_datasets() -> None:
    """Clean both datasets, save them, plot distributions, and report statistics."""
    project_dir = Path(__file__).parent
    image_dir = project_dir / "Random Forest" / "images"
    image_dir.mkdir(parents=True, exist_ok=True)

    totals = {"raw_rows": 0, "duplicates": 0, "cleaned_rows": 0}
    cleaned_datasets: dict[WineType, pd.DataFrame] = {}
    print(
        f"{'Dataset':<12} {'Raw rows':>10} {'Duplicates':>12} "
        f"{'Duplicate %':>13} {'Cleaned rows':>14}"
    )

    for wine_type in WINE_TYPES:
        raw_data = read_raw_wine_data(wine_type)
        data_frame, raw_rows, duplicates = clean_wine_data(raw_data)
        cleaned_rows = len(data_frame)
        duplicate_percentage = duplicates / raw_rows * 100

        data_frame.to_pickle(project_dir / f"clean_{wine_type}_dataset.pkl")
        cleaned_datasets[wine_type] = data_frame
        plot_score_distribution(raw_data, wine_type, image_dir, "raw")
        plot_score_distribution(data_frame, wine_type, image_dir, "cleaned")

        print(
            f"{wine_type.title() + ' wine':<12} {raw_rows:>10} "
            f"{duplicates:>12} {duplicate_percentage:>12.2f}% "
            f"{cleaned_rows:>14}"
        )
        totals["raw_rows"] += raw_rows
        totals["duplicates"] += duplicates
        totals["cleaned_rows"] += cleaned_rows

    total_duplicate_percentage = (
        totals["duplicates"] / totals["raw_rows"] * 100
    )
    print(
        f"{'Total':<12} {totals['raw_rows']:>10} "
        f"{totals['duplicates']:>12} {total_duplicate_percentage:>12.2f}% "
        f"{totals['cleaned_rows']:>14}"
    )
    print(f"Saved cleaned datasets and histograms under {project_dir}")
    print("\nQuality-score statistics after cleaning")
    for wine_type, data_frame in cleaned_datasets.items():
        scores = data_frame[SCORE_COLUMN]
        modes = ", ".join(str(int(score)) for score in scores.mode())
        print(
            f"{wine_type.title()} wine: N={len(scores)}, "
            f"mean={scores.mean():.2f}, median={scores.median():.0f}, "
            f"mode={modes}"
        )

    red_scores = cleaned_datasets["red"][SCORE_COLUMN]
    white_scores = cleaned_datasets["white"][SCORE_COLUMN]
    red_counts = red_scores.value_counts()
    white_counts = white_scores.value_counts()
    print("\nQuality-score proportions after cleaning (N_score/N)")
    print(f"{'Score':>5} {'Red':>20} {'White':>20}")
    for score in range(3, 10):
        red_count = int(red_counts.get(score, 0))
        white_count = int(white_counts.get(score, 0))
        print(
            f"{score:>5} "
            f"{red_count}/{len(red_scores)}="
            f"{red_count / len(red_scores) * 100:>6.2f}% "
            f"{white_count}/{len(white_scores)}="
            f"{white_count / len(white_scores) * 100:>6.2f}%"
        )


if __name__ == "__main__":
    prepare_datasets()
