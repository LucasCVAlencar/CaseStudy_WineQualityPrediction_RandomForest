from pathlib import Path
from typing import Literal

import matplotlib.pyplot as plt
import pandas as pd

from feature_labels import feature_label


WineType = Literal["red", "white"]
SCORE_COLUMN = "quality"


def create_median_plots(wine_type: WineType) -> None:
    """Plot each component's median for every quality score."""
    project_dir = Path(__file__).parent
    pickle_path = project_dir / f"clean_{wine_type}_dataset.pkl"
    image_dir = project_dir / "images" / wine_type / "median_vs_score"
    image_dir.mkdir(parents=True, exist_ok=True)

    data_frame = pd.read_pickle(pickle_path)
    median_by_score = data_frame.groupby(SCORE_COLUMN).median(numeric_only=True)
    sample_count_by_score = data_frame[SCORE_COLUMN].value_counts().sort_index()
    sample_count_text = "\n".join(
        f"Score {score}: {count} samples"
        for score, count in sample_count_by_score.items()
    )

    for component in median_by_score.columns:
        figure, axis = plt.subplots(figsize=(8, 5))
        main_scores = median_by_score.loc[
            median_by_score.index.isin([4, 5, 6, 7])
        ]
        extreme_scores = median_by_score.loc[
            ~median_by_score.index.isin([4, 5, 6, 7])
        ]

        axis.plot(
            main_scores.index,
            main_scores[component],
            marker="o",
        )
        axis.plot(
            extreme_scores.index,
            extreme_scores[component],
            marker="o",
            linestyle="None",
        )
        label = feature_label(component)
        axis.set_title(f"Median {label} by quality score - {wine_type} wine")
        axis.set_xlabel("Quality score")
        axis.set_ylabel(f"Median {label}")
        axis.set_xticks(median_by_score.index)
        axis.grid(True, alpha=0.3)
        figure.text(
            0.02,
            0.02,
            sample_count_text,
            ha="left",
            va="bottom",
            fontsize=9,
            bbox={
                "boxstyle": "round",
                "facecolor": "white",
                "edgecolor": "gray",
                "alpha": 0.85,
            },
        )
        figure.tight_layout(rect=(0, 0.18, 1, 1))

        safe_component_name = component.replace(" ", "_")
        image_path = (
            image_dir
            / f"median_{safe_component_name}_{wine_type}_vs_score.png"
        )
        figure.savefig(image_path)
        plt.close(figure)


if __name__ == "__main__":
    wine_type: WineType = "red"  # Change to "white" for the white wine data.
    create_median_plots(wine_type)
