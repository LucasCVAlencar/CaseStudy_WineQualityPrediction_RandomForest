from pathlib import Path
from typing import Literal

import matplotlib.pyplot as plt
import pandas as pd

from feature_labels import feature_label


WineType = Literal["red", "white"]
SCORE_COLUMN = "quality"


def create_boxplots(wine_type: WineType) -> None:
    """Create one boxplot per compound, grouped by quality score."""
    project_dir = Path(__file__).parent
    pickle_path = project_dir / f"clean_{wine_type}_dataset.pkl"
    image_dir = project_dir / "images" / wine_type / "boxplot"
    image_dir.mkdir(parents=True, exist_ok=True)

    data_frame = pd.read_pickle(pickle_path)
    scores = sorted(data_frame[SCORE_COLUMN].unique())
    sample_count_text = "\n".join(
        f"Score {score}: {count} samples"
        for score, count in data_frame[SCORE_COLUMN].value_counts().sort_index().items()
    )

    for compound in data_frame.columns:
        if compound == SCORE_COLUMN:
            continue

        values_by_score = [
            data_frame.loc[data_frame[SCORE_COLUMN] == score, compound]
            for score in scores
        ]
        label = feature_label(compound)
        figure, axis = plt.subplots(figsize=(8, 5))
        axis.boxplot(values_by_score, patch_artist=True)
        axis.set_title(f"{label} by quality score - {wine_type} wine")
        axis.set_xlabel("Quality score")
        axis.set_ylabel(label)
        axis.set_xticks(range(1, len(scores) + 1), labels=[str(score) for score in scores])
        axis.grid(True, axis="y", alpha=0.3)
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

        safe_compound_name = compound.replace(" ", "_")
        image_path = (
            image_dir
            / f"boxplot_{safe_compound_name}_{wine_type}_by_score.png"
        )
        figure.savefig(image_path)
        plt.close(figure)


if __name__ == "__main__":
    wine_type: WineType = "red"  # Change to "white" for the white wine data.
    create_boxplots(wine_type)
