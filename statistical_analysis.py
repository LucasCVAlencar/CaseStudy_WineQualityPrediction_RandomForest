from pathlib import Path
from typing import Literal

import pandas as pd

from feature_labels import feature_label


WineType = Literal["red", "white"]


def print_statistical_summary(wine_type: WineType) -> None:
    """Print minimum, maximum, mean, and median for each dataset attribute."""
    project_dir = Path(__file__).parent
    pickle_path = project_dir / f"clean_{wine_type}_dataset.pkl"
    data_frame = pd.read_pickle(pickle_path)

    summary = data_frame.agg(["min", "max", "mean", "median"]).T
    summary.index = [feature_label(attribute) for attribute in summary.index]
    summary.index.name = "Attribute (units)"

    print(f"Statistical summary - {wine_type} wine")
    print(summary.to_string(float_format=lambda value: f"{value:.4f}"))


if __name__ == "__main__":
    wine_type: WineType = "red"  # Change to "white" for the white wine data.
    print_statistical_summary(wine_type)
