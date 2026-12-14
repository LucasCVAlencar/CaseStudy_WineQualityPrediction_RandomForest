from pathlib import Path
from typing import Literal

import matplotlib.pyplot as plt
import pandas as pd

from feature_labels import feature_label


WineType = Literal["red", "white"]


def create_histograms(wine_type: WineType, bins: int) -> None:
    """Create and save one histogram for each dataset column."""
    project_dir = Path(__file__).parent
    pickle_path = project_dir / f"clean_{wine_type}_dataset.pkl"
    image_dir = project_dir / "images" / wine_type / "histogram"
    image_dir.mkdir(parents=True, exist_ok=True)
    data_frame = pd.read_pickle(pickle_path)

    for compound in data_frame.columns:
        plt.figure()
        data_frame[compound].hist(bins=bins)
        label = feature_label(compound)
        plt.title(f"{label} - {wine_type} wine")
        plt.xlabel(label)
        plt.ylabel("Frequency")
        plt.tight_layout()

        safe_compound_name = compound.replace(" ", "_")
        image_path = image_dir / f"{safe_compound_name}_{wine_type}_histogram.png"
        plt.savefig(image_path)
        plt.close()


if __name__ == "__main__":
    wine_type: WineType = "red"  # Change to "white" for the white wine data.
    bins = 80  # Adjust the number of histogram intervals here.
    create_histograms(wine_type, bins)
