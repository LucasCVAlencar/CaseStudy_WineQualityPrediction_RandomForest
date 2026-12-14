from pathlib import Path
from typing import Literal

import matplotlib.pyplot as plt
import pandas as pd


WineType = Literal["red", "white"]


def save_heatmap(
    matrix: pd.DataFrame,
    title: str,
    image_path: Path,
    use_colors: bool = True,
) -> None:
    """Save a DataFrame matrix as a heatmap image."""
    figure_size = max(8, len(matrix.columns) * 0.8)
    figure, axis = plt.subplots(figsize=(figure_size, figure_size))
    if use_colors:
        heatmap = axis.imshow(matrix, cmap="coolwarm", aspect="auto")
        figure.colorbar(heatmap, ax=axis)
    else:
        axis.set_facecolor("white")
        axis.set_xlim(-0.5, len(matrix.columns) - 0.5)
        axis.set_ylim(len(matrix.index) - 0.5, -0.5)
        axis.set_xticks(
            [index - 0.5 for index in range(len(matrix.columns) + 1)],
            minor=True,
        )
        axis.set_yticks(
            [index - 0.5 for index in range(len(matrix.index) + 1)],
            minor=True,
        )
        axis.grid(which="minor", color="black", linewidth=0.5)
        axis.tick_params(which="minor", bottom=False, left=False)

    axis.set_xticks(range(len(matrix.columns)), labels=matrix.columns, rotation=90)
    axis.set_yticks(range(len(matrix.index)), labels=matrix.index)
    axis.set_title(title)

    for row_index in range(len(matrix.index)):
        for column_index in range(len(matrix.columns)):
            value = matrix.iloc[row_index, column_index]
            axis.text(
                column_index,
                row_index,
                f"{value:.2f}",
                ha="center",
                va="center",
                color="black",
                fontsize=8,
            )

    figure.tight_layout()
    figure.savefig(image_path)
    plt.close(figure)


def analyze_wine_data(wine_type: WineType) -> None:
    """Calculate and save correlation and covariance heatmaps."""
    project_dir = Path(__file__).parent
    pickle_path = project_dir / f"clean_{wine_type}_dataset.pkl"
    image_dir = project_dir / "images" / wine_type / "analysis"
    image_dir.mkdir(parents=True, exist_ok=True)

    data_frame = pd.read_pickle(pickle_path)
    correlation_matrix = data_frame.corr()
    covariance_matrix = data_frame.cov()

    print("Correlation matrix:")
    print(correlation_matrix)
    print("\nCovariance matrix:")
    print(covariance_matrix)

    save_heatmap(
        correlation_matrix,
        f"Correlation matrix - {wine_type} wine",
        image_dir / f"correlation_matrix_{wine_type}.png",
    )
    save_heatmap(
        covariance_matrix,
        f"Covariance matrix - {wine_type} wine",
        image_dir / f"covariance_matrix_{wine_type}.png",
        use_colors=False,
    )


if __name__ == "__main__":
    wine_type: WineType = "white"  # Change to "white" for the white wine data.
    analyze_wine_data(wine_type)
