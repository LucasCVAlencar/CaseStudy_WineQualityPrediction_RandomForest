from pathlib import Path
from typing import Literal

import pandas as pd


WineType = Literal["red", "white"]


def read_raw_wine_data(wine_type: WineType) -> pd.DataFrame:
    """Read the selected wine dataset without applying any cleaning."""
    csv_files: dict[WineType, str] = {
        "red": "winequality-red.csv",
        "white": "winequality-white.csv",
    }
    csv_path = Path(__file__).parent / csv_files[wine_type]
    return pd.read_csv(csv_path, sep=";")


def clean_wine_data(
    data_frame: pd.DataFrame,
) -> tuple[pd.DataFrame, int, int]:
    """Return the cleaned dataset, raw row count, and duplicate row count."""
    rows_raw = len(data_frame)
    data_frame = data_frame.drop_duplicates()
    duplicates = rows_raw - len(data_frame)
    data_frame = data_frame.dropna()
    return data_frame, rows_raw, duplicates


def load_wine_data(wine_type: WineType) -> pd.DataFrame:
    """Read, clean, and return the selected wine dataset."""
    raw_data = read_raw_wine_data(wine_type)
    data_frame, rows_raw, duplicates = clean_wine_data(raw_data)
    duplicate_percentage = duplicates / rows_raw * 100

    print(f"Rows raw: {rows_raw}")
    print(
        f"Duplicates: {duplicates} "
        f"({duplicate_percentage:.2f}% of raw rows)"
    )
    print(f"Rows after cleaning: {len(data_frame)}")
    return data_frame


if __name__ == "__main__":
    wine_type: WineType = "white"  # Change to "white" to load the white wine data.
    wine_data = load_wine_data(wine_type)
    pickle_path = Path(__file__).parent / f"clean_{wine_type}_dataset.pkl"
    wine_data.to_pickle(pickle_path)

    print(f"Dataset: {wine_type}")
    print(f"Saved to: {pickle_path.name}")
    print("\nHead:")
    print(wine_data.head())
    print("\nTail:")
    print(wine_data.tail())
