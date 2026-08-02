"""Data loading for the Air Passengers dataset."""

from pathlib import Path
from typing import Union

import pandas as pd

from . import config


def load_raw_data(path: Union[str, Path] = config.RAW_DATA_FILE) -> pd.Series:
    """Load AirPassengers.csv and return a Month-indexed Series of counts."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Could not find raw dataset at {path}. "
            "Download 'AirPassengers.csv' (classic Box & Jenkins airline "
            "passengers dataset, available on Kaggle) and place it in data/raw/."
        )
    df = pd.read_csv(path)
    df = df.set_index(config.DATE_COLUMN)
    return df[config.VALUE_COLUMN]
