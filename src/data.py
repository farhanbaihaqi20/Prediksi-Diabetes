"""Loading the raw Pima Indians diabetes dataset."""
from __future__ import annotations

import pandas as pd

from src.paths import DATA_CSV


def load_raw() -> pd.DataFrame:
    return pd.read_csv(DATA_CSV)


def binary_counts(df: pd.DataFrame) -> dict[str, int]:
    positives = int((df["Outcome"] == 1).sum())
    negatives = int((df["Outcome"] == 0).sum())
    return {"Diabetik": positives, "Non-Diabetik": negatives}