"""Imputation, feature sets and the stratified split.

Medians are always computed from the rows given to them, so callers must pass
training rows only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ZERO_AS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]

ALL_FEATURES = [
    "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
    "Insulin", "BMI", "DiabetesPedigreeFunction", "Age",
]

FEATURE_SETS = {
    "6": [f for f in ALL_FEATURES if f not in ("SkinThickness", "Insulin")],
    "8": list(ALL_FEATURES),
}


def compute_medians(df: pd.DataFrame) -> dict[str, float]:
    medians = {}
    for column in ZERO_AS_MISSING:
        if column not in df.columns:
            continue
        present = df.loc[df[column] != 0, column]
        medians[column] = float(present.median()) if len(present) else 0.0
    return medians


def impute(df: pd.DataFrame, medians: dict[str, float]) -> pd.DataFrame:
    out = df.copy()
    for column, value in medians.items():
        if column in out.columns:
            out.loc[out[column] == 0, column] = value
    return out


def split_indices(y: pd.Series, random_state: int = 42) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    idx = y.index.to_numpy()
    train_idx, holdout_idx = train_test_split(
        idx, test_size=0.30, stratify=y.loc[idx], random_state=random_state
    )
    val_idx, test_idx = train_test_split(
        holdout_idx, test_size=0.5, stratify=y.loc[holdout_idx], random_state=random_state
    )
    return np.sort(train_idx), np.sort(val_idx), np.sort(test_idx)