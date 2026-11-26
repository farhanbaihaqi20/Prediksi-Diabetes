"""Prediction service: prepares one row and scores both models."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from src.evaluate import tree_decision_path

LABELS = {1: "Diabetik", 0: "Non-Diabetik"}


def prepare_row(artifacts: dict, config: str, values: dict) -> pd.DataFrame:
    cols = artifacts["features"][config]
    medians = artifacts["medians"][config]
    row = {}
    for column in cols:
        value = values.get(column)
        if value is None:
            # "Saya tidak tahu" — fall back to the training median.
            row[column] = medians.get(column, 0.0)
        else:
            row[column] = float(value)
    return pd.DataFrame([row], columns=cols)


def _prob_diabetik(model, X) -> float:
    index = list(model.classes_).index(1)
    return float(model.predict_proba(X)[0][index])


def _votes(model, X) -> int:
    # Each fitted tree inside the forest was trained without feature names,
    # so predicting them individually emits one sklearn warning per tree.
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="X has feature names", category=UserWarning
        )
        return int(sum(1 for est in model.estimators_ if est.predict(X)[0] == 1))


def predict_both(artifacts: dict, values: dict, config: str) -> dict:
    X = prepare_row(artifacts, config, values)
    dt = artifacts["models"][config]["dt"]
    rf = artifacts["models"][config]["rf"]

    dt_label = LABELS[int(dt.predict(X)[0])]
    rf_label = LABELS[int(rf.predict(X)[0])]

    return {
        "dt": {
            "label": dt_label,
            "prob_diabetik": _prob_diabetik(dt, X),
            "path": tree_decision_path(dt, X, artifacts["features"][config]),
        },
        "rf": {
            "label": rf_label,
            "prob_diabetik": _prob_diabetik(rf, X),
            "votes_diabetik": _votes(rf, X),
            "n_estimators": int(artifacts["n_estimators"]),
        },
        "agreement": dt_label == rf_label,
    }