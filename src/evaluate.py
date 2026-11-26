"""Metric helpers. Positive class (1) is displayed first as "Diabetik"."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

LABELS = [1, 0]
TARGET_NAMES = ["Diabetik", "Non-Diabetik"]
CLASS_NAMES = ["Non-Diabetik", "Diabetik"]  # sklearn tree order: ascending


def _cm(y_true, y_pred) -> np.ndarray:
    return confusion_matrix(y_true, y_pred, labels=LABELS)


def raw_cm(y_true, y_pred) -> np.ndarray:
    return _cm(y_true, y_pred)


def normalized_cm(y_true, y_pred) -> np.ndarray:
    cm = _cm(y_true, y_pred).astype(float)
    row_totals = cm.sum(axis=1, keepdims=True)
    return np.divide(cm, row_totals, out=np.zeros_like(cm), where=row_totals != 0)


def report_dict(y_true, y_pred) -> dict:
    return classification_report(
        y_true, y_pred, labels=LABELS, target_names=TARGET_NAMES,
        output_dict=True, zero_division=0,
    )


def feature_importance(model, features: list[str]) -> pd.DataFrame:
    df = pd.DataFrame({"Fitur": list(features), "Importance": model.feature_importances_})
    return df.sort_values("Importance", ascending=False, ignore_index=True)


def tree_decision_path(tree_model, row: pd.DataFrame, features: list[str]) -> list[dict]:
    values = row.iloc[0]
    tree = tree_model.tree_
    node = 0
    path: list[dict] = []
    while tree.children_left[node] != tree.children_right[node]:
        feature = features[tree.feature[node]]
        threshold = float(tree.threshold[node])
        value = float(values[feature])
        goes_left = value <= threshold
        path.append({
            "fitur": feature,
            "nilai": value,
            "threshold": threshold,
            # "Ya" answers "is the feature above the threshold?"
            "arah": "Tidak" if goes_left else "Ya",
        })
        node = tree.children_left[node] if goes_left else tree.children_right[node]
    class_index = int(np.argmax(tree.value[node][0]))
    path.append({"kelas_akhir": CLASS_NAMES[class_index]})
    return path