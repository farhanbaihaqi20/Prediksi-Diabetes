# tests/test_evaluate.py
import numpy as np
import pandas as pd
import pytest
from sklearn.tree import DecisionTreeClassifier

from src.evaluate import (
    feature_importance, normalized_cm, raw_cm, report_dict, tree_decision_path,
)


def test_confusion_matrices():
    y_true = [1, 1, 0, 0]
    y_pred = [1, 0, 0, 0]
    # rows follow LABELS order: Diabetik first, then Non-Diabetik
    assert raw_cm(y_true, y_pred).tolist() == [[1, 1], [0, 2]]
    cm = normalized_cm(y_true, y_pred)
    assert np.allclose(cm.sum(axis=1), [1.0, 1.0])


def test_normalized_cm_handles_empty_row():
    assert not np.isnan(normalized_cm([1], [1])).any()


def test_report_uses_readable_labels():
    r = report_dict([1, 0], [1, 0])
    assert "Diabetik" in r and "Non-Diabetik" in r
    assert "accuracy" in r


def test_importance_is_sorted_desc():
    X = pd.DataFrame({"a": [0, 1, 2, 3, 4, 5], "b": [1, 2, 3, 4, 5, 6]})
    m = DecisionTreeClassifier(max_depth=1, random_state=0).fit(X, [0, 0, 0, 1, 1, 1])
    imp = feature_importance(m, list(X.columns))
    assert list(imp.columns) == ["Fitur", "Importance"]
    assert imp["Importance"].is_monotonic_decreasing
    assert imp.iloc[0]["Fitur"] in ("a", "b")
    assert imp["Importance"].sum() == pytest.approx(1.0)


def test_tree_decision_path_follows_the_splits():
    X = pd.DataFrame({"Glucose": [50, 60, 180, 190]})
    m = DecisionTreeClassifier(max_depth=1, random_state=0).fit(X, [0, 0, 1, 1])
    path = tree_decision_path(m, pd.DataFrame({"Glucose": [185]}), ["Glucose"])
    assert path[0]["fitur"] == "Glucose"
    assert path[0]["arah"] == "Ya"
    assert path[-1]["kelas_akhir"] == "Diabetik"