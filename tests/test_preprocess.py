# tests/test_preprocess.py
import numpy as np
import pandas as pd

from src.data import load_raw
from src.preprocess import (
    ALL_FEATURES, FEATURE_SETS, ZERO_AS_MISSING,
    compute_medians, impute, split_indices,
)


def test_feature_sets():
    assert len(ALL_FEATURES) == 8
    assert FEATURE_SETS["6"] == [f for f in ALL_FEATURES if f not in ("SkinThickness", "Insulin")]
    assert FEATURE_SETS["8"] == ALL_FEATURES


def test_medians_ignore_zeros():
    df = pd.DataFrame({"Glucose": [0, 0, 100, 200], "Pregnancies": [0, 0, 1, 2]})
    medians = compute_medians(df)
    assert medians["Glucose"] == 150.0
    assert "Pregnancies" not in medians


def test_impute_replaces_zeros_and_keeps_real_zeros():
    df = pd.DataFrame({"BMI": [0, 25.0], "Pregnancies": [0, 3]})
    out = impute(df, {"BMI": 27.5})
    assert out["BMI"].tolist() == [27.5, 25.0]
    assert out["Pregnancies"].tolist() == [0, 3]
    assert df["BMI"].tolist() == [0, 25.0]  # original untouched


def test_split_is_stratified_and_disjoint():
    df = load_raw()
    tr, va, te = split_indices(df["Outcome"])
    assert len(tr) + len(va) + len(te) == 768
    assert not set(tr) & set(va) and not set(tr) & set(te) and not set(va) & set(te)
    pos_rate = df["Outcome"].loc[tr].mean()
    assert 0.32 < pos_rate < 0.38