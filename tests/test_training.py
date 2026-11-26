# tests/test_training.py
import json

import pytest

from src.model_store import artifact_hash, load_metrics, load_models
from src.paths import METRICS_PATH, MODEL_PATH
from src.preprocess import ZERO_AS_MISSING
from src.train import run


@pytest.fixture(scope="module")
def artifacts():
    # Train into memory only: a test run must not rewrite committed artifacts.
    # test_metrics_match_joblib_hash verifies the committed pair on disk.
    return run(save=False)


def test_artifact_keys_and_shapes(artifacts):
    assert set(artifacts["models"]) == {"6", "8"}
    for cfg in ("6", "8"):
        assert set(artifacts["models"][cfg]) == {"dt", "rf"}
        assert artifacts["models"][cfg]["rf"].n_estimators == 200
        assert len(artifacts["features"][cfg]) in (6, 8)
        # medians are measured for every missing-prone column so the form can
        # always fall back to one, even after switching config
        assert set(artifacts["medians"][cfg]) == set(ZERO_AS_MISSING)


def test_medians_come_from_train_split_only(artifacts):
    from src.data import load_raw
    from src.preprocess import ZERO_AS_MISSING, compute_medians, split_indices

    df = load_raw()
    train_idx, _, _ = split_indices(df["Outcome"])
    medians = compute_medians(df.loc[train_idx])
    assert artifacts["medians"]["8"]["Glucose"] == pytest.approx(medians["Glucose"])


def test_metrics_match_joblib_hash(artifacts):
    metrics, stale = load_metrics()
    assert stale is False
    assert metrics["artifact_hash"] == artifact_hash(MODEL_PATH)
    for split in ("validation", "test"):
        for cfg in ("6", "8"):
            assert set(metrics[split][cfg]) == {"dt", "rf"}
            assert 0.5 < metrics[split][cfg]["rf"]["accuracy"] <= 1.0


def test_example_row_has_no_missing_zeros(artifacts):
    assert set(artifacts["example_row"]) == set(artifacts["features"]["8"])
    assert all(v > 0 for k, v in artifacts["example_row"].items() if k != "Pregnancies")