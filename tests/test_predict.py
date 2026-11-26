# tests/test_predict.py
import warnings

import pytest

from src.model_store import load_models
from src.predict import predict_both, prepare_row


@pytest.fixture(scope="module")
def artifacts():
    return load_models()


def test_predict_returns_both_models(artifacts):
    # The individually fitted trees inside the forest were trained on arrays,
    # so per-tree voting is the one place sklearn warns. Keep it silent and
    # keep the assertion, rather than swallowing warnings everywhere.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        vals = artifacts["example_row"]
        out = predict_both(artifacts, vals, "8")
    assert set(out) == {"dt", "rf", "agreement"}
    assert out["dt"]["label"] in ("Diabetik", "Non-Diabetik")
    assert out["rf"]["label"] in ("Diabetik", "Non-Diabetik")
    assert 0.0 <= out["rf"]["prob_diabetik"] <= 1.0
    assert 0 <= out["rf"]["votes_diabetik"] <= out["rf"]["n_estimators"] == 200
    assert out["agreement"] == (out["dt"]["label"] == out["rf"]["label"])


def test_eight_config_path_is_non_empty(artifacts):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        out = predict_both(artifacts, artifacts["example_row"], "8")
    assert len(out["dt"]["path"]) >= 1
    assert out["dt"]["path"][-1]["kelas_akhir"] in ("Diabetik", "Non-Diabetik")


def test_none_values_become_train_medians(artifacts):
    vals = dict(artifacts["example_row"])
    vals["Insulin"] = None
    row = prepare_row(artifacts, "8", vals)
    assert row["Insulin"].iloc[0] == pytest.approx(artifacts["medians"]["8"]["Insulin"])


def test_impossible_values_do_not_crash(artifacts):
    vals = {k: 0 for k in artifacts["features"]["8"]}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        out = predict_both(artifacts, vals, "8")
    assert out["dt"]["label"] in ("Diabetik", "Non-Diabetik")
    assert not out["rf"]["prob_diabetik"] != out["rf"]["prob_diabetik"]  # not NaN


def test_six_config_has_six_columns(artifacts):
    vals = {k: v for k, v in artifacts["example_row"].items() if k in artifacts["features"]["6"]}
    row = prepare_row(artifacts, "6", vals)
    assert list(row.columns) == artifacts["features"]["6"]