# tests/test_evaluasi_tab.py
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from tests.conftest import app_path


def _run():
    return AppTest.from_file(app_path(), default_timeout=90).run()


def test_evaluation_tab_shows_metric_cards():
    at = _run()
    labels = [m.label for m in at.metric]
    assert sum("Accuracy" in l for l in labels) == 2
    assert sum("F1" in l for l in labels) == 2
    assert not at.exception


def test_evaluation_tab_has_six_expanders():
    at = _run()
    titles = [e.label for e in at.expander]
    assert len(titles) >= 6
    assert any("Confusion Matrix" in t for t in titles)
    assert any("Struktur Decision Tree" in t for t in titles)


def test_evaluation_tab_renders_all_dataframes():
    at = _run()
    assert len(at.dataframe) >= 3
    for df in at.dataframe:
        value = df.value
        assert isinstance(value, pd.DataFrame)
        assert not value.empty


def test_comparison_table_marks_selected_config():
    at = _run()
    tables = [df.value for df in at.dataframe]
    compare = next((t for t in tables if "Dipilih" in getattr(t, "columns", [])), None)
    assert compare is not None
    assert compare["Dipilih"].tolist() == ["✔ Ya", ""]


def test_tree_structure_renders_an_image():
    at = _run()
    at.slider(key="tree_depth").set_value(4).run()
    assert not at.exception
    assert at.slider(key="tree_depth").value == 4
    # The tree is drawn with matplotlib and rendered via st.pyplot.
    assert len(at.image) >= 1


def test_switching_to_eight_features_keeps_evaluation_working():
    at = _run()
    at.radio(key="config_selector").set_value("8").run()
    assert not at.exception
    labels = [m.label for m in at.metric]
    assert "Insulin (Insulin)" in [s.label for s in at.slider]
    assert len(labels) >= 4

def test_recomputed_predictions_match_metrics_json():
    """The CM/report are recomputed from the artifact; they must equal the
    numbers stored in metrics.json, or the cards and the charts disagree."""
    from sklearn.metrics import accuracy_score, f1_score

    from src.model_store import load_metrics, load_models
    from src.tabs.evaluasi import _test_predictions

    artifacts = load_models()
    metrics, _stale = load_metrics()
    predictions, y_test = _test_predictions(artifacts)
    for config in ("6", "8"):
        for key in ("dt", "rf"):
            pred = predictions[config][key]
            stored = metrics["test"][config][key]
            assert accuracy_score(y_test, pred) == pytest.approx(stored["accuracy"], abs=1e-4)
            assert f1_score(y_test, pred, pos_label=1) == pytest.approx(
                stored["f1_diabetik"], abs=1e-4
            )
