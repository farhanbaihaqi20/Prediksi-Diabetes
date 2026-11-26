# tests/test_app_smoke.py
from streamlit.testing.v1 import AppTest

from tests.conftest import app_path


def _run():
    return AppTest.from_file(app_path(), default_timeout=60).run()


def test_app_renders_three_tabs_and_predicts_without_error():
    at = _run()
    assert not at.exception
    assert len(at.tabs) >= 3
    texts = [md.value for md in at.markdown] + [c.value for c in at.caption]
    assert any("Hasil ini bukan diagnosis medis." in t for t in texts)


def test_tree_path_uses_plain_text_without_markdown_asterisks():
    from src.tabs.prediksi import _format_path

    path = [{"fitur": "Glucose", "nilai": 89.0, "threshold": 132.5, "arah": "Tidak"},
            {"kelas_akhir": "Non-Diabetik"}]
    rendered = _format_path(path)
    assert "Glukosa (Glucose) 89 ≤ 132.50 → Tidak" in rendered
    assert "→ Non-Diabetik" in rendered
    assert "**" not in rendered


def test_switching_config_changes_fields():
    at = _run()
    at.radio(key="config_selector").set_value("8").run()
    labels = [s.label for s in at.slider]
    assert "Insulin (Insulin)" in labels
    assert not at.exception


def test_disagreeing_models_show_neutral_line(monkeypatch):
    import src.tabs.prediksi as prediksi

    monkeypatch.setattr(
        prediksi, "predict_both",
        lambda *a, **k: {
            "dt": {"label": "Diabetik", "prob_diabetik": 0.71, "path": []},
            "rf": {"label": "Non-Diabetik", "prob_diabetik": 0.42,
                   "votes_diabetik": 40, "n_estimators": 200},
            "agreement": False,
        },
    )
    at = _run()
    at.button[1].click().run()
    assert not at.exception
    assert any("Kedua model memberi hasil berbeda" in i.value for i in at.info)