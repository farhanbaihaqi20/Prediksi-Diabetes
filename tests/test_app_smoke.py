# tests/test_app_smoke.py
from streamlit.testing.v1 import AppTest

from src.ui_components import VERDICT_TITLES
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


# A real patient profile where the two models genuinely disagree on the
# 6-feature config (DT predicts Diabetik, RF Non-Diabetik). No mocks here:
# if the disagreement branch breaks, this test fails.
DISAGREEING_ROW = {
    "Glucose": 120, "BloodPressure": 70, "BMI": 30.0,
    "Pregnancies": 2, "DiabetesPedigreeFunction": 0.5, "Age": 35,
}


def test_disagreeing_models_show_neutral_line():
    from src.model_store import load_models
    from src.predict import predict_both

    artifacts = load_models()
    expected = predict_both(artifacts, DISAGREEING_ROW, "6")
    assert expected["agreement"] is False, "fixture row no longer disagrees"

    at = _run()
    for feature, value in DISAGREEING_ROW.items():
        at.slider(key=f"in_{feature}").set_value(value)
    at.button[1].click().run()

    assert not at.exception
    assert any("Kedua model memberi hasil berbeda" in i.value for i in at.info)
    text = "\n".join(md.value for md in at.markdown)
    # Each card carries the verdict title for its own model's label.
    assert VERDICT_TITLES[expected["dt"]["label"]] in text
    assert VERDICT_TITLES[expected["rf"]["label"]] in text