# tests/test_ui_components.py
from src.ui_components import DISCLAIMER, FIELD_SPECS, VERDICT_COLORS, verdict_card_html


def test_field_specs_cover_all_features_with_indonesian_labels():
    assert len(FIELD_SPECS) == 8
    assert FIELD_SPECS["Glucose"]["label"] == "Glukosa (Glucose)"
    assert FIELD_SPECS["BMI"]["label"] == "Indeks Massa Tubuh (BMI)"
    assert FIELD_SPECS["SkinThickness"]["label"] == "Ketebalan Lipatan Kulit (SkinThickness)"
    for spec in FIELD_SPECS.values():
        assert spec["min"] < spec["default"] <= spec["max"]
        assert spec["group"] in ("lab", "diri")


def test_verdict_html_contains_label_and_disclaimer_text_shape():
    html = verdict_card_html("Diabetik", 0.73, "Random Forest")
    assert "Terindikasi Diabetes" in html
    assert "73%" in html
    assert "Random Forest" in html
    html_neg = verdict_card_html("Non-Diabetik", 0.21, "Decision Tree")
    assert "Tidak Terindikasi Diabetes" in html_neg
    assert VERDICT_COLORS["Diabetik"] != VERDICT_COLORS["Non-Diabetik"]


def test_disclaimer_is_verbatim():
    assert DISCLAIMER == "Hasil ini bukan diagnosis medis."