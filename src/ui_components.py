"""Indonesian field specs and reusable HTML cards for the Streamlit UI."""
from __future__ import annotations

DISCLAIMER = "Hasil ini bukan diagnosis medis."

DISPLAY_LABELS = {
    "Pregnancies": "Jumlah Kehamilan (Pregnancies)",
    "Glucose": "Glukosa (Glucose)",
    "BloodPressure": "Tekanan Darah (BloodPressure)",
    "SkinThickness": "Ketebalan Lipatan Kulit (SkinThickness)",
    "Insulin": "Insulin (Insulin)",
    "BMI": "Indeks Massa Tubuh (BMI)",
    "DiabetesPedigreeFunction": "Riwayat Keluarga (DiabetesPedigreeFunction)",
    "Age": "Usia (Age)",
}

FIELD_SPECS = {
    "Glucose": {"label": "Glukosa (Glucose)", "min": 0, "max": 200, "step": 1,
                "default": 117, "normal": "70 sampai 140 mg/dL", "group": "lab"},
    "BloodPressure": {"label": "Tekanan Darah (BloodPressure)", "min": 0, "max": 140, "step": 1,
                      "default": 72, "normal": "60 sampai 90 mmHg", "group": "lab"},
    "BMI": {"label": "Indeks Massa Tubuh (BMI)", "min": 0.0, "max": 70.0, "step": 0.1,
            "default": 32.0, "normal": "18.5 sampai 24.9", "group": "lab"},
    "Insulin": {"label": "Insulin (Insulin)", "min": 0, "max": 900, "step": 1,
                "default": 125, "normal": "16 sampai 166 uIU/mL", "group": "lab"},
    "SkinThickness": {"label": "Ketebalan Lipatan Kulit (SkinThickness)", "min": 0, "max": 100,
                      "step": 1, "default": 29, "normal": "10 sampai 40 mm", "group": "lab"},
    "Age": {"label": "Usia (Age)", "min": 1, "max": 100, "step": 1,
            "default": 33, "normal": "-", "group": "diri"},
    "Pregnancies": {"label": "Jumlah Kehamilan (Pregnancies)", "min": 0, "max": 17, "step": 1,
                    "default": 3, "normal": "-", "group": "diri"},
    "DiabetesPedigreeFunction": {"label": "Riwayat Keluarga (DiabetesPedigreeFunction)",
                                 "min": 0.0, "max": 2.5, "step": 0.001, "default": 0.47,
                                 "normal": "makin tinggi makin besar risiko", "group": "diri"},
}

KNOWN_FIELDS = ("Insulin", "SkinThickness")

VERDICT_COLORS = {
    "Diabetik": {"border": "#B3261E", "bg": "#FCEEEC", "text": "#8C1D18"},
    "Non-Diabetik": {"border": "#1B7F79", "bg": "#E8F5F3", "text": "#125953"},
}

VERDICT_TITLES = {
    "Diabetik": "Terindikasi Diabetes",
    "Non-Diabetik": "Tidak Terindikasi Diabetes",
}


def verdict_card_html(label: str, prob: float, model_name: str) -> str:
    colors = VERDICT_COLORS[label]
    title = VERDICT_TITLES[label]
    return (
        f'<div style="border:2px solid {colors["border"]};background:{colors["bg"]};'
        f'color:{colors["text"]};border-radius:10px;padding:16px 18px;margin-bottom:10px">'
        f'<div style="font-size:0.85rem;letter-spacing:0.06em;text-transform:uppercase;'
        f'opacity:0.75">{model_name}</div>'
        f'<div style="font-size:1.45rem;font-weight:700;margin:6px 0">{title}</div>'
        f'<div style="font-size:1rem">Probabilitas Diabetes: <b>{prob:.0%}</b></div>'
        f"</div>"
    )