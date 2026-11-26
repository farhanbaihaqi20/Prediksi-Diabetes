"""Streamlit entry point. Loads the committed artifacts; never trains."""
from pathlib import Path
import sys

import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.model_store import ArtifactMissingError, load_metrics, load_models  # noqa: E402

st.set_page_config(
    page_title="Prediksi Diabetes — Decision Tree vs Random Forest",
    page_icon="🩺",
    layout="wide",
)


@st.cache_resource(show_spinner="Memuat model...")
def _load_models():
    return load_models()


@st.cache_resource(show_spinner="Memuat metrik...")
def _load_metrics():
    return load_metrics()


st.title("🩺 Prediksi Diabetes — Decision Tree vs Random Forest")
st.caption(
    "Dataset Pima Indians Diabetes (768 pasien) · Tugas Akhir Matematika Diskrit · "
    "Data asli, tanpa data sintetis."
)

try:
    artifacts = _load_models()
    metrics, stale = _load_metrics()
except ArtifactMissingError as exc:
    st.error(str(exc))
    st.stop()
except Exception as exc:  # corrupt artifact, wrong sklearn version, ...
    st.error(
        "Model gagal dimuat. Artefak mungkin dibuat dengan versi scikit-learn yang "
        f"berbeda dari requirements.txt. Jalankan ulang: python src/train.py\n\nDetail: {exc}"
    )
    st.stop()

from src.tabs import data_metode, evaluasi, prediksi  # noqa: E402

tab_prediksi, tab_evaluasi, tab_data = st.tabs(
    ["Prediksi", "Evaluasi Model", "Data & Metode"]
)

with tab_prediksi:
    prediksi.render(artifacts, metrics, stale)

with tab_evaluasi:
    evaluasi.render(artifacts, metrics, st.session_state.get("config", artifacts["default_config"]), stale)

with tab_data:
    data_metode.render(artifacts, metrics)