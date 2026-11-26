"""Tab 2 — Evaluasi Model: metric cards, 8-vs-6 comparison, expanders."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from sklearn.tree import plot_tree

from src.data import load_raw
from src.evaluate import (
    feature_importance, normalized_cm, raw_cm, report_dict,
)
from src.preprocess import compute_medians, impute, split_indices
from src.ui_components import DISPLAY_LABELS

MODEL_NAMES = {"dt": "Decision Tree", "rf": "Random Forest"}
CONFIGS = ("6", "8")


def _comparison_table(metrics: dict) -> pd.DataFrame:
    best = metrics["best_config"]
    rows = []
    for config in CONFIGS:
        val = metrics["validation"][config]
        rows.append({
            "Konfigurasi": f"{config} fitur",
            "DT Accuracy": val["dt"]["accuracy"],
            "DT F1": val["dt"]["f1_diabetik"],
            "RF Accuracy": val["rf"]["accuracy"],
            "RF F1": val["rf"]["f1_diabetik"],
            "Dipilih": "✔ Ya" if config == best else "",
        })
    return pd.DataFrame(rows)


@st.cache_data(show_spinner=False)
def _test_predictions():
    """Recompute test-set predictions so charts and reports stay in sync."""
    df = load_raw()
    y = df["Outcome"]
    train_idx, _, test_idx = split_indices(y)
    medians = compute_medians(df.loc[train_idx])
    results = {}
    from src.model_store import load_models

    artifacts = load_models()
    for config in CONFIGS:
        cols = artifacts["features"][config]
        X = impute(df.loc[test_idx], medians)[cols]
        results[config] = {
            key: artifacts["models"][config][key].predict(X)
            for key in ("dt", "rf")
        }
    return results, y.loc[test_idx]


def _cm_frame(cm, normalized: bool) -> pd.DataFrame:
    if normalized:
        values = (cm * 100).round(1)
        labels = ["Diabetik", "Non-Diabetik"]
        return pd.DataFrame(values, index=[f"Aktual {l}" for l in labels],
                            columns=[f"Prediksi {l}" for l in labels]).astype(str) + " %"
    labels = ["Diabetik", "Non-Diabetik"]
    return pd.DataFrame(cm, index=[f"Aktual {l}" for l in labels],
                        columns=[f"Prediksi {l}" for l in labels])


def render(artifacts: dict, metrics: dict, config: str, stale: bool = False) -> None:
    if stale:
        st.warning("metrics.json tidak sinkron dengan model. Jalankan ulang: "
                   "python src/train.py")

    config = st.session_state.get("config", config)
    test = metrics["test"][config]

    st.markdown("#### Performa pada Testing Set")
    cols = st.columns(4)
    for i, key in enumerate(("dt", "rf")):
        cols[i * 2].metric(f"{MODEL_NAMES[key]} — Accuracy", f"{test[key]['accuracy']:.1%}")
        cols[i * 2 + 1].metric(f"{MODEL_NAMES[key]} — F1 Diabetik", f"{test[key]['f1_diabetik']:.3f}")

    st.markdown("#### Perbandingan Konfigurasi Fitur")
    st.dataframe(_comparison_table(metrics), hide_index=True, width="stretch")
    st.caption("Validation Set — dasar pemilihan konfigurasi. Kartu di atas memakai "
               "angka Testing Set.")

    predictions, y_test = _test_predictions()

    with st.expander("Perbandingan Fitur 8 vs 6 (Validation) — F1", expanded=False):
        chart = pd.DataFrame({
            "Konfigurasi": [f"{c} fitur" for c in CONFIGS],
            "Decision Tree": [metrics["validation"][c]["dt"]["f1_diabetik"] for c in CONFIGS],
            "Random Forest": [metrics["validation"][c]["rf"]["f1_diabetik"] for c in CONFIGS],
        }).set_index("Konfigurasi")
        st.bar_chart(chart)
        st.caption("Kedua model, F1 kelas Diabetik, pada data validation.")

    with st.expander("Confusion Matrix", expanded=True):
        view = st.radio("Tampilan", ["Ternormalisasi", "Jumlah asli"],
                        horizontal=True, key="cm_view")
        normalized = view == "Ternormalisasi"
        dcol, rcol = st.columns(2)
        for col, key in ((dcol, "dt"), (rcol, "rf")):
            with col:
                pred = predictions[config][key]
                cm = normalized_cm(y_test, pred) if normalized else raw_cm(y_test, pred)
                st.markdown(f"**{MODEL_NAMES[key]}**")
                st.dataframe(_cm_frame(cm, normalized), width="stretch")
        st.caption("Baris = label aktual, kolom = prediksi model. "
                   "Normalisasi per baris (setiap baris berjumlah 100%).")

    with st.expander("Classification Report (Testing Set)", expanded=False):
        dcol, rcol = st.columns(2)
        for col, key in ((dcol, "dt"), (rcol, "rf")):
            with col:
                report = report_dict(y_test, predictions[config][key])
                rows = []
                for label in ("Diabetik", "Non-Diabetik"):
                    r = report[label]
                    rows.append({
                        "Kelas": label,
                        "Precision": round(r["precision"], 3),
                        "Recall": round(r["recall"], 3),
                        "F1-Score": round(r["f1-score"], 3),
                        "Support": int(r["support"]),
                    })
                st.markdown(f"**{MODEL_NAMES[key]}**")
                st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
                st.caption(f"Accuracy: {report['accuracy']:.3f} · Macro F1: "
                           f"{report['macro avg']['f1-score']:.3f}")

    with st.expander("Feature Importance", expanded=False):
        dcol, rcol = st.columns(2)
        for col, key in ((dcol, "dt"), (rcol, "rf")):
            with col:
                model = artifacts["models"][config][key]
                imp = feature_importance(model, artifacts["features"][config])
                imp["Fitur"] = imp["Fitur"].map(lambda f: DISPLAY_LABELS.get(f, f))
                st.markdown(f"**{MODEL_NAMES[key]}**")
                st.bar_chart(imp.set_index("Fitur")["Importance"])
        st.caption("Seberapa besar tiap fitur dipakai model untuk memisahkan kelas.")

    with st.expander("Struktur Decision Tree", expanded=False):
        depth = st.slider("Kedalaman yang ditampilkan", 2, 5, 3, key="tree_depth")
        model = artifacts["models"][config]["dt"]
        labels = [DISPLAY_LABELS[f] for f in artifacts["features"][config]]
        fig, ax = plt.subplots(figsize=(14, 7))
        plot_tree(model, max_depth=depth, feature_names=labels,
                  class_names=["Non-Diabetik", "Diabetik"], filled=True,
                  rounded=True, fontsize=7, precision=1, ax=ax)
        st.pyplot(fig)
        plt.close(fig)
        st.caption("Kotak berwarna lebih gelap = kelas yang lebih dominan. "
                   "Pohon penuh terlalu padat untuk dibaca, jadi tampilannya dibatasi.")

    with st.expander("Hyperparameter & Cross-Validation", expanded=False):
        st.json(artifacts["hyperparams"])
        cv_rows = pd.DataFrame({
            "Konfigurasi": [f"{c} fitur" for c in CONFIGS],
            "Decision Tree": [metrics["cv"][c]["dt"] for c in CONFIGS],
            "Random Forest": [metrics["cv"][c]["rf"] for c in CONFIGS],
        })
        st.dataframe(cv_rows, hide_index=True, width="stretch")
        st.caption("5-Fold Cross-Validation (mean F1, data latih).")
