"""Tab 1 — Prediksi: two configs, two models, one tree path."""
from __future__ import annotations

import streamlit as st

from src.predict import predict_both
from src.ui_components import (
    DISCLAIMER, DISPLAY_LABELS, FIELD_SPECS, KNOWN_FIELDS, verdict_card_html,
)

GROUPS = {"lab": "Hasil Laboratorium", "diri": "Data Diri"}
CONFIG_LABELS = {
    "6": "6 fitur — lebih ramping",
    "8": "8 fitur — lengkap (Insulin, SkinThickness)",
}


def config_selector(artifacts: dict) -> str:
    """One shared 6/8 selector. Tab 2 reads the resulting session state."""
    current = st.session_state.get("config", artifacts["default_config"])
    if current not in artifacts["features"]:
        current = artifacts["default_config"]
    # Keep the widget's own state in sync so the radio and the config never
    # disagree after a reset.
    st.session_state.setdefault("config_selector", current)
    st.session_state.setdefault("config", current)
    st.radio(
        "Konfigurasi Fitur",
        list(artifacts["features"]),
        format_func=lambda o: CONFIG_LABELS[o],
        horizontal=True,
        key="config_selector",
        on_change=_sync_config,
        args=(artifacts,),
    )
    st.caption(
        "Pilihan default diambil dari data: "
        f"**{artifacts['best_config']} fitur** memiliki F1 validation tertinggi."
    )
    return st.session_state["config"]


def _sync_config(artifacts: dict) -> None:
    st.session_state["config"] = st.session_state["config_selector"]
    # A known-value checkbox only makes sense for the new config's fields.
    for feature in KNOWN_FIELDS:
        st.session_state[f"unknown_{feature}"] = False


def _value_inputs(artifacts: dict, config: str) -> dict:
    features = artifacts["features"][config]
    values: dict[str, float | None] = {}
    for group_key, group_title in GROUPS.items():
        group_features = [f for f in features if FIELD_SPECS[f]["group"] == group_key]
        if not group_features:
            continue
        st.markdown(f"**{group_title}**")
        for feature in group_features:
            spec = FIELD_SPECS[feature]
            key = f"in_{feature}"
            # When a value is injected (example patient, or grid alignment) the
            # widget must not also receive a `value=`, or Streamlit raises a
            # conflicting-policy warning.
            has_value = st.session_state.get(key) is not None
            values[feature] = st.slider(
                spec["label"],
                min_value=spec["min"],
                max_value=spec["max"],
                value=None if has_value else spec["default"],
                step=spec["step"],
                help=f"Normal: {spec['normal']}",
                key=key,
            )
            if feature in KNOWN_FIELDS:
                st.caption(f"Normal: {spec['normal']}")
                if st.checkbox("Saya tidak tahu (pakai median data latih)",
                               key=f"unknown_{feature}"):
                    values[feature] = None
    return values


def _format_path(path: list[dict]) -> str:
    lines = []
    for depth, step in enumerate(path):
        indent = "    " * depth + ("└─ " if depth else "")
        if "kelas_akhir" in step:
            lines.append(f"{indent}→ {step['kelas_akhir']}")
            continue
        above = step["arah"] == "Ya"
        symbol = ">" if above else "≤"
        value = float(step["nilai"])
        value_txt = f"{value:.0f}" if value.is_integer() else f"{value:.1f}"
        lines.append(
            f"{indent}{DISPLAY_LABELS[step['fitur']]} {value_txt} {symbol} "
            f"{step['threshold']:.2f} → {step['arah']}"
        )
    return "\n".join(lines)


def _render_path(path: list[dict]) -> None:
    st.markdown("**Jalur Keputusan Tree**")
    # A code block keeps the indentation that shows the branches.
    st.code(_format_path(path), language=None)


def _fill_example(artifacts: dict, config: str) -> None:
    for feature, value in artifacts["example_row"].items():
        if feature in artifacts["features"][config]:
            st.session_state[f"in_{feature}"] = float(value)
    for feature in KNOWN_FIELDS:
        st.session_state[f"unknown_{feature}"] = False


def render(artifacts: dict, metrics: dict, stale: bool = False) -> None:
    config = config_selector(artifacts)
    left, right = st.columns([1, 1])

    with left:
        st.markdown("### Data Pasien")
        st.button(
            "Isi contoh pasien",
            help="Mengambil satu baris nyata dari test set.",
            on_click=_fill_example,
            args=(artifacts, config),
        )
        with st.form("prediction_form"):
            values = _value_inputs(artifacts, config)
            submitted = st.form_submit_button("Prediksi", type="primary")

    with right:
        st.markdown("### Hasil")
        if submitted:
            _render_result(artifacts, values, config)
        else:
            st.info("Isi data pasien lalu tekan **Prediksi**.")
        st.caption(DISCLAIMER)


def _render_result(artifacts: dict, values: dict, config: str) -> None:
    # Called after the form so a disagreement always shows the neutral line,
    # even when repeatedly pressed.
    result = predict_both(artifacts, values, config)
    dt_col, rf_col = st.columns(2)
    with dt_col:
        st.markdown(
            verdict_card_html(result["dt"]["label"], result["dt"]["prob_diabetik"],
                              "Decision Tree"),
            unsafe_allow_html=True,
        )
        _render_path(result["dt"]["path"])
    with rf_col:
        st.markdown(
            verdict_card_html(result["rf"]["label"], result["rf"]["prob_diabetik"],
                              "Random Forest"),
            unsafe_allow_html=True,
        )
        st.caption(
            f"{result['rf']['votes_diabetik']} dari {result['rf']['n_estimators']} "
            "pohon memprediksi Diabetes."
        )
    if not result["agreement"]:
        st.info("Kedua model memberi hasil berbeda — bandingkan akurasi di tab "
                "Evaluasi Model.")