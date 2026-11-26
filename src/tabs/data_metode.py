"""Tab 3 - Data & Metode: where the data came from and what was done to it."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from src.ui_components import DISPLAY_LABELS

__all__ = ["render", "SHORT_LABELS"]

COLUMN_LABELS = {
    "kolom": "Kolom",
    "jumlah_nol": "Nilai 0",
    "persen": "Persen",
    "tindakan": "Tindakan",
}

SHORT_LABELS = {
    "Glucose": "Glukosa",
    "BloodPressure": "Tekanan Darah",
    "SkinThickness": "Lipatan Kulit",
    "Insulin": "Insulin",
    "BMI": "IMT (BMI)",
    "Pregnancies": "Kehamilan",
}

PIPELINE = """
1. **Muat data.** 768 baris, 8 fitur, 1 label (`Outcome`).
2. **Pisahkan data.** 70% latih, 15% validation, 15% uji, stratified agar
   rasio kelas tetap sama di ketiga bagian.
3. **Hitung median,** hanya dari **data latih**. Kalau median dihitung dari
   seluruh data, informasi dari data uji "bocor" ke proses latihan dan akurasi
   menjadi terlalu optimistis.
4. **Imputasi.** Nilai `0` pada 5 kolom diganti median data latih.
   `Pregnancies = 0` tidak diimputasi karena itu nilai nyata.
5. **Latih.** Decision Tree dan Random Forest, masing-masing untuk
   konfigurasi 6 fitur dan 8 fitur.
"""


def render(artifacts: dict, metrics: dict) -> None:
    counts = metrics["counts"]
    total = sum(counts.values())

    st.markdown("#### Ringkasan Dataset")
    cols = st.columns(3)
    cols[0].metric("Total Pasien", f"{total}")
    cols[1].metric("Diabetik", f"{counts['Diabetik']}")
    cols[2].metric("Non-Diabetik", f"{counts['Non-Diabetik']}")
    st.caption(
        f"Rasio kelas {counts['Diabetik'] / total:.0%} : "
        f"{counts['Non-Diabetik'] / total:.0%}, sehingga tidak seimbang. Karena itu "
        "F1-Score dilaporkan bersama Accuracy."
    )

    st.markdown("#### Masalah Data: Nilai 0 yang Sebenarnya 'Tidak Tercatat'")
    audit = pd.DataFrame(metrics["data_problems"]).rename(columns=COLUMN_LABELS)
    # Short Indonesian names here: the long "Glukosa (Glucose)" labels do not fit
    # a 4-column grid, and the English terms appear in the pipeline text below.
    audit["Kolom"] = audit["Kolom"].map(lambda c: SHORT_LABELS.get(c, c))
    st.dataframe(
        audit,
        hide_index=True,
        width="stretch",
        column_config={
            "Kolom": st.column_config.TextColumn("Kolom", width="medium"),
            "Nilai 0": st.column_config.NumberColumn("Nilai 0", width="small"),
            "Persen": st.column_config.NumberColumn("Persen", width="small",
                                                    format="%.1f%%"),
            "Tindakan": st.column_config.TextColumn("Tindakan", width="medium"),
        },
    )
    st.caption(
        "Urutan kolom mengikuti file: Glukosa (Glucose), Tekanan Darah "
        "(BloodPressure), Ketebalan Lipatan Kulit (SkinThickness), Insulin, "
        "Indeks Massa Tubuh (BMI), Jumlah Kehamilan (Pregnancies)."
    )
    st.caption(
        "Pada dataset Pima, `Pregnancies = 0` berarti benar-benar belum pernah "
        "hamil berarti benar-benar belum pernah, jadi dibiarkan."
    )

    st.markdown("#### Pipeline Pengolahan")
    st.markdown(PIPELINE)

    st.markdown("#### Temuan: Kenapa 6 Fitur Bisa Menyamai 8 Fitur")
    insulin = next(p for p in metrics["data_problems"] if p["kolom"] == "Insulin")
    st.markdown(
        f"Insulin hilang pada **{insulin['persen']}%** baris. Setelah imputasi "
        "median, hampir separuh kolom itu bernilai sama persis, sehingga "
        "kemampuannya memisahkan kelas praktis hilang. Hasil percobaan "
        f"menunjukkan konfigurasi **{metrics['best_config']} fitur** justru "
        "memperoleh F1 validation tertinggi. Informasi yang tinggal di Glukosa "
        "dan BMI sudah cukup."
    )
    st.caption("Tidak ada data sintetis atau nilai karangan pada proyek ini.")
