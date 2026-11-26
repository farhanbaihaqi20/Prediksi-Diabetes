# Prediksi Diabetes — Decision Tree vs Random Forest

Tugas Akhir mata kuliah **Matematika Diskrit**. Aplikasi Streamlit yang
memprediksi risiko diabetes dari data pasien dan membandingkan dua algoritma:
**Decision Tree** dan **Random Forest**.

Tidak ada data sintetis atau nilai karangan pada proyek ini.

## Dataset

**Pima Indians Diabetes Database** — <https://www.kaggle.com/datasets/mragpavank/diabetes>

- 768 baris pasien, 8 fitur, 1 label (`Outcome`).
- 268 Diabetik (35%), 500 Non-Diabetik (65%) — kelas tidak seimbang, karena itu
  F1-Score dilaporkan bersama Accuracy.

## Struktur Folder

```
projectakhir/
├── app.py                     # entry point Streamlit (dipakai juga oleh Cloud)
├── requirements.txt           # versi library terkunci (==)
├── pytest.ini
├── .streamlit/config.toml     # tema
├── data/diabetes.csv          # dataset asli, di-commit
├── models/
│   ├── diabetes_models.joblib # 2 model x 2 konfigurasi fitur + median + indeks test
│   └── metrics.json           # semua angka untuk tab Evaluasi
├── src/
│   ├── paths.py               # semua path repo
│   ├── data.py                # baca CSV, hitung jumlah kelas
│   ├── preprocess.py          # imputasi median, split stratified 70/15/15
│   ├── evaluate.py            # confusion matrix, report, importance, jalur tree
│   ├── predict.py             # prediksi DT & RF untuk satu baris input
│   ├── train.py               # melatih model, menulis models/
│   ├── model_store.py         # memuat & memverifikasi artefak
│   ├── ui_components.py       # label bahasa Indonesia, kartu hasil
│   └── tabs/                  # prediksi.py, evaluasi.py, data_metode.py
├── tests/                     # 38 tes (pytest)
└── docs/superpowers/          # design doc & implementation plan
```

## Cara Menjalankan Lokal

Gunakan Python 3.12–3.14. **Python 3.15 belum didukung** karena wheel
scikit-learn/streamlit belum tersedia.

```powershell
# 1. buat virtual environment
py -3.14 -m venv .venv

# 2. install dependensi
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 3. latih model (sekali saja, menulis folder models/)
.\.venv\Scripts\python.exe src\train.py

# 4. jalankan aplikasi
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Menjalankan tes:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

## Cara Deploy ke Streamlit Community Cloud

1. **Latih ulang model di Python 3.12** (mesin Cloud memakai 3.12). Artefak
   `.joblib` terikat versi library, jadi kalau Cloud memakai versi lain
   `joblib.load` bisa gagal. Pasang `requirements.txt` di venv 3.12, jalankan
   `python src/train.py`, lalu commit ulang `models/`.
2. Push seluruh repo ke GitHub — **termasuk** `models/diabetes_models.joblib`
   dan `models/metrics.json` (sekitar 2,5 MB).
3. Buka <https://share.streamlit.io>, pilih repo, isi:
   - **Main file path:** `app.py`
   - **Python version:** 3.12
4. Deploy.

Aplikasi **tidak melatih ulang** saat berjalan; ia hanya memuat artefak yang
sudah di-commit. Kalau artefak hilang, muncul pesan
`Model belum tersedia. Jalankan: python src/train.py`.

## Catatan Metodologi

- **Nilai 0 bukan selalu data hilang.** Pada `Glucose`, `BloodPressure`,
  `SkinThickness`, `Insulin`, dan `BMI`, nilai 0 berarti "tidak diukur".
  Nilai itu diganti median. `Pregnancies = 0` dibiarkan karena memang nilai nyata.
- **Median hanya dihitung dari data latih.** Kalau dihitung dari seluruh data,
  informasi data uji bocor ke proses latihan dan akurasi jadi terlalu optimistis.
- **Dua konfigurasi fitur dibandingkan:** 8 fitur (semua) vs 6 fitur (tanpa
  `Insulin` dan `SkinThickness`). Pemenang dipilih dari F1 validation.
- **Split:** 70% latih, 15% validation, 15% uji, stratified.
- **Metrik utama:** F1 kelas Diabetik, karena kelas tidak seimbang.

## Hasil

Dihitung oleh `python src/train.py` pada data uji (15%, 116 baris):

| Konfigurasi | Model | Accuracy | F1 Diabetik | F1 Macro |
|---|---|---|---|---|
| 6 fitur | Decision Tree | 76.7% | 0.703 | 0.756 |
| 6 fitur | Random Forest | 78.5% | 0.699 | 0.766 |
| 8 fitur | Decision Tree | 75.9% | 0.689 | 0.746 |
| 8 fitur | Random Forest | 77.6% | 0.705 | 0.762 |

**Temuan:** konfigurasi **6 fitur** memiliki F1 validation lebih tinggi.
`Insulin` hilang pada 48.7% baris; setelah diimputasi median, hampir separuh
kolom itu bernilai sama, sehingga daya pisahnya hilang. Informasi yang
tersisa di Glukosa dan BMI sudah cukup — menambah dua kolom yang sebagian
besar karangan median justru tidak menolong.

## Disclaimer

`Hasil ini bukan diagnosis medis.` Aplikasi ini dibuat untuk keperluan
akademik, bukan alat bantu diagnosis.