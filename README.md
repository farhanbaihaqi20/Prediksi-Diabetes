# Prediksi Diabetes — Decision Tree vs Random Forest

Aplikasi web yang memprediksi risiko diabetes berdasarkan data pemeriksaan
pasien, sekaligus membandingkan performa dua algoritma klasifikasi:
**Decision Tree** dan **Random Forest**.

Proyek ini dibuat untuk memenuhi **tugas akhir mata kuliah Matematika Diskrit**
semester 3.

---

## Informasi Akademik

| | |
|---|---|
| **Mata Kuliah** | Matematika Diskrit |
| **Dosen Pengampu** | Dr. Alamsyah, S.Si., M.Kom. |
| **Tahun Akademik** | 2026/2027 — Semester 3 |

### Anggota Kelompok 1

| No | Nama | NIM | Kontribusi Utama |
|---|---|---|---|
| 1 | Farhan Baihaqi | 2504130082 | Ketua Kelompok — Lead Developer: arsitektur aplikasi, pipeline model, dan integrasi sistem |
| 2 | M. Tamma Aqlika | 2504130021 | Co-Developer: pengolahan dataset, pelatihan dan evaluasi model |
| 3 | Irfan Ariama | 2504130025 | Support — penyusunan laporan akhir dan presentasi |
| 4 | M. Rais Al Mubarak | 2504130145 | Support — penyusunan laporan akhir dan presentasi |

---

## Latar Belakang

Dataset Pima Indians Diabetes berisi 768 catatan pemeriksaan pasien perempuan
dengan 8 indikator medis dan satu label apakah pasien mengidap diabetes. Ada dua
masalah klasik pada data ini:

1. **Kelas tidak seimbang** — hanya 35% pasien berlabel Diabetik.
2. **Nilai 0 sebagai data hilang** — beberapa kolom memakai angka 0 untuk
   menandai pemeriksaan yang tidak dilakukan, sehingga tidak bisa dibiarkan
   dihitung sebagai nilai nyata.

Proyek ini membandingkan Decision Tree (model yang mudah dijelaskan dan
divisualisasikan) dengan Random Forest (gabungan ratusan pohon yang biasanya
lebih stabil), lalu memilih konfigurasi fitur terbaik secara terukur.

## Dataset

**Pima Indians Diabetes Database** — <https://www.kaggle.com/datasets/mragpavank/diabetes>

- 768 baris pasien, 8 fitur, 1 label (`Outcome`).
- 268 Diabetik (35%), 500 Non-Diabetik (65%).
- Tidak ada data sintetis atau nilai karangan di proyek ini.

## Alur Aplikasi

Aplikasi terdiri dari tiga tab:

| Tab | Isi |
|---|---|
| **Prediksi** | Input data pasien; kedua model memprediksi berdampingan, lengkap dengan probabilitas dan jalur keputusan pohon |
| **Evaluasi Model** | Confusion matrix, classification report, feature importance, dan struktur pohon |
| **Data & Metode** | Ringkasan dataset, audit nilai 0, serta tahapan pengolahan data |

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
├── tests/                     # 39 tes (pytest)
└── docs/                      # dokumen perancangan dan rencana pengerjaan
```

## Catatan Metodologi

- **Nilai 0 bukan selalu data hilang.** Pada `Glucose`, `BloodPressure`,
  `SkinThickness`, `Insulin`, dan `BMI`, nilai 0 berarti "tidak diukur" dan
  diganti dengan median. `Pregnancies = 0` dibiarkan karena memang nilai nyata.
- **Median hanya dihitung dari data latih.** Jika dihitung dari seluruh data,
  informasi dari data uji ikut terpakai saat latihan (*data leakage*) sehingga
  akurasi menjadi terlalu optimistis.
- **Dua konfigurasi fitur dibandingkan:** 8 fitur (semua) vs 6 fitur (tanpa
  `Insulin` dan `SkinThickness`). Pemenang dipilih dari F1 pada data validation.
- **Pembagian data:** 70% latih, 15% validation, 15% uji, stratified.
- **Metrik utama:** F1 untuk kelas Diabetik, karena kelas tidak seimbang.
- **Hyperparameter:**
  - Decision Tree — `max_depth=4`, `min_samples_leaf=10`, `class_weight="balanced"`
  - Random Forest — `n_estimators=200`, `max_depth=8`, `min_samples_leaf=5`,
    `class_weight="balanced"`

## Hasil

Dihitung oleh `python src/train.py` pada data uji (15%, 116 baris):

| Konfigurasi | Model | Accuracy | F1 Diabetik | F1 Macro |
|---|---|---|---|---|
| 6 fitur | Decision Tree | 76.7% | 0.703 | 0.756 |
| **6 fitur** | **Random Forest** | **78.5%** | **0.699** | **0.766** |
| 8 fitur | Decision Tree | 75.9% | 0.689 | 0.746 |
| 8 fitur | Random Forest | 77.6% | 0.705 | 0.762 |

**Temuan:** konfigurasi **6 fitur** memperoleh F1 validation tertinggi sehingga
dipakai sebagai default aplikasi. Kolom `Insulin` hilang pada **48.7%** baris;
setelah diimputasi median, hampir separuh nilai kolom tersebut menjadi sama,
sehingga kemampuannya memisahkan kelas praktis hilang. Informasi dari Glukosa
dan BMI ternyata sudah cukup — menambah dua kolom yang sebagian besar berisi
median justru tidak menolong.

**Catatan jujur:** model Decision Tree cenderung mengeluarkan probabilitas yang
sama (±62%) untuk banyak kombinasi input karena pohon hanya punya 13 daun.
Random Forest lebih halus perubahannya. Kedua hasil tetap ditampilkan agar
perbedaan karakter kedua algoritma terlihat.

## Cara Menjalankan Lokal

Gunakan Python 3.12–3.14. **Python 3.15 belum didukung** karena wheel
scikit-learn/streamlit belum tersedia untuk versi tersebut.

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

## Deploy ke Streamlit Community Cloud

Aplikasi **tidak melatih ulang** saat berjalan — ia hanya memuat artefak model
yang sudah di-commit. Karena itu versi Python di Cloud harus kompatibel dengan
artefak `.joblib`.

1. Push seluruh repo ke GitHub, **termasuk** `models/diabetes_models.joblib`
   dan `models/metrics.json` (sekitar 2,5 MB).
2. Buka <https://share.streamlit.io>, pilih repo, lalu isi:
   - **Main file path:** `app.py`
   - **Python version:** samakan dengan versi saat model dilatih
     (artefak ini dibuat dengan Python 3.14 dan scikit-learn 1.9.1)
3. Deploy.

Jika artefak model hilang, aplikasi menampilkan pesan
`Model belum tersedia. Jalankan: python src/train.py` — bukan error mentah.

## Disclaimer

`Hasil ini bukan diagnosis medis.`

Aplikasi ini dibuat untuk keperluan akademik dan demonstrasi algoritma, bukan
alat bantu diagnosis. Konsultasikan kondisi kesehatan kepada tenaga medis.