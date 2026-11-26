# Klasifikasi Diabetes: Decision Tree vs Random Forest - Design

Tanggal: 2026-11-26
Ukuran proyek: project (satu aplikasi, satu model, satu deploy)

## Intent dan alasan

Tugas akhir mata kuliah Matematika Diskrit: membuat machine learning berbasis
Decision Tree dan Random Forest menggunakan Python, lalu dideploy ke Streamlit.
Dataset: Pima Indians Diabetes Database (Kaggle), 768 baris, 8 fitur, 1 label.

Tujuan praktisnya: demo di depan dosen yang menunjukkan bahwa algoritmanya
benar-benar dipahami - bukan cuma `model.fit()` lalu menampilkan akurasi.
Aplikasi harus jalan di Streamlit Community Cloud, dan kode diserahkan ke
repo GitHub untuk dideploy manual oleh mahasiswa.

Pembanding: aplikasi kelompok lain (klasifikasi Dry Bean). Kami mengadopsi
kerangka 3 tab-nya, tetapi membedakan diri di tiga hal: input yang
dikelompokkan + rentang normal, prediksi yang menampilkan jalur keputusan
tree, dan evaluasi yang transparan soal kualitas data.

## Tujuan

- Model Decision Tree dan Random Forest terlatih pada data asli dan dibandingkan
  secara jujur (accuracy + F1, karena kelas tidak seimbang).
- Aplikasi Streamlit 3 tab: Prediksi, Evaluasi Model, Data & Metode.
- Prediksi menampilkan: label, probabilitas, suara mayoritas Random Forest, dan
  jalur keputusan Decision Tree untuk input tersebut.
- Evaluasi menampilkan: confusion matrix ternormalisasi, classification report,
  feature importance, struktur tree (slider kedalaman), perbandingan 8 vs 6 fitur.
- Struktur repo siap Streamlit Cloud (`app.py` di root).

## Bukan tujuan (non-goals)

- Bukan alat diagnosis medis. Tidak ada penyimpanan data pasien.
- Tidak ada database, login, atau backend.
- Tidak ada data sintetis / imputasi buatan sebagai bagian dari model utama.
- Tidak ada hyperparameter tuning berat (grid search besar) - cukup baseline
  + random search ringan agar waktu training wajar.

## Anti-goals (dianggap gagal walau teknisnya jalan)

- Data yang direkayasa agar akurasi terlihat lebih tinggi.
- Menampilkan akurasi saja tanpa F1 pada dataset tidak seimbang.
- Menghapus baris ber-0 secara massal sehingga dataset menyusut jauh.
- UI yang hanya "input -> yes/no" tanpa bukti algoritma.

## Batasan (constraints)

- Python target: 3.11 / 3.12 (Streamlit Cloud). Lingkungan lokal pengguna
  3.15.1 belum punya scikit-learn/streamlit - perlu venv terpisah.
- Perlu `model.joblib` di-commit agar app start instan di Cloud.
- Istilah: Bahasa Indonesia, istilah medis/teknis diberi padanan Inggris dalam
  kurung. Nama algoritma tetap Inggris.
- Data CDC (n=768) kecil; akurasi realistis ~74–80%, bukan 90%+.

## Data: temuan dan keputusan

Kolom: Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI,
DiabetesPedigreeFunction, Age, Outcome (1 = Diabetes).

Kondisi nyata file:
- 768 baris; 268 Diabetes, 500 Tidak (kelas tidak seimbang 35/65).
- Nilai 0 yang sebenarnya "tidak tercatat": SkinThickness 227 (29.6%),
  Insulin 374 (48.7%), BloodPressure 35 (4.6%), BMI 11 (1.4%), Glucose 5 (0.7%).
- Pregnancies = 0 adalah nilai nyata (tidak hamil), bukan missing.

Keputusan: 0 pada Glucose/BloodPressure/SkinThickness/Insulin/BMI diisi median.
Median dihitung dari data latih saja (tanpa label validation/test) untuk
mencegah data leakage. Pregnancies dan Age tidak disentuh.

Konsekuensi yang disadari: Insulin hampir 50% seragam setelah imputasi, sehingga
informasinya hancur. Karena itu proyek membandingkan dua konfigurasi fitur:
- 8 fitur (semua)
- 6 fitur (tanpa Insulin & SkinThickness)

Pemenang dipilih berdasarkan F1 validation, dan app menampilkan tabel
perbandingannya. Tidak ada nilai yang dikarang untuk mempercantik hasil.

## Pendekatan yang dipertimbangkan

1. **Meniru app referensi apa adanya (3 tab, semua chart bertumpuk).**
   Cepat, tapi visual rata dan tidak ada pembeda. Ditolak.
2. **Backend + API + frontend terpisah (FastAPI + frontend).**
   Lebih "modern", tetapi keluar dari permintaan tugas (Streamlit) dan menambah
   risiko deploy. Ditolak.
3. **Streamlit 3 tab, data asli, evaluasi via expander, prediksi menampilkan
   jalur tree.** Dipilih: sesuai tugas, pembeda jelas, risiko deploy rendah.
4. **(Dievaluasi lalu ditolak) Data sintetis untuk mengisi Insulin/SkinThickness.**
   Mengaburkan klaim ilmiah: akurasi mengukur data buatan sendiri, bukan data
   pasien. Ditolak secara sadar.

## Yang diputuskan pengguna

- Data asli saja. Tidak ada data sintetis.
- Pakai median untuk nilai 0 yang missing.
- Pendekatan (B): bandingkan 8 vs 6 fitur, laporkan pemenangnya.
- Bahasa Indonesia + istilah Inggris dalam kurung.
- Confusion matrix ternormalisasi, label "Diabetik"/"Non-Diabetik" (bukan 0/1).
- Evaluasi memakai expander (confusion matrix, classification report, feature
  importance, struktur tree dengan slider kedalaman, hyperparameter/CV).
- Deploy manual oleh mahasiswa dari repo GitHub.
- Tab 1 menampilkan hasil kedua model berdampingan (Decision Tree dan Random
  Forest), ukuran setara. Tidak ada model "pemenang" untuk verdict utama.
- Konfigurasi 8 vs 6 fitur adalah toggle yang bisa dipilih pengguna (bukan
  hanya keputusan tersembunyi). Default = konfigurasi dengan F1 validation
  lebih tinggi.
- Aplikasi yang dideploy TIDAK melatih ulang. Hanya memuat joblib ter-commit.
  Jika load gagal, tampilkan error jelas (bukan fallback training).

## Yang diputuskan builder (dapat dikoreksi)

- Split: train 70% / validation 15% / test 15%, stratified.
- Model A: `DecisionTreeClassifier(max_depth=4, min_samples_leaf=10,
  class_weight="balanced", random_state=42)`.
  Model B: `RandomForestClassifier(n_estimators=200, max_depth=8,
  min_samples_leaf=5, class_weight="balanced", random_state=42)`.
  Angka ini ringan dan stabil; bukan hasil tuning besar.
- Metrik utama F1 kelas Diabetik + akurasi; juga tampilkan CV 5-fold ringan.
- Artefak model: satu `.joblib` berisi dict (model DT, model RF, daftar fitur,
  nilai median train, metadata). Ukuran < 3 MB.
- `metrics.json` berisi semua angka untuk Tab 2, dihasilkan `train.py`.
- Tema: `.streamlit/config.toml` warna medis (teal/biru), font default.
- Bahasa kode (nama variabel/komentar): Inggris. Bahasa UI: Indonesia.
- Metrik headline: F1 kelas Diabetik (positif) + accuracy. Macro F1 juga
  disimpan di metrics.json untuk CV.
- Tabel 8 vs 6 fitur menampilkan angka validation (tempat pemilihan dilakukan);
  kartu metrik final menampilkan angka test, diberi label jelas "Testing Set".
- Contoh pasien diambil dari test set. Menampilkan satu baris test bukan
  leakage karena baris itu sudah selesai dievaluasi dan hanya dipakai di UI.
- `models/diabetes_models.joblib` = sumber kebenaran (kedua model × dua
  konfigurasi fitur, daftar fitur, median train, metadata versi). `metrics.json`
  ditulis `train.py` berdampingan, memuat field hash artefak agar app bisa
  mendeteksi metrics.json yang stale.
- Test set disimpan sebagai indeks tetap di joblib (bukan dihitung ulang saat
  runtime) agar split identik antara train.py dan app.py.
- requirements.txt mem-pin versi scikit-learn/pandas/numpy/matplotlib yang sama
  dengan saat artefak dibuat, agar `joblib.load` tidak pecah di Cloud.

## Struktur repo

```
projectakhir/
├── app.py                     # entry point Streamlit Cloud
├── requirements.txt
├── README.md                  # cara run lokal + cara deploy
├── .streamlit/config.toml
├── data/diabetes.csv          # dataset asli (768 baris)
├── models/
│   ├── diabetes_models.joblib
│   └── metrics.json
├── src/
│   ├── preprocess.py          # imputasi median, split, transform
│   ├── train.py               # training + eval 8 vs 6 fitur -> models/
│   ├── evaluate.py            # confusion matrix, report, importance
│   └── ui_components.py       # kartu metrik, panel hasil, styling
├── docs/superpowers/specs/    # dokumen ini
└── tests/
    └── test_pipeline.py       # cek imputasi, no-leak median, prediksi stabil
```

## Tab 1 - Prediksi

Layout dua kolom: kiri form, kanan hasil.

Form:
- Di atas form: radio "Konfigurasi Fitur: 6 fitur (Glukosa, BMI, ...) / 8 fitur
  (+ Insulin, SkinThickness)". Default mengikuti pemenang F1 validation.
  Mengganti radio mengubah field yang tampil dan model yang dipakai.
- Grup 1 "Hasil Laboratorium": Glukosa (Glucose), Tekanan Darah (BloodPressure),
  Indeks Massa Tubuh (BMI). Setiap slider menampilkan rentang normal di bawahnya.
- Grup 2 "Data Diri": Usia (Age), Jumlah Kehamilan (Pregnancies), Riwayat
  Keluarga (DiabetesPedigreeFunction).
- Jika konfigurasi 8 fitur aktif: Insulin/SkinThickness muncul di Grup 1 dengan
  checkbox "Saya tidak tahu" yang mengirim median (bukan 0). Jika 6 fitur,
  keduanya tidak ditampilkan.
- Tombol "Isi contoh pasien": memuat satu baris asli dari test set (`data`),
  jelas diberi label "contoh dari dataset, bukan pasien baru".

Hasil (kanan):
- Dua panel setara, berdampingan: Panel Decision Tree dan Panel Random Forest.
  Masing-masing berisi label ("Terindikasi Diabetes" merah / "Tidak Terindikasi
  Diabetes" hijau) dan probabilitas persen. Tidak ada panel yang lebih dominan.
- Di bawah panel Random Forest: "X dari 200 pohon memprediksi Diabetes".
- Di bawah panel Decision Tree: jalur keputusan untuk input itu, teks bertingkat:
  `Glukosa (Glucose) 148 > 127.5? -> Ya` / `└ BMI 33.6 > 30.85? -> Ya` /
  `  -> Diabetik`.
- Jika kedua model berbeda hasil, tampil satu baris netral: "Kedua model memberi
  hasil berbeda - bandingkan akurasi di tab Evaluasi Model."
- Disclaimer wajib: "Hasil ini bukan diagnosis medis."

## Tab 2 - Evaluasi Model

Selalu tampil di atas: dua kartu metrik (RF Accuracy/F1, DT Accuracy/F1) dan
tabel perbandingan 8 vs 6 fitur dengan penanda konfigurasi terpilih. Tabel
memakai angka validation dengan label "Validation Set"; kartu memakai angka
test dengan label "Testing Set".

Toggle "Konfigurasi Fitur: 6 / 8" di bagian atas Tab 2; nilai yang dipilih
disimpan di session state sehingga Tab 1 dan Tab 2 konsisten.

Expander:
1. Perbandingan Fitur 8 vs 6 (tabel + bar chart F1).
2. Confusion Matrix - toggle "Ternormalisasi / Jumlah asli", DT dan RF
   berdampingan, sumbu berlabel Diabetik / Non-Diabetik.
3. Classification Report - precision/recall/F1 per kelas, dua model.
4. Feature Importance - DT dan RF, diurutkan.
5. Struktur Decision Tree - slider kedalaman 2–5, gambar via
   `sklearn.tree.plot_tree` dirender ke matplotlib lalu `st.pyplot`.
6. Hyperparameter & Cross-Validation - isi parameter, hasil 5-fold CV.

## Tab 3 - Data & Metode

- Ringkasan dataset: 768 pasien, 268 Diabetik / 500 Non-Diabetik, rasio kelas.
- Tabel masalah data: kolom, jumlah nilai 0, persen, tindakan (median /
  dibiarkan). Termasuk catatan bahwa Pregnancies=0 adalah nilai nyata.
- Penjelasan pipeline 5 langkah, termasuk alasan median dari train split saja.
- Penjelasan mengapa 6 fitur bisa menang (informasi Insulin hancur karena
  imputasi) - ditulis sebagai temuan, bukan kegagalan.

## Cara verifikasi

- `pytest tests/` lulus.
- `python src/train.py` menghasilkan `models/*` tanpa error, dan mencetak F1
  test kedua konfigurasi.
- `streamlit run app.py` jalan lokal; ketiga tab dapat dibuka; prediksi
  mengembalikan dua panel (DT & RF) + probabilitas + jalur tree.
- Toggle 6/8 fitur mengubah field form dan angka metrik secara konsisten.
- `model.joblib` dapat dimuat ulang di proses baru (simulasi Cloud restart),
  dan app tidak pernah memanggil `fit()`.
- requirements.txt cukup untuk install bersih di Python 3.12.