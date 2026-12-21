# Klasifikasi URL Phishing Menggunakan Algoritma Random Forest Classifier Berdasarkan Karakteristik Fitur Web

## BAB 1 PENDAHULUAN

### 1.1 Latar Belakang dan Tujuan
Tugas besar ini memilih proses klasifikasi (bukan regresi) untuk membedakan website **Phishing** (`-1`) dan **Legitimate** (`1`). Pipeline Machine Learning klasifikasi biner end-to-end diadaptasi dari struktur 7 tahap skrip referensi dosen (`regresi3.py`): pemuatan data, pemisahan fitur/target, pembagian data 80/20, pelatihan model, evaluasi metrik, prediksi data baru, dan visualisasi grafik.

**Tujuan metode yang dipilih.** Penelitian tidak hanya berangkat dari masalah (phishing), tetapi juga dari pemilihan metode terbaik. Berdasarkan pengujian awal pada codebase ini, **Random Forest** memberikan performa lebih baik dibanding **SVM** pada dataset yang sama. Karena itu judul final proyek mengarah ke Random Forest, dengan SVM sebagai pembanding dan Dummy sebagai baseline. Meski demikian, spesifikasi proyek tetap netral dan mewajibkan perbandingan minimal dua model, sehingga Random Forest tidak dianggap unggul tanpa bukti.

### 1.2 Dataset dan Sumbernya
Dataset adalah `dataset/phishing.csv` (read-only), berisi **11.054 baris** dan 32 kolom awal tanpa nilai kosong. Dataset ini byte-identik dengan Kaggle `eswarchandt/phishing-website-detector` v3, turunan dari dataset UCI "Phishing Websites" (DOI 10.24432/C51W2X, CC BY 4.0). Karena itu sitasi UCI dicantumkan sebagai sumber asli. Data berasal dari karakteristik web yang sudah diekstrak, bukan scraping URL real-time.

## BAB 2 METODOLOGI

### 2.1 Fitur, Target, dan Pemisahan Data
- Kolom `Index` dibuang karena hanya nomor urut baris dan berpotensi menimbulkan *data leakage*.
- **X** adalah **30 fitur numerik diskrit** bernilai `{-1, 0, 1}` (`UsingIP` hingga `StatsReport`).
- **y** adalah kolom `class`, dengan komposisi:
  - `1` **Legitimate**: 6.157 baris (55,70%)
  - `-1` **Phishing**: 4.897 baris (44,30%)
- Data dibagi dengan `train_test_split` rasio **80% latih (8.843 baris)** dan **20% tes (2.211 baris)**, `random_state=42`, serta `stratify=y`.
- `StandardScaler` hanya di-fit di dalam `Pipeline` SVC; Random Forest tidak memerlukan penskalaan.

### 2.2 Model dan Validasi
Tiga model dievaluasi pada data uji yang sama dan divalidasi dengan 5-Fold `StratifiedKFold` pada data latih:
1. **Baseline (`DummyClassifier`, `strategy="most_frequent"`)** — pembanding minimum, selalu menebak kelas mayoritas.
2. **Random Forest (`RandomForestClassifier`, `n_estimators=100, random_state=42`)** — model ansambel pohon keputusan.
3. **SVM (`Pipeline(StandardScaler(), SVC(kernel="rbf", random_state=42))`)** — Support Vector Machine dengan kernel RBF.

Metrik yang dibandingkan: accuracy data uji, accuracy 5-fold CV, accuracy data latih, overfit gap, accuracy pada pola *seen*/*unseen*, F1-macro, classification report, dan confusion matrix.

## BAB 3 PEMBAHASAN

### 3.1 Hasil Running
Seluruh angka berikut berasal dari eksekusi aktual `src/pipeline.py` (self-check lulus).

| Model | Test Accuracy | 5-Fold CV Accuracy | Train Accuracy | Overfit Gap | Seen Acc (1.436 baris) | Unseen Acc (775 baris) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline (Dummy) | 55,72% | 55,69% ± 0,02% | 55,69% | -0,0000 | 63,44% | 41,42% |
| **Random Forest** | **97,38%** | **97,09% ± 0,31%** | 99,10% | 0,0200 | **97,77%** | **96,65%** |
| SVM (SVC) | 96,02% | 94,59% ± 0,77% | 95,60% | 0,0101 | 96,38% | 95,35% |

- **CV F1-Macro:** Random Forest = **0,9705**; SVM = **0,9451**; Dummy = **0,3577**.
- Overfit gap kedua model jauh di bawah ambang peringatan 0,05.

**Random Forest (model terbaik, akurasi 97,38%).** Pada data tes 2.211 baris:
- Phishing (`-1`, support 979): Precision 0,98; Recall 0,96; F1 0,97.
- Legitimate (`1`, support 1.232): Precision 0,97; Recall 0,98; F1 0,98.
- Confusion matrix (baris aktual `[-1, 1]`, kolom prediksi `[-1, 1]`): `[[940, 39], [19, 1213]]` — 39 situs phishing lolos sebagai legitimate dan 19 situs aman ditandai phishing.

**SVM (akurasi 96,02%).** Confusion matrix `[[921, 58], [30, 1202]]`; Phishing precision 0,97, recall 0,94, F1 0,95; Legitimate precision 0,95, recall 0,98, F1 0,96.

**Visualisasi.** Confusion matrix Random Forest tersimpan di `output/confusion_matrix_best.png` dan grafik batang perbandingan akurasi di `output/model_comparison.png`.

### 3.2 Prediksi 3 Sampel Data Baru
Dengan model terbaik (Random Forest):

| Profil Sampel | Prediksi Kode | Prediksi Label |
| --- | ---: | --- |
| Website Aman (HTTPS valid, domain tua, trafik tinggi) | `1` | **Legitimate** |
| Website Phishing Tipikal (IP di URL, tanpa HTTPS, domain baru, anchor mencurigakan) | `-1` | **Phishing** |
| Website Borderline (HTTPS meragukan, subdomain berlebih, trafik sedang) | `-1` | **Phishing** |

### 3.3 Apakah Error Sudah Cukup?
Dataset memiliki **5.785 pola fitur unik** dari 11.054 baris; **5.269 baris (47,7%)** merupakan duplikat pola. Pada 2.211 baris tes, **1.436 baris** sudah pernah terlihat di data latih (*seen*) dan **775 baris (35,1%)** adalah pola baru (*unseen*).

Hasil pada pola baru menunjukkan model tidak sekadar menghafal: Random Forest mencapai **96,65%** dan SVM **95,35%** pada subset *unseen* (Dummy 41,42%). Error yang tersisa (sekitar 2,6% data tes, sebagian besar 39 phishing yang lolos) dinilai **sudah cukup** untuk tujuan tugas besar ini; tidak ada eksperimen tambahan wajib (menambah data, split berbeda, atau model lain) sebelum laporan final. Bila diperlukan perbaikan lanjutan, langkah tersebut ada di luar scope laporan ini.

### 3.4 Keterbatasan
- Dataset bersifat statis dan sudah diekstrak; akurasi di dunia nyata bergantung pada kualitas ekstraksi fitur URL sebelum masuk ke model.
- Banyak baris duplikat pola, dan terdapat 64 pola fitur dengan label bertentangan; keduanya menjadi batas atas akurasi yang wajar.
- "Real time" dalam konteks ini berarti evaluasi berulang saat eksperimen, bukan prediksi real-time URL dari internet (prediksi real-time tetap out of scope).
- Laporan ini tidak mencakup perubahan kode pipeline, dataset, atau model.

### 3.5 Cara Menjalankan
Lingkungan resmi: **UV**.
1. Pasang dependensi (sekali saja): `uv sync`
2. Jalankan pipeline dan self-check: `uv run python src/pipeline.py`
3. Buka notebook demo interaktif: `uv run jupyter lab src/demo.ipynb`
