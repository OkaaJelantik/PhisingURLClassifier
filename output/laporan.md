# Laporan Tugas Besar Kecerdasan Tiruan: Klasifikasi Deteksi Website Phishing

## 1. Pendahuluan & Tujuan
Proyek ini membangun *pipeline* Machine Learning klasifikasi biner *end-to-end* untuk mendeteksi website **Phishing** (`-1`) versus **Legitimate** (`1`). Alur program mengadaptasi struktur 7 tahap dari skrip referensi dosen ([regresi3.py](../regresi3.py))—mulai dari pemuatan data, pemisahan fitur/target, pembagian data 80/20, pelatihan model, evaluasi metrik, prediksi data baru, hingga visualisasi grafik—dengan tambahan validasi ketat agar bebas *data leakage*.

## 2. Dataset & Preprocessing
* **Sumber Data:** `dataset/phishing.csv` (*read-only*), berisi **11.054 baris** dan 32 kolom awal tanpa nilai kosong (*missing values* = **0**).
* **Pemisahan Fitur ($X$) dan Target ($y$):**
  * Kolom `Index` dibuang karena hanya berupa nomor urut baris dan berpotensi menimbulkan *data leakage*.
  * **$X$:** **30 fitur numerik diskrit** bernilai `{-1, 0, 1}` (`UsingIP` hingga `StatsReport`).
  * **$y$:** Kolom `class` dengan distribusi kelas relatif seimbang:
    * `1` (**Legitimate**): **6.157 baris** (55,70%)
    * `-1` (**Phishing**): **4.897 baris** (44,30%)
* **Pembagian Data (*Train/Test Split*):** Menggunakan `train_test_split` dengan rasio **80% latih (8.843 baris)** dan **20% tes (2.211 baris)**, `random_state=42`, serta `stratify=y` agar proporsi kelas tetap terjaga.
* **Penskalaan Fitur:** `RandomForestClassifier` tidak memerlukan penskalaan, sedangkan `SVC` dibungkus dalam `Pipeline([("scaler", StandardScaler()), ("svc", SVC(...))])` sehingga `StandardScaler` hanya di-*fit* pada data latih di setiap lipatan validasi maupun pelatihan akhir (*zero leakage*).

## 3. Pemodelan & Validasi
Tiga model dievaluasi pada data uji yang sama serta divalidasi dengan **5-Fold `StratifiedKFold`** pada data latih:
1. **Baseline (`DummyClassifier`, `strategy="most_frequent"`):** Pembanding minimum (selalu menebak kelas mayoritas `Legitimate`).
2. **Random Forest (`RandomForestClassifier`, `n_estimators=100, random_state=42`):** Model ansambel berbasis pohon keputusan.
3. **SVM (`Pipeline(StandardScaler(), SVC(kernel="rbf", random_state=42))`):** Support Vector Machine dengan kernel RBF dan fitur terstandarisasi.

## 4. Hasil Evaluasi & Visualisasi

### Ringkasan Perbandingan Model
| Model | Test Accuracy | 5-Fold CV Accuracy | Train Accuracy | Overfit Gap | Seen Acc (1.436 baris) | Unseen Acc (775 baris) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline (Dummy) | 55,72% | 55,69% ± 0,02% | 55,69% | -0,0000 | 63,44% | 41,42% |
| **Random Forest** | **97,38%** | **97,09% ± 0,31%** | 99,10% | 0,0200 | **97,77%** | **96,65%** |
| SVM (SVC) | 96,02% | 94,59% ± 0,77% | 95,60% | 0,0101 | 96,38% | 95,35% |

* **CV F1-Macro:** Random Forest = **0,9705** | SVM (SVC) = **0,9451** | Baseline (Dummy) = **0,3577**.
* Kedua model utama jauh melampaui baseline (97,38% dan 96,02% vs 55,72%) dan memiliki *overfit gap* yang aman (`0,0200` dan `0,0101`, keduanya jauh di bawah ambang peringatan `0,05`).

### Detail Classification Report & Confusion Matrix (Data Tes: 2.211 Baris)

**Random Forest (Model Terbaik — Akurasi 97,38%):**
* **Phishing (`-1`, support 979):** Precision = `0,98`, Recall = `0,96`, F1-Score = `0,97`
* **Legitimate (`1`, support 1.232):** Precision = `0,97`, Recall = `0,98`, F1-Score = `0,98`
* **Confusion Matrix** (`baris = aktual [-1, 1]`, `kolom = prediksi [-1, 1]`):
  * `[[940, 39], [19, 1213]]` (hanya 39 situs phishing lolos sebagai legitimate, dan 19 situs aman salah ditandai phishing).

**SVM / SVC (Akurasi 96,02%):**
* **Phishing (`-1`, support 979):** Precision = `0,97`, Recall = `0,94`, F1-Score = `0,95`
* **Legitimate (`1`, support 1.232):** Precision = `0,95`, Recall = `0,98`, F1-Score = `0,96`
* **Confusion Matrix** (`baris = aktual [-1, 1]`, `kolom = prediksi [-1, 1]`):
  * `[[921, 58], [30, 1202]]`.

### Visualisasi
1. **Confusion Matrix Model Terbaik (Random Forest):** ![Confusion Matrix Random Forest](confusion_matrix_best.png)
2. **Perbandingan Akurasi Random Forest vs SVM:** ![Perbandingan Akurasi](model_comparison.png)

## 5. Analisis Kejenuhan Dataset (*Unseen-Pattern Diagnostic*)
Inspeksi skema menunjukkan bahwa dari 11.054 baris data, hanya terdapat **5.785 pola fitur unik**; sebanyak **5.269 baris (47,7%)** memiliki kombinasi 30 fitur yang identik dengan baris lain. Kondisi ini wajar pada dataset UCI Phishing karena URL yang berbeda dapat menghasilkan vektor indikator `{-1, 0, 1}` yang sama persis.

Untuk memastikan akurasi tinggi bukan sekadar hasil hafalan pola berulang di *training set*, dilakukan pemisahan diagnostik pada 2.211 baris data tes:
* **1.436 baris** memiliki pola fitur yang sudah pernah muncul di data latih (*seen*).
* **775 baris (35,1%)** memiliki kombinasi 30 fitur yang sama sekali belum pernah muncul di data latih (*unseen*).

Hasilnya menunjukkan kedua model tetap mampu melakukan generalisasi dengan sangat baik pada 775 pola baru tersebut: **Random Forest meraih 96,65%** dan **SVM meraih 95,35%** (dibandingkan baseline Dummy sebesar 41,42% pada subset *unseen*). Meskipun demikian, di dunia nyata akurasi tetap bergantung pada kualitas ekstraksi fitur URL sebelum masuk ke model.

## 6. Uji Prediksi 3 Sampel Data Baru
Menggunakan model terbaik (**Random Forest**), dilakukan simulasi prediksi pada 3 profil website baru:

| Profil Sampel | Prediksi Kode | Prediksi Label |
| --- | ---: | --- |
| Website Aman (HTTPS valid, domain tua, trafik tinggi) | `1` | **Legitimate** |
| Website Phishing Tipikal (IP di URL, tanpa HTTPS, domain baru, anchor mencurigakan) | `-1` | **Phishing** |
| Website Borderline (HTTPS meragukan, subdomain berlebih, trafik sedang) | `-1` | **Phishing** |

## 7. Kesimpulan & Cara Menjalankan
* **Kesimpulan:** Model **Random Forest** dipilih sebagai model terbaik dengan akurasi uji **97,38%**, F1-Score kelas Phishing **0,97**, *overfit gap* rendah (**0,0200**), serta akurasi pada pola *unseen* sebesar **96,65%**, mengungguli **SVM (96,02%)** dan **Baseline Dummy (55,72%)**.
* **Cara Menjalankan Program & Demo:**
  1. Masuk ke lingkungan terisolasi: `devenv shell`
  2. Jalankan pipeline & self-check via terminal: `devenv shell -- python src/pipeline.py`
  3. Buka notebook demo interaktif: `devenv shell -- jupyter lab src/demo.ipynb`
