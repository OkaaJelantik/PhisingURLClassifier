# PRD: Proyek Klasifikasi Deteksi Website Phishing (Matkul Kecerdasan Tiruan)

## Problem & Evidence
* **Masalah:** Perlu membangun pipeline Machine Learning klasifikasi end-to-end berbasis Python dan laporan sederhana untuk tugas besar mata kuliah Kecerdasan Tiruan, mengacu pada struktur dasar skrip contoh dosen (`regresi3.py`) namun diadaptasi dari Regresi ke Klasifikasi.
* **Bukti / Referensi:**
    * Instruksi tugas: bebas memilih prediksi/klasifikasi, dataset dari Kaggle, laporan sederhana, demo 1 minggu pasca-UAS.
    * Baseline kode: `regresi3.py` (7 tahap: load data, split fitur/target, train/test split 80/20, training, evaluasi, prediksi data baru, visualisasi grafik).

## Workflow & Agent Steps
Pemetaan langkah kerja ke dalam *bucket*:
* **Human:** Mengunduh dataset `.csv` dari Kaggle, menentukan judul final di list kelas, melakukan review akhir, dan mendemokan program.
* **Plain Code:** Eksekusi preprocessing (validasi skema + dedupe pola fitur), split 70/15/15, tuning model (`RandomForestClassifier` & `SVC`), training, kalkulasi metrik, prediksi profil sampel dari CSV, dan rendering grafik.
* **AI Agent:**
1. Inspeksi skema dataset `.csv` (cek tipe data, *missing values*, distribusi kelas target).
2. Menulis paket Python modular `src/phishing/` dengan CLI per tahap (`preprocess`, `split`, `train`, `evaluate`, `predict`, `run`).
3. Menjalankan workflow dan memverifikasi artefak tahap, manifest, metrik, serta file gambar grafik.
4. Menyelaraskan notebook demo `src/demo.ipynb` agar memanggil library `phishing` yang sama dengan CLI; `src/pipeline.py` lama sudah dipensiunkan dan dihapus.

## Inputs & Data Sources

| Sumber Data | Hak Akses | Keterangan |
| --- | --- | --- |
| `dataset/phishing.csv` | **Read-only** | Dataset tabular dari Kaggle. Tidak boleh dimodifikasi langsung. |
| `regresi3.py` | **Read-only** | Referensi alur dan gaya penulisan kode dosen.|
| `src/` & `output/` | **Write** | Direktori khusus untuk paket Python `src/phishing/`, notebook `src/demo.ipynb`, grafik (`.png`), dan draf laporan (`.md`). |
| `configs/` & `artifacts/` | **Write** | Konfigurasi workflow dan artefak tahap (tidak di-commit). |
| `samples/profiles.csv` | **Write** | Input 3 profil sampel untuk tahap prediksi. |


## Tools
* Devenv (prefered) atau UV

## Success Criteria (Evals & Rubric)
Agent dinyatakan **LULUS** hanya jika seluruh cek *Yes/No* berikut bernilai **YES** pada eksekusi aktual:
* [ ] Skrip berjalan dari awal hingga akhir tanpa *error* atau *warning* fatal (`exit code 0`).
* [ ] Preprocessing memvalidasi skema (kolom, domain fitur `{-1,0,1}`, target `{-1,1}`, missing value), membuang `Index`, lalu melakukan dedupe per pola fitur dengan label suara terbanyak; pola seri dibuang.
* [ ] Data bersih dibagi terstratifikasi 70% latih / 15% validation / 15% test dengan `random_state=42`; test hanya dipakai pada evaluasi akhir.
* [ ] Tuning hyperparameter memakai `GridSearchCV` 5-fold di train; model dipilih berdasarkan F1 kelas phishing di validation dengan accuracy sebagai tie-break, lalu di-refit di train+validation.
* [ ] Melatih dan membandingkan minimal 2 model: `RandomForestClassifier` dan `SVC` (Support Vector Machine).
* [ ] Menampilkan ringkasan metrik evaluasi di terminal (*Accuracy*, *Precision*, *Recall*, *F1-Score*, *Confusion Matrix*) dan menyimpan metrik lengkap termasuk `classification_report` di `artifacts/evaluate_metrics.json`.
* [ ] Menyertakan uji coba prediksi pada minimal 3 sampel data baru yang dibaca dari `samples/profiles.csv` (mensimulasikan blok `# 6. PREDIKSI DATA BARU` di `regresi3.py`).
* [ ] Menghasilkan 3 file visualisasi `.png` yang tersimpan di `output/`: (1) *Confusion Matrix* untuk model terpilih, (2) Grafik batang perbandingan akurasi Random Forest vs SVM, (3) *Feature importance* Random Forest.
* [ ] Setiap tahap menulis artefak di `artifacts/` dan manifest run (konfigurasi, seed, versi, hash) sesuai `configs/train.toml`.
* [ ] Pytest (dev dependency) lulus untuk invariant unit dan e2e CLI fixture kecil.
* [ ] Notebook demo `src/demo.ipynb` memanggil library `phishing` yang sama dengan CLI (bukan `src/pipeline.py` lama) dan memakai `configs/train.toml`.

## Budget & Retry Caps
* **Batas Percobaan (*Retry Cap*):** Maksimal **3 kali percobaan** per *error* saat debugging skrip Python. Jika gagal 3 kali berturut-turut, hentikan eksekusi dan eskalasi ke Owner.

## Never (Guardrails)
* **Dilarang** mengubah, menimpa, atau menghapus file mentah `dataset/phishing.csv` maupun `regresi3.py`.
* **Dilarang** mengarang (*hallucinate*) angka akurasi, metrik, atau hasil prediksi di dalam laporan tanpa menjalankan skrip terlebih dahulu.
* **Dilarang** menginstal dependensi sistem global atau paket berat di luar kebutuhan proyek (`pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`, serta `jupyterlab`, `ipykernel`, `nbconvert` untuk notebook demo); `pytest` hanya sebagai dev dependency.
* **Dilarang** menambahkan arsitektur *Deep Learning* (TensorFlow/PyTorch) atau antarmuka web (Streamlit/Flask) yang tidak diminta dalam spesifikasi tugas.

## Hand Back When (Escalation Rules)
Agent wajib **berhenti** dan mengembalikan kendali ke Owner jika:
1. **File tidak ditemukan / skema ambigu:** File `.csv` tidak ada di direktori `dataset/`, atau kolom target tidak jelas mana yang merepresentasikan label phishing/legitimate.
2. **Anomali data ekstrem:** Ditemukan *missing values* > 20% pada dataset atau *class imbalance* > 90:10 yang membutuhkan keputusan teknik *resampling*.
3. **Gagal eksekusi berulang:** Skrip gagal dijalankan setelah 3 kali perbaikan (*retry cap* tercapai).
4. **Performa model anomali:** Akurasi kedua model < 70% atau tepat 100% (indikasi *data leakage* pada fitur target).

## Approvals (Human-in-the-Loop)
* **Checkpoint 1 (Setelah Inspeksi Data):** Owner menyetujui daftar kolom fitur ($X$), kolom target ($y$), dan langkah preprocessing sebelum agent menulis kode training.
* **Checkpoint 2 (Final):** Owner meninjau kode, grafik `.png`, dan isi `laporan.md` sebelum dikumpulkan/didemokan.

## Out of Scope
* Pembuatan aplikasi web/GUI atau deployment model ke server.
* Scraping data URL phishing secara *real-time* dari internet.
* Pembuatan slide presentasi (kecuali diminta terpisah setelah laporan disetujui).

## Monitoring & Iteration
* Setiap kali dataset diganti atau hyperparameter diubah, agent wajib menjalankan ulang seluruh workflow (`uv run python -m phishing run`) dan memverifikasi ulang seluruh poin pada bagian **Success Criteria (Evals & Rubric)** agar angka di laporan tetap sinkron dengan kode.
