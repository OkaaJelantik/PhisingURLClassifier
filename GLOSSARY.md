# Klasifikasi URL Phishing

Istilah domain untuk proyek klasifikasi biner website phishing vs legitimate berdasarkan fitur karakteristik web.

## Language

**Data mentah**:
Berkas `dataset/phishing.csv` sebagaimana diterima dari Kaggle/UCI, tidak pernah diubah oleh workflow.
_Avoid_: data asli, raw dataset, data kotor

**Pola fitur**:
Kombinasi nilai seluruh fitur pada satu baris data, tanpa memperhatikan label.
_Avoid_: vektor fitur, instance, duplikat baris

**Pola konflik**:
Pola fitur yang muncul dengan lebih dari satu label `class` di data mentah.
_Avoid_: label noise, data rusak, inkonsistensi

**Data bersih**:
Hasil preprocessing: satu baris per pola fitur dengan label suara terbanyak, pola seri dibuang, kolom `Index` dibuang.
_Avoid_: data siap latih, processed data, data dedupe

**Preprocessing**:
Tahap yang memvalidasi skema data mentah lalu membentuk data bersih tanpa mengubah data mentah.
_Avoid_: pembersihan data, feature engineering

**Split**:
Pembagian data bersih menjadi train, validation, dan test secara terstratifikasi dan deterministik.
_Avoid_: pembagian data, sampling

**Test terkunci**:
Himpunan test yang hanya dipakai pada evaluasi akhir setelah semua keputusan model selesai.
_Avoid_: holdout set, data uji rahasia

**Model kandidat**:
Model yang diuji dalam proses seleksi; saat ini Dummy, Random Forest, dan SVM.
_Avoid_: model pembanding, algoritma

**Model terpilih**:
Model kandidat dengan performa validasi terbaik yang dikunci sebelum evaluasi test.
_Avoid_: model terbaik, best model

**Artefak tahap**:
Keluaran yang ditulis sebuah tahap dan dibaca tahap berikutnya, tersimpan di `artifacts/` di luar data mentah, misalnya `preprocessed.csv`, `train.csv`, `validation.csv`, `test.csv`, `evaluate_metrics.json`, dan `predictions.csv`; plot evaluasi ditulis ke `output/`.
_Avoid_: output, hasil sementara

**Manifest run**:
Catatan satu eksekusi workflow di `artifacts/manifest.json` yang memuat konfigurasi, seed, versi, dan sidik jari artefak.
_Avoid_: log, metadata, laporan run

**Profil sampel**:
Baris pada `samples/profiles.csv` berisi kolom identitas `profile` dan 30 fitur; kolom `class` opsional dipakai sebagai `true_class`. Saat ini tiga profil: `Phising32Source` (`-1`), `ISA` (`1`), dan `phishunt` (`-1`).
_Avoid_: data baru sintetis, sampel palsu

**Hasil prediksi**:
Artefak `artifacts/predictions.csv` dengan kolom `profile`, `true_class`, `predicted_code`, `predicted_label`, dan `correct`.
_Avoid_: output model, tebakan
