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
Artefak `artifacts/predictions.csv` dengan kolom `profile`, `true_class`, `predicted_code`, `predicted_label`, `correct`, dan skor phishing.
_Avoid_: output model, tebakan

**Skor phishing**:
Tingkat keyakinan model bahwa satu profil termasuk phishing; dipakai untuk memeringkat prediksi dan menghitung average precision.
_Avoid_: probabilitas, confidence, peluang

**Average precision (mAP)**:
Ringkasan kurva precision–recall kelas phishing; pada klasifikasi biner proyek ini disebut mAP.
_Avoid_: AUC-PR, PR-AUC

**Kriteria penerimaan**:
Ambang batas metrik yang ditetapkan Owner untuk menyatakan hasil evaluasi sudah cukup; hasil di bawah ambang dinyatakan belum cukup dan menjadi dasar iterasi.
_Avoid_: threshold, target akurasi, standar bukti

**Riwayat run**:
Catatan permanen setiap run eksperimen (konfigurasi, model, metrik) yang tidak tertimpa run berikutnya.
_Avoid_: log, history, arsip

**Perbandingan run**:
Menyandingkan metrik beberapa run eksperimen untuk menilai apakah perubahan split, seed, atau model memperbaiki error sebelumnya.
_Avoid_: benchmark, komparasi model

**Prediksi profil tunggal**:
Prediksi atas satu baris profil yang 30 fiturnya sudah tersedia, tanpa mengambil fitur dari URL secara langsung.
_Avoid_: prediksi real-time, scraping
