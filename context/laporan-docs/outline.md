# OUTLINE LAPORAN (FINAL)

Keputusan Owner pada wayfinding map #1. Hanya untuk sesi laporan; jangan dipakai di sesi development.

## Struktur: 3 bab

1. **Pendahuluan**
   - Latar belakang masalah + tujuan metode yang dipilih (bukan hanya permasalahan).
   - Alasan memilih Random Forest (hasil pengujian codebase lebih baik dari SVM); RF = model utama, SVM = pembanding, Dummy = baseline.
   - Deskripsi singkat dataset + sitasi UCI "Phishing Websites" (DOI 10.24432/C51W2X, CC BY 4.0); `dataset/phishing.csv` turunan Kaggle `eswarchandt/phishing-website-detector` v3.
2. **Metodologi**
   - Umum, tanpa teori. Cakup akses/fitur/target, split 80/20 `random_state=42` + `stratify=y`, `StandardScaler` hanya di Pipeline SVC, 5-fold `StratifiedKFold`, model yang dibandingkan, metrik.
3. **Pembahasan**
   - Hasil running: tabel ringkas perbandingan model (Dummy/RF/SVM: test acc, CV, train acc, overfit gap, seen, unseen), classification report + confusion matrix RF (ringkas; tabel per-kelas tidak perlu semua model), grafik PNG.
   - Prediksi 3 sampel data baru.
   - Penilaian eksplisit: apakah error sudah cukup atau perlu perbaikan (tambah data, split berbeda, model lain lalu uji ulang) — konteks "real time" = evaluasi berulang saat eksperimen; prediksi real-time tetap out of scope.
   - Keterbatasan: 47,7% baris duplikat pola, 64 pola konflik label, kualitas ekstraksi fitur URL.
   - Cara menjalankan (lingkungan UV): `uv sync`, `uv run python src/pipeline.py`, `uv run jupyter lab src/demo.ipynb`.

## Aturan isi

- Angka **hanya** dari run aktual `src/pipeline.py`; jalankan ulang dan tulis ulang angka bila pipeline berubah. Jangan mengarang angka.
- Bahasa Indonesia, sederhana.
- Sitasi UCI wajib; dataset read-only.

## Di luar scope laporan

- Perubahan kode pipeline, dataset, atau model.
