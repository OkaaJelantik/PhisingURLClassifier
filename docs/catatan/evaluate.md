# Catatan evaluate

Catatan pendukung untuk tahap `evaluate` (keputusan desain ada di
[ADR 0005](../adr/0005-cakupan-evaluasi.md)). Halaman ini menjelaskan apa yang
dilakukan evaluasi akhir, kenapa, dan apa yang ingin dicapai — terutama
menjawab pertanyaan: setelah testing, seberapa baik hasilnya dan berapa
error yang tersisa.

Sumber angka: `artifacts/evaluate_metrics.json` dan
`artifacts/manifest.json` (hasil run terakhir, seed 42).

## Logging evaluate

Tahap `evaluate` menulis catatan eksekusi Markdown ke
`artifacts/log/evaluate-YYYY-MM-DD.md` (satu blok per run di tanggal yang
sama, dipisah `---`). Isinya: waktu eksekusi, hash konfigurasi, model terpilih,
jumlah baris, tabel metrik test (accuracy, precision/recall/F1, ROC-AUC, mAP,
CV), confusion matrix, McNemar, dan hash hasil. Path log tercatat di
`evaluate_metrics.json` (`log_path`).

Jejak lainnya:
- `artifacts/evaluate_metrics.json` — seluruh metrik, confusion matrix,
  average precision, ROC-AUC, McNemar, importance fitur, interval Wilson;
- `artifacts/manifest.json` — entri tahap `evaluate` (termasuk
  `test_read=true`, `test_locked=true`).

## Apa yang dilakukan

Model terpilih (`model_selected.pkl`) diuji **sekali** pada test terkunci
`dataset/split/test/test.csv` (866 baris: 446 phishing, 420 legitimate).
Tidak ada tuning atau pemilihan ulang di tahap ini.

Keluaran tahap:

- Metrik kelas phishing (`-1`): precision 0,9616, recall 0,9552, F1 0,9584.
- Metrik kelas legitimate (`1`): precision 0,9527, recall 0,9595, F1 0,9561.
- Accuracy 0,9573 (interval kepercayaan Wilson 95%: 0,9417–0,9688).
- Confusion matrix: TP 426, FN 20, FP 17, TN 403.
- **Average precision (mAP) kelas phishing: 0,9910** — model terpilih
  (Random Forest); SVM 0,9935. **ROC-AUC phishing 0,9930**.
- CV 5-fold di train: accuracy 0,9577 ± 0,0056, F1 phishing 0,9587 ± 0,0053.
- McNemar Random Forest vs SVM di test (subset phishing, 446 baris):
  b=4, c=7, p-value exact 0,5488 → perbedaan tidak signifikan secara statistik.
- Importance fitur (RF): `HTTPS` 0,324, `AnchorURL` 0,243, `SubDomains` 0,056,
  `PrefixSuffix-` 0,054, `WebsiteTraffic` 0,053 (10 fitur teratas ≈ 0,859).

Artefak: `artifacts/evaluate_metrics.json`, plot di `output/`
(`confusion_matrix_best.png`, `model_comparison.png`, `feature_importance.png`),
dan entri tahap `evaluate` di `artifacts/manifest.json`.

## Kenapa evaluasi seperti ini

1. **Test dipakai sekali di akhir.** Model dipilih di validation; test hanya
   mengukur generalisasi, bukan untuk memilih model ulang.
2. **Bukan hanya accuracy.** Karena kelas phishing yang dikejar, precision,
   recall, F1, ROC-AUC, dan average precision dilaporkan per kelas.
3. **Skor keyakinan per profil.** Setiap prediksi punya `phishing_score`
   (0..1) agar bisa dimasukkan ke keputusan penerimaan/penolakan, bukan sekadar
   label biner.
4. **Pembandingan antar-model diuji statistik.** McNemar memperlihatkan apakah
   selisih RF vs SVM di test nyata atau kebetulan.

## Apakah error 4,3% sudah cukup?

Dari 866 data test, 37 salah klasifikasi (20 phishing lolos, 17 situs sah
ditandai phishing) = 4,27% error. Angka ini di atas 95% pada semua metrik utama.
Untuk lebih yakin, langkah yang sudah tersedia:

- **Ulangi dengan seed/split berbeda** untuk melihat stabilitas (lihat
  [ADR 0010](../adr/0010-riwayat-run-dan-perbandingan-multi-seed.md); riwayat
  run append-only dan perintah `compare` multi-seed).
- **Bandingkan error dengan run sebelumnya** memakai riwayat run yang sama.
- **Tambah data berlabel baru** masih di luar cakupan karena data mentah
  read-only dan belum ada sumber data baru.

## Capaian yang dituju

| Target | Status |
|---|---|
| Metrik lengkap per kelas | terpenuhi — precision/recall/F1 per kelas |
| mAP / average precision dilaporkan | terpenuhi — 0,9910 phishing |
| Confusion matrix dan plot | terpenuhi — `output/confusion_matrix_best.png` |
| Test terkunci dipakai sekali | terpenuhi — self-check `test_read=true` |
| Perbandingan model | terpenuhi — RF vs SVM + McNemar + `model_comparison.png` |
| Jejak audit | terpenuhi — `evaluate_metrics.json` + sha256 di manifest |
| Dapat menjawab "error cukup atau perlu perbaikan" | sebagian — metrik tersedia; perbandingan antar-run ada di ADR 0010 |
