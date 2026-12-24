# Catatan predict

Catatan pendukung untuk tahap `predict` (keputusan desain ada di
[ADR 0003](../adr/0003-tahap-komunikasi-lewat-artefak.md) dan
[ADR 0008](../adr/0008-profil-sampel-csv.md)). Halaman ini menjelaskan apa
yang dilakukan tahap prediksi, kenapa, dan apa yang ingin dicapai.

Sumber angka: `artifacts/predict_summary.json` dan `artifacts/predictions.csv`
(hasil run terakhir).

## Input dan aturan

- Input: `samples/profiles.csv` — 3 profil sampel dengan 30 fitur web.
- Model: `artifacts/model_selected.pkl` (hasil `train`, Random Forest
  terpilih).
- Test tetap terkunci: tahap predict tidak membaca test
  (`test_read=false`, `test_locked=true`).
- Output per profil: `predicted_code` (`-1` phishing / `1` legitimate),
  `predicted_label`, dan `phishing_score` 0..1 (semakin tinggi semakin
  phishing).

## Hasil prediksi (run terakhir)

| Profil | Skor phishing | Prediksi | Benar? |
|---|---|---|---|
| Phising32Source | 0,56 | Phishing | yes |
| ISA | 0,09 | Legitimate | yes |
| phishunt | 0,23 | Legitimate | no |

2 dari 3 profil cocok dengan kelas acuan (`accuracy` 0,6667).

## Logging predict

Tahap predict menulis catatan eksekusi Markdown ke
`artifacts/log/predict-YYYY-MM-DD.md` (satu blok per run di tanggal yang
sama, dipisah `---`). Isinya: waktu eksekusi, hash konfigurasi, sumber profil,
model, tabel prediksi per profil (kelas acuan, prediksi, skor phishing,
benar?), dan hash hasil. Path log tercatat di `predict_summary.json`
(`log_path`).

Jejak lainnya: `artifacts/predict_summary.json` (model, hash input, hasil per
profil, `test_read=false`), `artifacts/predictions.csv`, dan entri tahap
`predict` di `artifacts/manifest.json`.

## Kenapa prediksi seperti ini

1. **Memakai model terpilih yang sama** dengan tahap evaluate, jadi prediksi
   apa pun konsisten dengan hasil evaluasi akhir.
2. **Skor keyakinan, bukan hanya label.** `phishing_score` memberi tahu seberapa
   yakin model; untuk penerimaan/penolakan bisa ditentukan threshold.
3. **Data profil CSV, bukan URL real-time.** Dataset berupa profil fitur web,
   jadi prediksi dilakukan per baris profil; ekstraksi fitur langsung dari URL
   real-time di luar cakupan.

## Artefak

| Artefak | Isi |
|---|---|
| `artifacts/predictions.csv` | tabel prediksi per profil (`profile`, `predicted_code`, `predicted_label`, `phishing_score`, `correct`) |
| `artifacts/predict_summary.json` | ringkasan prediksi, model yang dipakai, `input_sha256`, `test_read=false` |
| `artifacts/manifest.json` | entri tahap `predict` (sha256 artefak) |

## Capaian yang dituju

| Target | Status |
|---|---|
| Prediksi per profil sampel | terpenuhi — 3 profil |
| Skor keyakinan | terpenuhi — `phishing_score` 0..1 |
| Memakai model terpilih | terpenuhi — `model_selected.pkl` |
| Test tidak dibaca | terpenuhi — `test_read=false` |
| Jejak audit | terpenuhi — summary JSON + sha256 di manifest |
