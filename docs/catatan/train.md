# Catatan train

Catatan pendukung untuk tahap `train` (keputusan desain ada di
[ADR 0004](../adr/0004-tuning-pemilihan-refit.md)). Halaman ini menjelaskan
apa yang dilakukan tahap training, kenapa, dan apa yang ingin dicapai.

Sumber angka: `artifacts/train_summary.json` dan
`artifacts/log/train-2026-12-24.md` (hasil run terakhir, seed 42).

## Input dan aturan

- Input hanya `dataset/split/train/train.csv` (4.040 baris) dan
  `dataset/split/validation/validation.csv` (866 baris).
- Test tetap terkunci di tahap ini: `test_read=false`, `test_locked=true`.
- Tiga kandidat model dibandingkan:
  - **Random Forest** — grid `n_estimators` × `max_depth` × `min_samples_leaf`
    (12 kombinasi), `StratifiedKFold` 5-fold pada data train.
  - **SVM** — `StandardScaler` di dalam pipeline, grid `C` × `gamma`
    (6 kombinasi), CV yang sama.
  - **Dummy (`most_frequent`)** — baseline tanpa grid, di-fit di train lalu
    dievaluasi di validation.
- Metrik pemilihan: **F1 kelas phishing (`-1`)** di validation; tie-break
  accuracy, lalu urutan tetap `random_forest`, `svm`, `dummy`.
- Konfigurasi terbaik model terpilih (dan kedua kandidat lain untuk
  perbandingan post-hoc) di-refit pada gabungan train+validation (4.906 baris).

## Kenapa aturan ini

1. **Tuning hanya di train lewat CV.** Validation dipakai untuk memilih
   kandidat, jadi konfigurasi tidak boleh dicari di validation supaya skor
   pemilihan tidak bias.
2. **Test tidak disentuh.** Test baru dibaca sekali di tahap `evaluate`; skor
   yang dilaporkan ke penilai tidak dipakai untuk mengarahkan model.
3. **F1 phishing sebagai metrik utama** karena yang paling penting adalah
   menangkap URL phishing (kelas `-1`), bukan sekadar akurasi keseluruhan.
4. **Baseline Dummy** memastikan model benar-benar belajar pola, bukan sekadar
   menebak kelas mayoritas.

## Hasil training (run terakhir, seed 42)

| Kandidat | Grid | F1 phishing CV | Accuracy CV | F1 phishing val | Accuracy val |
|---|---|---|---|---|---|
| random_forest | 12 | 0,9587 ± 0,0053 | 0,9577 ± 0,0056 | 0,9581 | 0,9573 |
| svm | 6 | 0,9569 ± 0,0025 | 0,9557 ± 0,0028 | 0,9562 | 0,9550 |
| dummy | - | - | - | 0,6799 | 0,5150 |

Parameter terbaik:

- Random Forest: `n_estimators=100`, `max_depth=20`, `min_samples_leaf=1`
- SVM: `C=10.0`, `gamma=scale`

**Model terpilih: `random_forest`** (F1 phishing validation 0,9581).

## Logging training

Setiap eksekusi training menulis satu blok ke
`artifacts/log/train-YYYY-MM-DD.md` (folder dari `paths.log_dir`). Blok
berisi waktu eksekusi, hash konfigurasi, seed, jumlah baris tiap himpunan,
model terpilih, penanda test terkunci, tabel perbandingan kandidat (CV dan
validation), parameter terbaik, dan hash `model_selected.pkl`. Run pada tanggal
yang sama menambah blok baru di akhir berkas, dipisah `---`.

Ringkasan JSON di `artifacts/train_summary.json` menyimpan juga
`executed_at`, `config_sha256`, dan `log_path`.

## Artefak

| Artefak | Isi |
|---|---|
| `artifacts/train_summary.json` | ringkasan tuning, metrik CV/validation, jumlah baris, `test_read=false`, `log_path` |
| `artifacts/best_params.json` | parameter terbaik per kandidat + model terpilih |
| `artifacts/model_selected.pkl` | model terpilih, sudah di-refit train+validation |
| `artifacts/model_rf.pkl` | Random Forest terbaik, di-refit train+validation |
| `artifacts/model_svm.pkl` | SVM terbaik, di-refit train+validation |
| `artifacts/log/train-YYYY-MM-DD.md` | catatan presentasi tiap eksekusi training |
| `artifacts/manifest.json` | entri tahap `train` (sidik jari sha256 artefak, `selected_model`, `test_read=false`) |

## Capaian yang dituju

| Target | Status |
|---|---|
| Tuning hyperparameter terdefinisi | terpenuhi — GridSearchCV 5-fold, seed 42 |
| Pemilihan model jelas dan reproducible | terpenuhi — F1 phishing validation, tie-break accuracy |
| Test tidak bocor ke training | terpenuhi — `test_read=false` + self-check |
| Baseline pembanding | terpenuhi — Dummy 0,6799 vs RF 0,9581 |
| Jejak audit | terpenuhi — summary JSON, log Markdown, sha256 di manifest |
| Dapat dipresentasikan | terpenuhi — tabel kandidat di `artifacts/log/train-*.md` |
