# Catatan split

Catatan pendukung untuk tahap `split` (keputusan desain ada di
[ADR 0002](../adr/0002-split-70-15-15-test-terkunci.md)). Halaman ini
menjelaskan apa yang dilakukan tahap split, kenapa, dan apa yang ingin
dicapai.

Sumber angka: `artifacts/split_summary.json` dan
`artifacts/log/split-2026-12-24.md` (hasil run terakhir, seed 42).

## Input dan aturan

- Input: `dataset/preprocessed.csv` (5.772 baris bersih, hasil preprocess).
- Pembagian terstratifikasi rasio **70% train / 15% validation / 15% test**
  dengan seed 42, supaya proporsi kelas phishing/legitimate tiap himpunan
  sama.
- Hasil ditulis di `dataset/split/<nama>/<nama>.csv`:
  - `dataset/split/train/train.csv` — 4.040 baris (phishing 2.080, legitimate 1.960)
  - `dataset/split/validation/validation.csv` — 866 baris (446, 420)
  - `dataset/split/test/test.csv` — 866 baris (446, 420)
- **Test terkunci**: hanya tahap `evaluate` yang boleh membaca test.

## Kenapa aturan ini

1. **Tiga himpunan, bukan dua.** Train untuk melatih, validation untuk memilih
   model/hyperparameter, test untuk mengukur hasil akhir sekali saja.
2. **Stratifikasi.** Kelas relatif seimbang (51,5% : 48,5%), jadi setiap
   himpunan harus punya proporsi yang sama supaya skor tidak bias.
3. **Tidak ada pola yang berbagi antar-himpunan.** Karena data bersih sudah
   di-dedupe per pola fitur di preprocess, pola yang sama tidak bisa muncul di
   train dan test sekaligus (tidak ada kebocoran).
4. **Seed tetap & tercatat.** Split bisa direproduksi persis (deterministik).

## Hasil split (run terakhir)

| Himpunan | Baris | Phishing (-1) | Legitimate (1) | Berkas |
|---|---|---|---|---|
| train | 4.040 | 2.080 | 1.960 | `dataset/split/train/train.csv` |
| validation | 866 | 446 | 420 | `dataset/split/validation/validation.csv` |
| test | 866 | 446 | 420 | `dataset/split/test/test.csv` |

## Logging split

Setiap eksekusi split menulis satu blok ke
`artifacts/log/split-YYYY-MM-DD.md`: waktu eksekusi, hash konfigurasi, sumber
data, seed, rasio, tabel jumlah baris + distribusi kelas, dan path berkas.
Ringkasan JSON di `artifacts/split_summary.json` menyimpan `seed`, `ratios`,
`rows`, `class_distribution`, `source_sha256`, `paths`, `executed_at`,
`config_sha256`, dan `log_path`.

## Artefak

| Artefak | Isi |
|---|---|
| `dataset/split/train/train.csv` | himpunan latih |
| `dataset/split/validation/validation.csv` | himpunan validasi |
| `dataset/split/test/test.csv` | himpunan test terkunci |
| `artifacts/split_summary.json` | ringkasan split + path berkas |
| `artifacts/log/split-YYYY-MM-DD.md` | catatan presentasi tiap eksekusi split |
| `artifacts/manifest.json` | entri tahap `split` (sha256 tiap CSV) |

## Capaian yang dituju

| Target | Status |
|---|---|
| Rasio 70/15/15 terpenuhi | terpenuhi — 4.040 / 866 / 866 |
| Stratifikasi kelas | terpenuhi — proporsi 51,5% : 48,5% di tiap himpunan |
| Tanpa kebocoran pola | terpenuhi — dedupe di preprocess + split per pola |
| Test terkunci | terpenuhi — tidak dibaca tahap train/split |
| Reproducible | terpenuhi — seed 42, hash di summary + manifest |
| Jejak audit | terpenuhi — summary JSON + log Markdown |
