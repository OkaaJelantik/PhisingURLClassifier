# Catatan preprocess

Catatan pendukung untuk tahap `preprocess` (keputusan desain ada di
[ADR 0001](../adr/0001-dedupe-pola-suara-terbanyak.md)). Halaman ini menjelaskan
apa yang dilakukan tahap preprocess, alasannya, dan apa yang ingin dicapai.

Sumber angka: `artifacts/preprocess_summary.json` dan
`artifacts/split_summary.json` (hasil run terakhir, seed 42).

## Data mentah

- `dataset/phishing.csv` read-only: 11.054 baris, 32 kolom, 0 missing.
- X = 30 fitur diskrit `{-1, 0, 1}` (`UsingIP` .. `StatsReport`); y = `class`
  (`-1` Phishing, `1` Legitimate).
- Distribusi mentah: Phishing 4.897 (44,30%), Legitimate 6.157 (55,70%).
- 11.054 baris hanya berisi 5.785 pola fitur unik; 5.269 baris duplikat.

Fitur diskrit ini adalah profil risiko web berbasis aturan, bukan URL mentah:
`-1` berarti berperilaku phishing, `0` netral, `1` legitimate. Fitur dengan
korelasi terkuat ke label: `HTTPS` (0,715), `AnchorURL` (0,693),
`PrefixSuffix-` (0,349), `WebsiteTraffic` (0,346), `SubDomains` (0,298).

## Kenapa preprocess perlu dilakukan

1. **Membuang `Index`.** Kolom ini hanya nomor urut baris; kalau dilatih, model
   bisa menghafal nomor urut alih-alih pola fitur.
2. **Dedupe per pola fitur.** Pola yang sama tidak boleh tersebar di train dan
   test; bila dibiarkan, akurasi test mengukur hafalan, bukan generalisasi.
3. **Menyatukan label.** Dari 5.785 pola, 64 pola berlabel konflik (357 baris)
   dan 13 pola bersuara seri dibuang; sisanya memakai suara terbanyak.
4. **Menghasilkan data bersih untuk split** terstratifikasi 70/15/15 tanpa pola
   yang berbagi antar-himpunan.

## Hasil preprocess (run terakhir)

| Ukuran | Nilai |
|---|---|
| Baris mentah | 11.054 |
| Pola fitur unik | 5.785 |
| Baris duplikat | 5.269 |
| Pola konflik label | 64 |
| Pola suara seri | 13 |
| Baris bersih | 5.772 |
| Distribusi bersih | Phishing 2.972 (51,5%) : Legitimate 2.800 (48,5%) |
| Split (seed 42) | train 4.040, validation 866, test 866 (test terkunci) |

Artefak: `dataset/preprocessed.csv`, `artifacts/preprocess_summary.json`
(termasuk `raw_data_sha256`, `executed_at`, `config_sha256`, `log_path`),
`artifacts/log/preprocess-YYYY-MM-DD.md`, dan entri tahap `preprocess` di
`artifacts/manifest.json`.

## Logging preprocess

Setiap eksekusi preprocess menulis satu blok ke
`artifacts/log/preprocess-YYYY-MM-DD.md` (folder dari `paths.log_dir`): waktu
eksekusi, konfigurasi, data mentah, jumlah baris mentah/duplikat/konflik/seri,
hasil data bersih, dan hash `preprocessed.csv`. Run di tanggal yang sama
menambah blok baru, dipisah `---`.

## Capaian yang dituju

| Target | Status |
|---|---|
| Data bersih tanpa duplikat pola | terpenuhi — 5.772 baris unik |
| Tanpa kebocoran pola antar-himpunan | terpenuhi — split tanpa pola berbagi |
| Kelas seimbang | terpenuhi — 51,5% : 48,5% |
| Label konsisten per pola | terpenuhi — 64 konflik + 13 seri dibuang |
| Data mentah tetap utuh (read-only) | terpenuhi — hanya dibaca |
| Jejak audit | terpenuhi — ringkasan JSON + hash data mentah |

Caveat: pengecekan pola unik di atas dilakukan pada baris yang masih menyertakan
`class`; dedupe berbasis fitur saja (tanpa label) meninggalkan 5.785 pola. Setelah
konflik/seri dibuang, data bersih 5.772 baris.
