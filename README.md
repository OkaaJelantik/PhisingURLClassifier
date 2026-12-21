# Klasifikasi URL Phishing dengan Random Forest

Klasifikasi biner untuk membedakan situs **Phishing (`-1`)** dan **Legitimate (`1`)** berdasarkan 30 fitur karakteristik web. Proyek ini mengadaptasi 7 tahap skrip referensi `regresi3.py` menjadi pipeline scikit-learn yang reproducible, dilengkapi notebook demo, evaluasi, dan visualisasi.

> [!NOTE]
> Proyek mata kuliah Kecerdasan Tiruan (semester 3). Spesifikasi, success criteria, dan guardrail proyek ada di [`PRD.md`](PRD.md).

## Hasil Utama

Random Forest terpilih sebagai model terbaik dan mengungguli baseline Dummy secara konsisten, termasuk pada pola fitur yang belum pernah terlihat saat pelatihan.

| Model | Akurasi Test | 5-Fold CV | Unseen Patterns |
| --- | ---: | ---: | ---: |
| **Random Forest** (terbaik) | **97,38%** | 97,09% ± 0,31% | **96,65%** |
| SVM (SVC, RBF) | 96,02% | 94,59% ± 0,77% | 95,35% |
| Baseline Dummy | 55,72% | — | 41,42% |

![Confusion matrix Random Forest](output/confusion_matrix_best.png)

![Perbandingan akurasi Random Forest vs SVM](output/model_comparison.png)

## Struktur Proyek

```text
.
├── src/
│   ├── pipeline.py          # Pipeline utama: load, split, train, evaluasi, prediksi, plot
│   └── demo.ipynb           # Notebook demo 7 tahap dengan fungsi yang sama
├── dataset/
│   └── phishing.csv         # Dataset read-only (11.054 baris, 30 fitur)
├── output/
│   ├── laporan.md           # Laporan sederhana (3 bab)
│   ├── confusion_matrix_best.png
│   ├── model_comparison.png
│   └── panduan_proyek_phishing.docx
├── context/                 # Ringkasan proyek dan referensi laporan (on-demand)
├── docs/agents/             # Panduan issue tracker, triage label, domain docs
├── regresi3.py              # Skrip referensi dosen (read-only)
├── PRD.md                   # Spesifikasi dan guardrail
├── AGENTS.md                # Panduan kerja agen di repositori ini
├── pyproject.toml
└── uv.lock
```

## Memulai

### Prasyarat

- [uv](https://docs.astral.sh/uv/)
- Python `>=3.12,<3.13` (dikelola oleh uv)

### Menjalankan Pipeline

```bash
uv run python src/pipeline.py
```

Perintah ini memuat dataset, menjalankan split 80/20, melatih tiga model, mengevaluasi, memprediksi 3 profil sampel, menyimpan plot ke `output/`, lalu menjalankan self-check. Jika berhasil, baris terakhir output adalah `ALL SELF-CHECKS PASSED`.

### Menjalankan Notebook Demo

```bash
uv run jupyter lab src/demo.ipynb
```

Notebook memanggil fungsi yang sama dengan `src/pipeline.py` dan cocok untuk demonstrasi bertahap.

> [!TIP]
> Lingkungan resmi proyek adalah uv (`uv.lock`). Warning cache Matplotlib/IPython saat pertama kali jalan bersifat non-fatal.

## Pipeline

`src/pipeline.py` mengikuti 7 tahap skrip referensi:

1. **Muat data** — `load_and_split()` membaca `dataset/phishing.csv` tanpa mengubahnya, membuang kolom `Index` (potensi leakage), dan memisahkan 30 fitur dari target `class`.
2. **Split** — 80/20 terstratifikasi dengan `random_state=42` → 8.843 latih / 2.211 tes.
3. **Latih model** — `build_models()` menyiapkan baseline `DummyClassifier(strategy="most_frequent")`, `RandomForestClassifier(n_estimators=100)`, dan `Pipeline(StandardScaler(), SVC(kernel="rbf"))`.
4. **Evaluasi** — `evaluate_models()` menghitung akurasi test, precision/recall/F1 kelas phishing, confusion matrix, 5-fold `StratifiedKFold`, overfit gap, serta akurasi terpisah untuk pola yang **seen** dan **unseen** di data latih.
5. **Pemilihan model** — model terbaik dipilih dari Random Forest dan SVM berdasarkan `(accuracy, f1_phishing)`.
6. **Prediksi sampel baru** — `predict_new_samples()` menguji 3 profil sintetis: aman, phishing tipikal, dan borderline.
7. **Visualisasi** — `save_plots()` menulis `output/confusion_matrix_best.png` dan `output/model_comparison.png`.

## Dataset

`dataset/phishing.csv` bersifat **read-only** dan tidak boleh diubah. Karakteristiknya:

- 11.054 baris, 30 fitur numerik diskrit bernilai `{-1, 0, 1}`, target `class` (`-1` Phishing / `1` Legitimate).
- 0 missing value; distribusi 6.157 Legitimate (55,70%) dan 4.897 Phishing (44,30%).
- 5.785 pola fitur unik; 5.269 baris (47,7%) berbagi pola yang sama dengan baris lain, dan 64 pola muncul dengan label berbeda.
- Data tes berisi 1.436 pola seen dan 775 pola unseen (35,1%).

Dataset berasal dari UCI Machine Learning Repository *Phishing Websites* ([DOI 10.24432/C51W2X](https://doi.org/10.24432/C51W2X), CC BY 4.0), didistribusikan melalui Kaggle `eswarchandt/phishing-website-detector` (versi 3). Berkas di repo ini merupakan turunan langsung dari versi Kaggle tersebut.

## Evaluasi

- **Split 80/20** dengan stratifikasi menjaga proporsi kelas; `random_state=42` membuat hasil dapat direproduksi.
- **5-fold StratifiedKFold** memberi estimasi performa yang tidak bergantung pada satu split.
- **Unseen patterns** memeriksa apakah model hanya menghafal kombinasi fitur yang sudah ada di data latih.
- **Overfit gap** = rata-rata akurasi train − rata-rata akurasi CV. Random Forest: 99,10% vs 97,09%, gap 0,0200.
- **Confusion matrix Random Forest** (baris aktual `[-1, 1]`, kolom prediksi `[-1, 1]`): `[[940, 39], [19, 1213]]`.

### Prediksi 3 Profil Sampel

| Profil | Kode | Label |
| --- | ---: | --- |
| Website Aman (HTTPS valid, domain tua, trafik tinggi) | `1` | Legitimate |
| Website Phishing Tipikal (IP di URL, tanpa HTTPS, domain baru, anchor mencurigakan) | `-1` | Phishing |
| Website Borderline (HTTPS meragukan, subdomain berlebih, trafik sedang) | `-1` | Phishing |

## Batasan dan Catatan

- Dataset mengandung duplikasi pola dan label yang bertentangan, sehingga akurasi di atas 99% tidak realistis; error sekitar 2–4% sudah cukup untuk kebutuhan proyek ini.
- 35,1% data tes adalah kombinasi fitur yang tidak ada di data latih; performa pada bagian ini dilaporkan terpisah sebagai indikator generalisasi.
- Ruang lingkup sengaja dibatasi: tanpa deep learning (TensorFlow/PyTorch) dan tanpa web/GUI (Streamlit/Flask); hanya dependensi dasar di `pyproject.toml`.
- `output/laporan.md` adalah laporan tugas; sesi pengembangan tidak mengubah laporan kecuali diminta secara eksplisit.

## Dokumentasi

- [`PRD.md`](PRD.md) — spesifikasi, success criteria, guardrail, checkpoint.
- [`context/project.md`](context/project.md) — ringkasan fakta proyek dan hasil.
- [`AGENTS.md`](AGENTS.md) — panduan kerja agen dan aturan graph arsitektur.
- [`docs/agents/`](docs/agents/) — konvensi issue tracker, triage label, dan domain docs.
