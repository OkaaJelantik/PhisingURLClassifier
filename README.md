# Klasifikasi URL Phishing dengan Random Forest

Klasifikasi biner untuk membedakan situs **Phishing (`-1`)** dan **Legitimate (`1`)** berdasarkan 30 fitur karakteristik web. Proyek ini mengadaptasi alur skrip referensi `regresi3.py` menjadi workflow Machine Learning lima tahap yang reproducible, dikelola paket Python `src/phishing/`, satu berkas konfigurasi `configs/train.toml`, CLI `python -m phishing`, dan notebook demo yang memanggil library yang sama.

> [!NOTE]
> Proyek mata kuliah Kecerdasan Tiruan (semester 3). Spesifikasi, success criteria, dan guardrail proyek ada di [`PRD.md`](PRD.md). Istilah domain ada di [`GLOSSARY.md`](GLOSSARY.md) dan keputusan arsitektur di [`docs/adr/`](docs/adr/).

## Hasil Utama

Workflow final memakai `seed=42`, dedupe pola fitur, dan split 70/15/15 terstratifikasi. Data mentah 11.054 baris menjadi 5.772 baris data bersih; test terkunci berisi 866 baris dan dievaluasi sekali.

Random Forest terpilih di validation dan menjadi model terpilih untuk evaluasi test.

| Model | F1 phishing (validation) | Accuracy (validation) |
| --- | ---: | ---: |
| **Random Forest** (terpilih) | **0,9581** | **0,9573** |
| SVM (RBF) | 0,9562 | 0,9550 |
| Baseline Dummy | 0,6799 | 0,5150 |

Evaluasi akhir model terpilih pada test terkunci (`n = 866`, 446 phishing / 420 legitimate):

| Metrik | Nilai |
| --- | ---: |
| Accuracy | **95,73%** (Wilson 95% CI 94,17–96,88%) |
| Precision phishing | 96,16% |
| Recall phishing | 95,52% |
| F1 phishing | 95,84% |
| F1 macro | 95,72% |
| Precision / recall / F1 legitimate | 95,27% / 95,95% / 95,61% |
| Confusion matrix (baris aktual `[-1, 1]`, kolom prediksi `[-1, 1]`) | `[[426, 20], [17, 403]]` |
| 5-fold CV accuracy di train | 95,77% ± 0,56% |
| 5-fold CV F1 phishing di train | 95,87% ± 0,53% |
| ROC-AUC phishing | 0,9930 (RF) / 0,9931 (SVM) |
| Average precision (mAP) phishing | 0,9910 (RF) / 0,9935 (SVM) |
| McNemar post-hoc RF vs SVM (phishing) | b=4, c=7, p=0,5465 |

Kriteria penerimaan default (`min_accuracy = 0.90`, `min_f1_phishing = 0.95`) **terpenuhi (LULUS)**: accuracy 95,73% vs 90% (selisih +5,73 poin) dan F1 phishing 95,84% vs 95% (selisih +0,84 poin). Detailnya ada di blok `acceptance` pada `artifacts/evaluate_metrics.json`.

Fitur paling berpengaruh pada Random Forest: `HTTPS` (0,3238), `AnchorURL` (0,2430), `SubDomains` (0,0560); jumlah importance 10 fitur teratas adalah 0,8590.

![Confusion matrix Random Forest](output/confusion_matrix_best.png)

![Perbandingan akurasi Random Forest vs SVM](output/model_comparison.png)

![Feature importance Random Forest](output/feature_importance.png)

## Struktur Proyek

```text
.
├── src/
│   ├── phishing/
│   │   ├── __init__.py      # metadata paket
│   │   ├── __main__.py      # entry point python -m phishing
│   │   ├── cli.py           # CLI: subcommand per tahap + run
│   │   ├── config.py        # pemuatan & validasi configs/train.toml
│   │   ├── artifacts.py     # tulis/baca artefak + sidik jari SHA-256
│   │   ├── manifest.py      # manifest run
│   │   ├── preprocess.py    # validasi skema + dedupe pola fitur
│   │   ├── split.py         # split 70/15/15 terstratifikasi
│   │   ├── train.py         # tuning, seleksi validation, refit train+val
│   │   ├── evaluate.py      # evaluasi test terkunci + plot
│   │   ├── predict.py       # prediksi profil sampel dari CSV
│   │   ├── run.py           # orkestrasi run + self-check
│   │   └── compare.py       # perbandingan multi-seed tanpa prediksi
│   └── demo.ipynb           # notebook demo memakai library phishing
├── configs/
│   └── train.toml           # sumber tunggal parameter workflow
├── dataset/
│   └── phishing.csv         # dataset read-only (11.054 baris, 30 fitur)
├── samples/
│   └── profiles.csv         # 3 profil sampel untuk tahap predict
├── artifacts/               # artefak tahap + manifest (tidak di-commit)
├── output/
│   ├── confusion_matrix_best.png
│   ├── model_comparison.png
│   ├── feature_importance.png
│   ├── laporan.md           # laporan tugas (out of scope sesi development)
│   └── panduan_proyek_phishing.docx
├── tests/                   # pytest: invariant unit + e2e CLI
├── docs/adr/                # keputusan arsitektur 0001–0010
├── docs/agents/             # panduan issue tracker, triage label, domain docs
├── regresi3.py              # skrip referensi dosen (read-only)
├── PRD.md
├── GLOSSARY.md
├── AGENTS.md
├── pyproject.toml
└── uv.lock
```

## Memulai

### Prasyarat

- [uv](https://docs.astral.sh/uv/)
- Python `>=3.12,<3.13` (dikelola oleh uv)

### Menjalankan Workflow

```bash
uv run python -m phishing run
```

Perintah ini menjalankan lima tahap berurutan (`preprocess` → `split` → `train` → `evaluate` → `predict`), menulis artefak ke `artifacts/`, menulis plot ke `output/`, memperbarui `artifacts/manifest.json`, lalu menjalankan self-check 15 invariant eksekusi penuh. Jika berhasil, exit code 0 dan baris terakhir output menyatakan run end-to-end selesai dengan self-check lulus.

Tahap juga bisa dijalankan terpisah:

```bash
uv run python -m phishing preprocess
uv run python -m phishing split
uv run python -m phishing train
uv run python -m phishing evaluate
uv run python -m phishing predict
```

Setiap subcommand menerima `--config`/`-c` (default `configs/train.toml`). Tahap membaca artefak tahap sebelumnya di `artifacts/`.

### Perbandingan Multi-Seed (`compare`)

```bash
uv run python -m phishing compare --seeds 42,7,13
```

`compare` menjalankan preprocessing **sekali di awal**, lalu untuk setiap seed dalam urutan eksekusi (`42`, lalu `7`, lalu `13`) menjalankan split, training, dan evaluasi dengan seed tersebut. `--seeds` menerima daftar bilangan bulat dipisah koma; bila dihilangkan, compare memakai seed dari konfigurasi. Daftar kosong atau entri yang bukan bilangan bulat ditolak dengan pesan error dan tidak menulis artefak. Tahap prediksi **tidak dijalankan** selama compare.

Setiap seed menambah satu entri baru di `artifacts/runs.jsonl`. Perintah mencetak tabel metrik per seed (run id, seed, model, accuracy, F1 phishing, ROC-AUC, average precision, FN, FP, status acceptance) beserta tabel selisih terhadap entri sebelumnya dalam urutan eksekusi. Selisih (delta) didefinisikan sebagai **`current - previous`** (metrik baris sekarang dikurangi metrik baris sebelumnya); nilai positif berarti metrik sekarang lebih besar. Untuk metrik yang semakin tinggi semakin baik (accuracy, F1, ROC-AUC, average precision) delta positif berarti membaik; untuk `fn`/`fp` delta positif berarti jumlah error bertambah. Entri pertama tidak punya selisih (`deltas: null`).

Ringkasan perbandingan ditulis ke `artifacts/compare_summary.json`: daftar `seeds`, definisi delta, `entries` per seed berisi `run_id`, `seed`, `selected_model`, `metrics` (11 metrik riwayat run), `acceptance_passed`, dan `deltas` (selisih semua metrik terhadap entri sebelumnya; `null` untuk entri pertama). Angka pada tabel CLI diambil dari sumber yang sama dengan ringkasan JSON dan riwayat run.

Setelah seed terakhir selesai, artefak tahap akhir (`model_selected.pkl` dan model kandidat, split/train/evaluate summary, `evaluate_metrics.json`, plot, `manifest.json`) konsisten dengan **seed terakhir** dan lolos self-check empat tahap (`preprocess`, `split`, `train`, `evaluate`; 14 cek, tanpa cek prediksi). Seluruh seed tetap tercatat di riwayat run; artefak tahap yang ditimpa tidak menghapus entri riwayat. Prediksi tidak dijalankan, sehingga `predictions.csv`/`predict_summary.json` tidak dibuat dan tahap `predict` tidak tercatat di manifest. Bila compare gagal, manifest run sebelumnya dipulihkan; entri riwayat yang sudah sempat ditambahkan tetap ada karena riwayat append-only.

### Menjalankan Notebook Demo

```bash
uv run jupyter lab src/demo.ipynb
```

Notebook mengimpor library `phishing` yang sama dengan CLI, memakai `configs/train.toml`, dan membaca artefak hasil `run`. Bila artefak belum ada (checkout bersih), notebook otomatis menjalankan `run_all(config)` agar tetap hidup; ubah `RUN_WORKFLOW = True` untuk memaksa menjalankan ulang seluruh workflow.

### Menjalankan Tes

```bash
uv run pytest -q
```

Tes memeriksa invariant unit (dedupe, split, config, prediksi) dan e2e CLI dengan fixture kecil; tidak ada assertion terhadap angka accuracy tertentu.

> [!TIP]
> Lingkungan resmi proyek adalah uv (`uv.lock`). Warning cache Matplotlib/IPython saat pertama kali jalan bersifat non-fatal.

## Alur Lima Tahap

Semua tahap dipanggil oleh `phishing.run.run_all(config)` dan bisa juga dijalankan lewat subcommand CLI.

1. **Preprocessing** (`phishing.preprocess.run_preprocess`) — memvalidasi skema data mentah (kolom wajib, 30 fitur numerik `{-1, 0, 1}`, target `class` `{-1, 1}`, tanpa missing value), membuang kolom `Index`, lalu melakukan dedupe per pola fitur dengan suara terbanyak dan membuang pola seri. Data mentah tidak diubah. Keluaran: `artifacts/preprocessed.csv`, `artifacts/preprocess_summary.json`.
2. **Split** (`phishing.split.run_split`) — membagi data bersih secara terstratifikasi dan deterministik 70% train / 15% validation / 15% test dengan seed dari konfigurasi, tanpa pola fitur yang berbagi antar-himpunan. Test dikunci sampai evaluasi akhir. Keluaran: `artifacts/train.csv`, `artifacts/validation.csv`, `artifacts/test.csv`, `artifacts/split_summary.json`.
3. **Training** (`phishing.train.run_train`) — menyiapkan kandidat Dummy (`most_frequent`), Random Forest, dan SVM RBF (`StandardScaler` di dalam pipeline); melakukan `GridSearchCV` 5-fold terstratifikasi di train; memilih model berdasarkan F1 kelas phishing di validation (accuracy sebagai tie-break); me-refit konfigurasi terbaik di train+validation. Test tidak dibaca. Keluaran: `artifacts/model_rf.pkl`, `artifacts/model_svm.pkl`, `artifacts/model_selected.pkl`, `artifacts/best_params.json`, `artifacts/train_summary.json`.
4. **Evaluasi** (`phishing.evaluate.run_evaluate`) — mengevaluasi model terpilih sekali pada test terkunci: accuracy, precision, recall, F1 per kelas, macro, classification report, confusion matrix, dan Wilson 95% CI; 5-fold CV di train, ROC-AUC, average precision (mAP) kelas phishing untuk model terpilih dan kandidat RF/SVM (dari skor phishing yang sama dengan ROC-AUC), McNemar post-hoc RF vs SVM, feature importance Random Forest, serta penilaian kriteria penerimaan (`acceptance`) dari konfigurasi. Keluaran: `artifacts/evaluate_metrics.json`, `output/confusion_matrix_best.png`, `output/model_comparison.png`, `output/feature_importance.png`, dan satu baris baru di `artifacts/runs.jsonl`.
5. **Prediksi** (`phishing.predict.run_predict`) — membaca minimal 3 profil dari `samples/profiles.csv` (input lebih pendek ditolak), memakai `model_selected.pkl`, lalu menulis `artifacts/predictions.csv` (kolom `profile`, `true_class`, `predicted_code`, `predicted_label`, `correct`, dan `phishing_score`) dan `artifacts/predict_summary.json` (skor phishing per profil).

Orkestrasi `run` menyiapkan `artifacts/manifest.json` baru lewat `start_manifest`, menambahkan entri tiap tahap lewat `record_stage`, dan menutup dengan `run_self_check` (15 cek: identitas manifest, urutan lima tahap, artefak + sidik jari, test terkunci saat training, kelengkapan metrik, keberadaan dan konsistensi blok `acceptance` terhadap konfigurasi dan metrik test, konsistensi model terpilih, konsistensi metrik manifest, riwayat run terbaru yang cocok dengan artefak evaluasi/manifest dan run id unik, validitas prediksi termasuk kolom `phishing_score` 0..1 dan kecocokannya dengan ringkasan, serta provenance data). Bila satu tahap gagal, tahap lanjutan tidak dijalankan, manifest run sukses sebelumnya dipulihkan, dan CLI mengembalikan exit code non-nol.

Setiap tahap menulis artefak secara atomik dan mencatat manifest run di `artifacts/manifest.json`: versi manifest, versi paket, versi Python, seed, path dan hash konfigurasi, isi konfigurasi, serta daftar tahap dengan waktu selesai dan daftar artefak (path, SHA-256, ukuran).

## Konfigurasi

`configs/train.toml` adalah sumber tunggal parameter workflow:

- `seed = 42`
- `[paths]`: `raw_data`, `artifacts_dir`, `output_dir`, `samples_csv`
- `[split]`: `train = 0.70`, `validation = 0.15`, `test = 0.15`
- `[tuning]`: `cv_folds = 5`
- `[tuning.random_forest]`: `n_estimators = [100, 200]`, `max_depth = [10, 20, 30]`, `min_samples_leaf = [1, 2]`
- `[tuning.svm]`: `C = [0.1, 1.0, 10.0]`, `gamma = ["scale", 0.01]`
- `[acceptance]` (opsional): `min_accuracy = 0.90`, `min_f1_phishing = 0.95`

Path relatif di konfigurasi diresolusikan terhadap direktori kerja; jalankan CLI dari akar repositori. Parameter terbaik hasil run: Random Forest `classifier__n_estimators=100`, `classifier__max_depth=20`, `classifier__min_samples_leaf=1`; SVM `classifier__C=10.0`, `classifier__gamma="scale"`.

### Kriteria Penerimaan Evaluasi

Tahap evaluasi menilai hasil test terhadap dua kriteria penerimaan: accuracy minimal `min_accuracy` (default `0.90`) dan F1 kelas phishing minimal `min_f1_phishing` (default `0.95`). Tabel `[acceptance]` di `configs/train.toml` bersifat opsional; jika tidak ada atau hanya memuat salah satu kunci, kunci yang tidak disebut memakai default. Nilai harus berupa angka dalam rentang 0..1 (inklusif); nilai di luar rentang, bukan angka, atau boolean ditolak dengan pesan `ConfigError` yang menyebut kunci `acceptance.<nama>` dan rentang 0..1 yang diizinkan.

Hasilnya ditulis ke blok `acceptance` pada `artifacts/evaluate_metrics.json`: setiap kriteria (`criteria.accuracy`, `criteria.f1_phishing`) memuat `target`, `achieved` (capaian metrik test), `difference` dengan definisi **`achieved - target`** (positif berarti di atas ambang/lulus, negatif berarti di bawah ambang/tidak lulus), dan `pass`; blok juga memuat `passed` (status keseluruhan), `failed_criteria`, `config` (ambang yang dipakai), `difference_definition`, dan `policy`. Ringkasan CLI menampilkan status `LULUS`/`TIDAK LULUS` beserta target, capaian, dan selisih tiap kriteria. **Kriteria yang belum terpenuhi hanya membuat `passed` bernilai `false` dan tidak menggagalkan tahap evaluasi maupun run; exit code tetap 0.** Self-check memverifikasi bahwa blok `acceptance` ada dan konsisten dengan ambang konfigurasi serta metrik test (target, capaian, selisih, status per kriteria, `failed_criteria`, dan `passed`). Untuk mengubah ambang, ubah nilai di `configs/train.toml` atau tambahkan tabel `[acceptance]` pada berkas config lain yang dipakai.

## Artefak dan Output

`artifacts/` tidak di-commit (lihat `.gitignore`) dan dapat dibangun ulang dengan satu perintah `run`:

| Berkas | Isi |
| --- | --- |
| `artifacts/preprocessed.csv` | data bersih: 30 fitur + `class`, satu baris per pola fitur |
| `artifacts/preprocess_summary.json` | jumlah baris/pola, duplikat, pola konflik, pola seri, distribusi kelas, SHA-256 data mentah |
| `artifacts/train.csv`, `validation.csv`, `test.csv` | himpunan hasil split 70/15/15 |
| `artifacts/split_summary.json` | rasio, seed, jumlah baris/kelas, hash sumber, status test terkunci |
| `artifacts/model_rf.pkl`, `model_svm.pkl` | model kandidat RF dan SVM terbaik (refit train+validation) |
| `artifacts/model_selected.pkl` | model terpilih untuk evaluasi dan prediksi |
| `artifacts/best_params.json` | parameter terbaik tiap kandidat dan model terpilih |
| `artifacts/train_summary.json` | ringkasan tuning, pemilihan, `test_read=false` |
| `artifacts/evaluate_metrics.json` | metrik test, classification report, confusion matrix, CV, ROC-AUC, average precision, McNemar, feature importance, blok `acceptance` (kriteria penerimaan) |
| `artifacts/predictions.csv` | hasil prediksi profil sampel, termasuk `phishing_score` 0..1 per profil |
| `artifacts/predict_summary.json` | ringkasan input, model, skor phishing per profil, dan ketepatan prediksi |
| `artifacts/manifest.json` | manifest run: konfigurasi, seed, versi, sidik jari artefak |
| `artifacts/runs.jsonl` | riwayat run append-only: satu baris JSON per evaluasi (lihat bagian Riwayat Run) |
| `artifacts/compare_summary.json` | ringkasan perbandingan multi-seed: metrik per seed dan delta terhadap entri sebelumnya (dibuat oleh `compare`) |
| `output/confusion_matrix_best.png` | confusion matrix model terpilih pada test |
| `output/model_comparison.png` | perbandingan accuracy RF vs SVM |
| `output/feature_importance.png` | feature importance Random Forest |

### Riwayat Run (append-only)

Setiap evaluasi mencatat hasilnya sebagai satu baris baru di `artifacts/runs.jsonl` (JSON Lines) setelah metrik dan manifest tahap evaluasi tersimpan. Berkas dibuka dalam mode append dan baris lama tidak pernah diubah, ditimpa, atau diurutkan ulang; riwayat tetap tumbuh meskipun `evaluate_metrics.json` dan `manifest.json` ditimpa run berikutnya. Hapus berkas secara manual hanya bila memang ingin memulai riwayat baru. Ringkasan CLI `evaluate` dan `run` menyebut jumlah entri riwayat beserta path-nya.

Setiap baris memuat:

- `run_id` unik berisi timestamp selesai (UTC, `YYYYMMDDTHHMMSSZ`) dan seed, misalnya `20261224T100000Z-seed42`; bila kombinasi yang sama sudah ada (dua evaluasi pada detik dan seed yang sama), akhiran `-2`, `-3`, ... ditambahkan.
- `finished_at` (waktu selesai tahap evaluasi, ISO UTC), `seed`, `split` (rasio `train`/`validation`/`test`), `selected_model`, `hyperparameters` (parameter terbaik model terpilih dari `best_params.json`), `config_sha256`, dan `test_rows`.
- `metrics`: `accuracy`, `precision_phishing`, `recall_phishing`, `f1_phishing`, `f1_macro`, `roc_auc`, `average_precision` (mAP kelas phishing), serta confusion matrix kelas phishing `tp`, `fn`, `fp`, `tn`.
- `acceptance_passed` (status penerimaan keseluruhan) dan `acceptance` (`passed`, `failed_criteria`, `criteria` dari blok acceptance di `evaluate_metrics.json`).

Entri dibangun dari artefak `evaluate_metrics.json` dan `manifest.json` sehingga dapat direkonstruksi kapan pun (lihat `phishing.history.build_run_entry`). Self-check memverifikasi entri terbaru ada, cocok dengan artefak evaluasi/manifest, dan seluruh `run_id` unik; self-check gagal bila entri terbaru hilang atau tidak cocok. Riwayat ini menjadi dasar perbandingan run dengan seed, split, atau model berbeda lewat subcommand `compare` (lihat bagian Perbandingan Multi-Seed).

## Dataset

`dataset/phishing.csv` bersifat **read-only** dan tidak boleh diubah. Karakteristiknya:

- 11.054 baris, 30 fitur numerik diskrit bernilai `{-1, 0, 1}`, target `class` (`-1` Phishing / `1` Legitimate).
- 0 missing value; distribusi mentah 6.157 Legitimate (55,70%) dan 4.897 Phishing (44,30%).
- 5.785 pola fitur unik; 5.269 baris (47,7%) berbagi pola yang sama dengan baris lain; 64 pola konflik label (357 baris) dan 13 pola seri.

Setelah preprocessing: 5.772 baris data bersih (2.972 phishing / 2.800 legitimate). Setelah split: 4.040 train (2.080 phishing / 1.960 legitimate), 866 validation (446 / 420), 866 test (446 / 420).

Dataset berasal dari UCI Machine Learning Repository *Phishing Websites* ([DOI 10.24432/C51W2X](https://doi.org/10.24432/C51W2X), CC BY 4.0), didistribusikan melalui Kaggle [`eswarchandt/phishing-website-detector`](https://www.kaggle.com/datasets/eswarchandt/phishing-website-detector) (versi 3). Berkas di repo ini merupakan turunan langsung dari versi Kaggle tersebut.

## Prediksi 3 Profil Sampel

`samples/profiles.csv` berisi tiga profil dengan pola fitur lengkap; `class` dipakai sebagai `true_class` untuk memeriksa hasil.

| Profil | `true_class` | `predicted_code` | `predicted_label` | `correct` |
| --- | ---: | ---: | --- | --- |
| `Phising32Source` | `-1` | `-1` | Phishing | yes |
| `ISA` | `1` | `1` | Legitimate | yes |
| `phishunt` | `-1` | `1` | Legitimate | no |

Model terpilih memprediksi benar 2 dari 3 profil; `phishunt` adalah kasus borderline yang salah diklasifikasikan sebagai Legitimate.

Setiap baris `artifacts/predictions.csv` juga menyertakan kolom `phishing_score` bernilai 0..1: semakin tinggi semakin yakin model bahwa profil itu phishing. Skor memakai definisi yang sama dengan skor untuk ROC-AUC dan average precision di `artifacts/evaluate_metrics.json`: probabilitas kelas `-1` (`predict_proba`) untuk model yang menyediakannya, atau sigmoid dari `decision_function` yang diorientasikan ke kelas `-1` (negasi bila kelas positif sklearn adalah `1`) untuk SVM. `predict_summary.json` dan ringkasan CLI menampilkan skor ini per profil. **Prediksi hanya dari profil CSV 30 fitur** (`samples/profiles.csv`): model tidak menerima URL mentah dan tidak mengambil fitur secara real-time, sehingga prediksi URL langsung tetap di luar cakupan proyek.

## Batasan dan Catatan

- Dataset mengandung duplikasi pola dan label yang bertentangan (64 pola konflik label); setelah dedupe per pola fitur dan split tanpa berbagi pola, accuracy test 95,73% adalah angka generalisasi yang wajar, bukan hafalan pola.
- Diagnostik *seen/unseen* sengaja dihapus: setelah dedupe, setiap pola test otomatis belum pernah terlihat di train, sehingga diagnostik tersebut tidak bermakna (ADR 0005).
- **Average precision (mAP)** merangkum kurva precision–recall kelas phishing: nilainya tinggi bila prediksi berperingkat skor phishing menempatkan baris phishing di atas baris legitimate tanpa banyak false positive. Evaluasi menghitungnya untuk model terpilih, Random Forest, dan SVM dari skor phishing yang sama dengan ROC-AUC (probabilitas kelas `-1` atau sigmoid dari `decision_function` yang diorientasikan ke kelas `-1`), dan menyimpannya di blok `average_precision` pada `artifacts/evaluate_metrics.json`. Metrik ini melengkapi accuracy dan ROC-AUC karena tetap informatif saat kelas tidak seimbang.
- **Prediksi langsung dari URL (real-time) tetap di luar cakupan proyek.** Tahap prediksi hanya menerima profil dengan 30 fitur yang sudah tersedia di CSV (`samples/profiles.csv`), bukan mengambil fitur dengan scraping atau mengunjungi URL secara langsung.
- Ruang lingkup sengaja dibatasi: tanpa deep learning (TensorFlow/PyTorch) dan tanpa web/GUI (Streamlit/Flask). Dependensi dasar ada di `pyproject.toml`, termasuk `jupyterlab`, `ipykernel`, dan `nbconvert` untuk notebook demo; `pytest` hanya dev dependency.
- `src/pipeline.py` lama sudah dipensiunkan dan dihapus; satu-satunya jalur eksekusi adalah paket `src/phishing/` yang dipakai CLI, notebook, dan tes (ADR 0009).
- `output/laporan.md` adalah laporan tugas; sesi pengembangan tidak mengubah laporan kecuali diminta secara eksplisit.

## Dokumentasi

- [`PRD.md`](PRD.md) — spesifikasi, success criteria, guardrail, checkpoint.
- [`GLOSSARY.md`](GLOSSARY.md) — istilah domain.
- [`docs/adr/`](docs/adr/) — keputusan arsitektur (ADR 0001–0010).
- [`context/project.md`](context/project.md) — ringkasan fakta proyek dan hasil (on-demand).
- [`AGENTS.md`](AGENTS.md) — panduan kerja agen dan aturan graph arsitektur.
- [`docs/agents/`](docs/agents/) — konvensi issue tracker, triage label, dan domain docs.
