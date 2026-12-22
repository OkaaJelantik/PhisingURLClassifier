# KONTEKS PROYEK (ON DEMAND)

Ringkasan fakta proyek dari `PRD.md`, kode, data, dan artefak run terakhir. Baca file ini saat butuh detail proyek; jangan baca semua source code secara brute force.

## Tugas
- Mata kuliah Kecerdasan Tiruan, semester 3. Proyek ini klasifikasi biner deteksi website phishing.
- Mengadaptasi alur skrip referensi dosen `regresi3.py` (read-only) menjadi workflow Machine Learning lima tahap yang reproducible di paket `src/phishing/`, dikendalikan `configs/train.toml` dan CLI `python -m phishing`.
- Notebook `src/demo.ipynb` memakai library yang sama dengan CLI; tidak ada lagi `src/pipeline.py` (ADR 0009).

## Data (`dataset/phishing.csv`, read-only)
- 11.054 baris, 32 kolom awal, 0 missing.
- `Index` dibuang (potensi leakage). X = 30 fitur numerik diskrit `{-1,0,1}` (`UsingIP`..`StatsReport`); y = `class`.
- Distribusi mentah: `-1` Phishing 4.897 (44,30%), `1` Legitimate 6.157 (55,70%).
- Dedupe per pola fitur (suara terbanyak; pola konflik dan pola seri dibuang): 5.785 pola mentah, 5.269 baris duplikat, 64 pola konflik, 13 pola seri → data bersih 5.772 baris (`-1` 2.972, `1` 2.800).
- Split terstratifikasi 70/15/15 tanpa pola fitur yang berbagi antar-himpunan, seed 42: train 4.040, validation 866, test 866 (test terkunci sampai evaluasi akhir).

## Pipeline (`src/phishing/`)
- `preprocess.py` — validasi skema mentah, buang `Index`, dedupe pola fitur, tulis `preprocessed.csv` + ringkasan.
- `split.py` — split terstratifikasi 70/15/15; test hanya dibaca tahap evaluasi.
- `train.py` — kandidat Dummy (`most_frequent`), Random Forest, dan SVM RBF (`StandardScaler` di pipeline); `GridSearchCV` 5-fold terstratifikasi di train; pilih model lewat F1 phishing validation (accuracy tie-break); refit train+validation. Model disimpan sebagai pickle: `model_selected.pkl`, `model_rf.pkl`, `model_svm.pkl`.
- `evaluate.py` — evaluasi sekali model terpilih pada test: accuracy, precision/recall/F1 per kelas + macro, classification report, confusion matrix, Wilson 95% CI; 5-fold CV di train, ROC-AUC, McNemar post-hoc RF vs SVM (hanya baris test phishing), feature importance RF.
- `predict.py` — membaca `samples/profiles.csv` (minimal 3 profil), memakai `model_selected.pkl`, menulis `predictions.csv` + `predict_summary.json`; tidak pernah membaca test.
- `run.py` — orkestrasi lima tahap + self-check 13 invariant; `start_manifest` menulis manifest baru, dan manifest run sebelumnya dipulihkan bila run gagal.
- `cli.py` — subcommand `preprocess`, `split`, `train`, `evaluate`, `predict`, `run`; subcommand `evaluate` mencetak ringkasan metrik test.
- `configs/train.toml` — sumber tunggal seed, path, rasio split, dan grid tuning.

## Hasil run terakhir (`artifacts/`, seed 42)
- Model terpilih: Random Forest (`max_depth=20`, `min_samples_leaf=1`, `n_estimators=100`).
- Test 866 baris: accuracy 95,73%; precision phishing 0,9616; recall phishing 0,9552; F1 phishing 0,9584; F1 macro 0,9572.
- Confusion matrix label `(-1, 1)`: `[[426, 20], [17, 403]]` (TP 426, FN 20, FP 17, TN 403).
- CV 5-fold di train: accuracy 95,77% ± 0,56%; F1 phishing 95,87% ± 0,53%. SVM: accuracy 95,57% ± 0,28%; F1 phishing 95,69% ± 0,25%.
- ROC-AUC model terpilih: 0,9930.
- McNemar (hanya 446 baris test phishing): b=4, c=7, both_right=422, both_wrong=13; chi-square koreksi kontinuitas 0,3636; p chi-square 0,5465; p binomial eksak 0,5488 (tidak signifikan).
- Feature importance RF teratas: `HTTPS` 0,3238, `AnchorURL` 0,2430, `SubDomains` 0,0560, `PrefixSuffix-` 0,0537, `WebsiteTraffic` 0,0533.
- Prediksi 3 profil: `Phising32Source` → Phishing (benar), `ISA` → Legitimate (benar), `phishunt` → Legitimate (salah; borderline). Akurasi 2/3.

## Validasi
- `uv run python -m phishing run` menjalankan lima tahap dan self-check 13 cek (identitas manifest, urutan tahap, artefak + sidik jari, test terkunci, kelengkapan metrik, konsistensi model/metrik, validitas prediksi, provenance data).
- `uv run pytest` mencakup unit, kontrak tahap, e2e CLI, dan invariant evaluasi/prediksi.
- Notebook tervalidasi `nbformat`; bila artefak belum ada, notebook menjalankan `run_all` otomatis.

## Guardrail (`PRD.md`)
- Read-only: `dataset/phishing.csv`, `regresi3.py`. Write: `src/`, `configs/`, `tests/`, `samples/`, `output/`, `artifacts/`.
- Jangan mengarang angka laporan tanpa menjalankan workflow.
- Tanpa deep learning (TF/PyTorch) atau web/GUI (Streamlit/Flask); dependensi dasar hanya yang tercantum di `pyproject.toml` (pandas, numpy, scikit-learn, matplotlib, seaborn, jupyterlab, ipykernel, nbconvert); `pytest` hanya dev dependency.
- Retry cap 3× per error lalu eskalasi; hentikan jika data/skema ambigu, missing >20%, imbalance >90:10, akurasi <70% atau 100%.
- Checkpoint manusia: setujui fitur/target/preprocessing setelah inspeksi data; review final kode + grafik + laporan.
- Setiap ganti dataset/hyperparameter: jalankan ulang seluruh workflow dan verifikasi Success Criteria PRD.

## Menjalankan
- `uv run python -m phishing run` (lima tahap + self-check)
- `uv run python -m phishing preprocess|split|train|evaluate|predict`
- `uv run pytest -q`
- `uv run jupyter lab src/demo.ipynb`
- Lingkungan resmi: UV (`uv.lock`), Python >=3.12,<3.13. Warning cache matplotlib/IPython non-fatal.
